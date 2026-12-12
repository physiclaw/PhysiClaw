"""Send local server requests and stream public downloads for CLI commands.

Local requests follow the platform's loopback proxy policy. Public downloads use
the environment proxy and a User-Agent accepted by the mirrors.
"""

import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import nullcontext
from http.client import HTTPResponse
from typing import Protocol, cast

import typer

from physiclaw import port as platform
from physiclaw.common.terminal import color_enabled, stdout_text
from physiclaw.common.text import load_json

# Cloudflare's WAF 403s the default Python-urllib User-Agent, so every request
# to the physiclaw.ai mirror must set one. Applied to all CLI downloads for
# uniformity (and so flash.py's firmware fetch keeps working too).
USER_AGENT = "physiclaw"

# Trust the system proxy for loopback only on platforms where the bypass
# list reliably excludes localhost (see physiclaw.port).
_OPENER = (
    urllib.request.build_opener()
    if platform.TRUST_PROXY_ENV
    else urllib.request.build_opener(urllib.request.ProxyHandler({}))
)


def api(
    base: str, method: str, path: str, body: object = None, timeout: float = 60
) -> object:
    """Return the local server's parsed JSON response, including a JSON error body.

    Connection failures and responses that cannot be decoded return None.
    """
    try:
        data = (
            json.dumps(body).encode("utf-8")
            if body is not None
            else (b"" if method == "POST" else None)
        )
        hdrs = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(
            base + path, data=data, method=method, headers=hdrs
        )
        try:
            response = _OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as error:
            response = error
        # HTTPError is also a response: parse and close it through the same path.
        with response:
            return load_json(response.read())
    except Exception:
        return None


def fetch_json(url: str, timeout: float = 60) -> object:
    """Fetch JSON from a local server URL and propagate HTTP, transport, and decoding
    errors.
    """
    with _OPENER.open(urllib.request.Request(url), timeout=timeout) as r:
        return load_json(r.read())


def head(url: str, timeout: float) -> None:
    """Check a local server endpoint without downloading its response body."""
    with _OPENER.open(urllib.request.Request(url, method="HEAD"), timeout=timeout):
        pass


def http_get(url: str, timeout: int = 120) -> HTTPResponse:
    """Open a public download with the CLI User-Agent. The caller closes the response."""
    return cast(
        HTTPResponse,
        urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": USER_AGENT}),
            timeout=timeout,
        ),
    )


class DownloadStream(Protocol):
    def getheader(self, name: str, /) -> str | None: ...
    def read(self, size: int, /) -> bytes: ...


def stream(
    resp: DownloadStream,
    write: Callable[[bytes], object],
    label: str,
    *,
    progress: bool = True,
) -> None:
    """Copy the response body to the supplied writer, showing progress when its size
    is known and progress is enabled.

    Raise ContentTooShortError if the stream ends before the declared
    Content-Length.
    """
    raw = (resp.getheader("Content-Length") or "").strip()
    try:
        total = int(raw) if raw.isascii() and raw.isdigit() else None
    except ValueError as e:
        # A numeric length we cannot represent must not silently disable
        # truncation detection. Let the caller's transport fallback handle it.
        raise urllib.error.URLError("invalid Content-Length header") from e
    received = 0
    # width=0 keeps the bar within the terminal. Absurd declared sizes still
    # undergo the truncation check, but must not overflow the progress display.
    bar = None
    if progress and total is not None and total <= sys.maxsize:
        progress_label = stdout_text(f"{label} ({total / 1048576:.1f} MiB)")
        # Click's animated bar writes cursor-control codes even with color=False.
        # Keep unsupported consoles, NO_COLOR and redirected logs fully plain.
        if color_enabled(sys.stdout):
            bar = typer.progressbar(length=total, label=progress_label, width=0)
        else:
            typer.echo(progress_label)
    with bar if bar is not None else nullcontext():
        for chunk in iter(lambda: resp.read(1 << 16), b""):
            write(chunk)
            received += len(chunk)
            if bar is not None:
                bar.update(len(chunk))
    if total is not None and received < total:
        raise urllib.error.ContentTooShortError(
            f"retrieval incomplete: got only {received} out of {total} bytes",
            # typeshed types `content` as urlretrieve's (filename, headers)
            # result; there is no file result here and None is safe — the
            # attribute is never read, only the URLError message is.
            None,  # type: ignore[arg-type]
        )
