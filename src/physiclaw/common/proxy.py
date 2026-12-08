"""Prepare process proxy settings before the CLI or runtime creates HTTP clients."""

import os

from physiclaw.common.loopback import LOOPBACK_HOSTS

_PROXY_VARS = ("all_proxy", "http_proxy", "https_proxy")


def normalize_proxy_env() -> None:
    """Rewrite bare SOCKS proxy schemes to SOCKS5 in the process environment.

    If a proxy is configured, add loopback addresses to both spellings of the proxy
    bypass variable.
    """
    for key, value in os.environ.items():
        if key.lower() in _PROXY_VARS:
            scheme, sep, rest = value.partition("://")
            if sep and scheme.lower() == "socks":
                os.environ[key] = f"socks5://{rest}"
    if any(v for k, v in os.environ.items() if k.lower() in _PROXY_VARS):
        _ensure_loopback_no_proxy()


def _ensure_loopback_no_proxy() -> None:
    current = os.environ.get("no_proxy", os.environ.get("NO_PROXY", ""))
    entries = [h.strip() for h in current.split(",")]
    missing = [h for h in LOOPBACK_HOSTS if h not in entries]
    merged = ",".join(filter(None, [current, *missing]))
    # Clients differ in which spelling they read. Lowercase takes
    # precedence, as with urllib/httpx, but both must carry the floor
    # even when the selected value already includes every loopback host.
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = merged
