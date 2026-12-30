#!/usr/bin/env python3
"""Compare the explicit site file list with current GitHub sources/releases.

Run with Python 3.12+, without installing PhysiClaw or cloning either site repo.
The file inventory is embedded below. Run with --report /tmp/site-assets.csv
to export every file and recursive ZIP member; --list shows the inventory.
Requires network access; GITHUB_TOKEN/GH_TOKEN is optional for API rate limits.
Unlinked server leftovers require a deployment manifest to enumerate.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import textwrap
import time
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from functools import cached_property
from html.parser import HTMLParser
from http.client import HTTPException, HTTPMessage
from pathlib import Path, PurePosixPath
from typing import IO, Any, NotRequired, Self, TypedDict, cast
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPO = "physiclaw/PhysiClaw"
API = "https://api.github.com"
RELEASES = f"https://github.com/{REPO}/releases/download"
HARDWARE_PREFIX = "physiclaw-hardware-v"
PCB_PREFIX = "physiclaw-pcb-v"
DOCS = "https://docs.physiclaw.ai"
DOCS_SOURCE = "https://github.com/physiclaw/docs-site/blob/main"
FETCH_SCRIPT = f"{DOCS_SOURCE}/scripts/fetch-release.mjs"
BOARDS = ("PCW-MC-01", "PCW-MC-R5")
LOCALES = ("en", "zh")
FAVICONS = (
    '<link rel="icon" href="/favicon.ico" sizes="32x32">'
    '<link rel="icon" href="/favicon.svg" type="image/svg+xml">'
)


@dataclass(frozen=True, kw_only=True)
class Asset:
    file: str
    web_url: str
    github_source_url: str
    release_asset_url: str = ""
    check: str = "source"
    member: str = ""
    part: int | None = None
    rewrite_downloads: bool = False
    prefix: str = ""

    def at_url(self, url: str, member: str = "") -> Self:
        """Connect a generated image URL to its source file."""
        path = unquote(urlsplit(url).path.lstrip("/"))
        return replace(self, file=path, web_url=url, member=member)


@dataclass(frozen=True, kw_only=True)
class Inventory:
    files: tuple[Asset, ...]
    expand: tuple[Asset, ...]
    rewrite_downloads: tuple[str, ...]
    public_repositories: Mapping[str, str]
    hardware_tag: str = ""
    pcb_tag: str = ""

    def for_hardware(self, tag: str) -> Self:
        return self.for_releases(tag, self.pcb_tag)

    def for_releases(self, hardware_tag: str, pcb_tag: str) -> Self:
        def resolve(asset: Asset) -> Asset:
            url = asset.release_asset_url.replace("{hardware_tag}", hardware_tag)
            if pcb_tag:
                url = url.replace("{pcb_tag}", pcb_tag)
            return replace(asset, release_asset_url=url)

        return replace(
            self,
            hardware_tag=hardware_tag,
            pcb_tag=pcb_tag,
            files=tuple(resolve(asset) for asset in self.files),
            expand=tuple(resolve(asset) for asset in self.expand),
        )


@dataclass(frozen=True)
class CheckResult:
    file: str
    web_url: str
    github_source_url: str
    release_asset_url: str
    archive_member: str
    release_member: str
    status: str
    detail: str


def jlc_files(board: str) -> tuple[str, ...]:
    return tuple(
        f"PHYSICLAW-{board}-{suffix}"
        for suffix in ("Gerbers.zip", "BOM.csv", "CPL-mm.csv", "panel.jpg")
    )


def docs_asset(
    file: str,
    check: str,
    release: str = "",
    member: str = "",
    *,
    source: str = FETCH_SCRIPT,
    prefix: str = "",
) -> Asset:
    return Asset(
        file=file,
        web_url=f"{DOCS}/{file}",
        github_source_url=source,
        check=check,
        release_asset_url=release,
        member=member,
        prefix=prefix,
    )


def pcb_files() -> Iterator[Asset]:
    """Downloads are shared. Each language has its own chapter and viewers."""
    yield docs_asset("hardware/pcb/.release-version", "pcb-tag")
    for locale in LOCALES:
        yield docs_asset(
            f"{locale}/hardware/pcb/",
            "pcb-links",
            source=f"{DOCS_SOURCE}/src/components/PcbFiles.astro",
        )
    for board in BOARDS:
        base = f"hardware/pcb/{board.lower()}"
        release = f"{RELEASES}/{{pcb_tag}}/{board}.zip"
        yield docs_asset(f"{base}/{board}.zip", "release", release)
        yield docs_asset(f"{base}/{board}-JLC.zip", "pcb-kit", release)
        for name in jlc_files(board):
            yield docs_asset(f"{base}/{name}", "member", release, f"jlc/{name}")
        for locale in LOCALES:
            page = f"{locale}/{base}"
            routing = f"design/pcb-routing.{locale}.html"
            yield docs_asset(f"{page}/routing/", "html", release, routing)
            yield docs_asset(
                f"{page}/schematic/", "html", release, "design/schematic.html"
            )


# Stable served filenames and their GitHub references. Release members and gallery
# images expand from the newest archives so their complete file lists stay current.
INVENTORY = Inventory(
    files=(
        Asset(
            file="install.sh",
            web_url="https://physiclaw.ai/install.sh",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/install.sh",
        ),
        Asset(
            file="install.ps1",
            web_url="https://physiclaw.ai/install.ps1",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/install.ps1",
        ),
        *(
            Asset(
                file=name,
                web_url=f"https://physiclaw.ai/{name}",
                github_source_url=f"https://github.com/physiclaw/PhysiClaw-site/blob/main/public/{name}",
            )
            for name in ("arm-phone.svg", "crab.svg", "favicon.ico", "favicon.svg")
        ),
        Asset(
            file="downloads/firmware/paw.zip",
            web_url="https://physiclaw.ai/downloads/firmware/paw.zip",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/firmware/esp32/bundle.py",
            release_asset_url=f"{RELEASES}/paw_firmware/paw.zip",
            check="release",
        ),
        *(
            Asset(
                file=f"downloads/local_vision_model.zip.b64.{part:02d}",
                web_url=f"https://physiclaw.ai/downloads/local_vision_model.zip.b64.{part:02d}",
                github_source_url="https://github.com/physiclaw/PhysiClaw-site/blob/main/scripts/fetch-downloads.mjs",
                release_asset_url=f"{RELEASES}/local-vision-model/local_vision_model.zip",
                check="vision",
                part=part,
            )
            for part in range(4)
        ),
        Asset(
            file="downloads/official-skills/physiclaw_official_skills.zip",
            web_url="https://physiclaw.ai/downloads/official-skills/physiclaw_official_skills.zip",
            github_source_url="https://github.com/physiclaw/PhysiClaw/tree/main/skills",
            check="skills",
        ),
        Asset(
            file="downloads/official-skills/physiclaw_official_skills.zip.sha256",
            web_url="https://physiclaw.ai/downloads/official-skills/physiclaw_official_skills.zip.sha256",
            github_source_url="https://github.com/physiclaw/PhysiClaw/tree/main/skills",
            check="skills-checksum",
        ),
        Asset(
            file="downloads/official-skills/latest.json",
            web_url="https://physiclaw.ai/downloads/official-skills/latest.json",
            github_source_url="https://github.com/physiclaw/PhysiClaw/tree/main/skills",
            check="skills-latest",
        ),
        docs_asset(".release-version", "release-tag"),
        *pcb_files(),
        Asset(
            file="favicon.ico",
            web_url="https://docs.physiclaw.ai/favicon.ico",
            github_source_url="https://github.com/physiclaw/docs-site/blob/main/public/favicon.ico",
        ),
        Asset(
            file="favicon.svg",
            web_url="https://docs.physiclaw.ai/favicon.svg",
            github_source_url="https://github.com/physiclaw/docs-site/blob/main/public/favicon.svg",
        ),
        Asset(
            file="downloads/physiclaw_manual.pdf",
            web_url="https://docs.physiclaw.ai/downloads/physiclaw_manual.pdf",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/manual/build.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw-assembly-manual.zip",
            check="member",
            member="manual/physiclaw_manual.pdf",
        ),
        Asset(
            file="downloads/physiclaw装配手册.pdf",
            web_url="https://docs.physiclaw.ai/downloads/physiclaw装配手册.pdf",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/manual/build.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw-assembly-manual.zip",
            check="member",
            member="manual/physiclaw装配手册.pdf",
        ),
        Asset(
            file="downloads/physiclaw_custom_parts.zip",
            web_url="https://docs.physiclaw.ai/downloads/physiclaw_custom_parts.zip",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/release.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw_custom_parts.zip",
            check="release",
        ),
        Asset(
            file="downloads/physiclaw_assembly_3d.zip",
            web_url="https://docs.physiclaw.ai/downloads/physiclaw_assembly_3d.zip",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/release.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw_camera_frame_assembled.zip",
            check="repack",
        ),
        Asset(
            file="downloads/physiclaw_extrusion_drawing_en.pdf",
            web_url="https://docs.physiclaw.ai/downloads/physiclaw_extrusion_drawing_en.pdf",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/drawing/extrusion.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw_extrusion_drawing_en.pdf",
            check="release",
        ),
        Asset(
            file="downloads/physiclaw_extrusion_drawing_zh.pdf",
            web_url="https://docs.physiclaw.ai/downloads/physiclaw_extrusion_drawing_zh.pdf",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/drawing/extrusion.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw_extrusion_drawing_zh.pdf",
            check="release",
        ),
        Asset(
            file="en/hardware/manual/index.html",
            web_url="https://docs.physiclaw.ai/en/hardware/manual/index.html",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/manual/build.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw-assembly-manual.zip",
            check="html",
            member="manual/physiclaw_manual.html",
        ),
        Asset(
            file="en/hardware/sourcing-guide/index.html",
            web_url="https://docs.physiclaw.ai/en/hardware/sourcing-guide/index.html",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/sourcing/build.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw-sourcing-guide.zip",
            check="html",
            member="sourcing/sourcing_guide.html",
            rewrite_downloads=True,
        ),
        Asset(
            file="en/hardware/extrusion-drawing/index.html",
            web_url="https://docs.physiclaw.ai/en/hardware/extrusion-drawing/index.html",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/drawing/extrusion.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw-sourcing-guide.zip",
            check="html",
            member="drawing/physiclaw_extrusion_drawing_en.html",
        ),
        Asset(
            file="zh/hardware/manual/index.html",
            web_url="https://docs.physiclaw.ai/zh/hardware/manual/index.html",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/manual/build.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw-assembly-manual.zip",
            check="html",
            member="manual/physiclaw装配手册.html",
        ),
        Asset(
            file="zh/hardware/sourcing-guide/index.html",
            web_url="https://docs.physiclaw.ai/zh/hardware/sourcing-guide/index.html",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/sourcing/build.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw-sourcing-guide.zip",
            check="html",
            member="sourcing/physiclaw采购指南.html",
            rewrite_downloads=True,
        ),
        Asset(
            file="zh/hardware/extrusion-drawing/index.html",
            web_url="https://docs.physiclaw.ai/zh/hardware/extrusion-drawing/index.html",
            github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/drawing/extrusion.py",
            release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw-sourcing-guide.zip",
            check="html",
            member="drawing/physiclaw_extrusion_drawing_zh.html",
        ),
    ),
    expand=(
        Asset(
            file="crab.svg",
            web_url="https://docs.physiclaw.ai/{locale}/",
            github_source_url="https://github.com/physiclaw/docs-site/blob/main/src/assets/crab.svg",
            check="source-image",
        ),
        *(
            Asset(
                file=f"{locale}/hardware/manual/assets/",
                web_url=f"https://docs.physiclaw.ai/{locale}/hardware/manual/assets/",
                github_source_url="https://github.com/physiclaw/PhysiClaw/blob/main/hardware/documents/manual/build.py",
                release_asset_url=f"{RELEASES}/{{hardware_tag}}/physiclaw-assembly-manual.zip",
                check="members",
                prefix="assets/",
            )
            for locale in LOCALES
        ),
        docs_asset(
            "{locale}/hardware-gallery/",
            "gallery",
            f"{RELEASES}/physiclaw-hardware-gallery/physiclaw_hardware_gallery.zip",
            source=f"{DOCS_SOURCE}/src/components/HardwareGallery.astro",
        ),
        *(
            docs_asset(
                f"{{locale}}/hardware/pcb/{board.lower()}/gallery/",
                "gallery",
                f"{RELEASES}/physiclaw-pcb-gallery/physiclaw_pcb_gallery.zip",
                source=f"{DOCS_SOURCE}/src/pages/[lang]/hardware/pcb/[board]/gallery.astro",
                prefix=f"{board.lower()}/",
            )
            for board in BOARDS
        ),
    ),
    rewrite_downloads=(
        "physiclaw_custom_parts.zip",
        "physiclaw_extrusion_drawing_en.pdf",
        "physiclaw_extrusion_drawing_zh.pdf",
    ),
    public_repositories={
        "physiclaw/PhysiClaw-site": "https://physiclaw.ai",
        "physiclaw/docs-site": "https://docs.physiclaw.ai",
    },
)


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def blob(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class Redirects(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected and urlsplit(req.full_url).netloc != urlsplit(newurl).netloc:
            redirected.remove_header("Authorization")
        return redirected


class _ReleaseAsset(TypedDict):
    name: str
    browser_download_url: str
    size: int
    digest: NotRequired[str | None]


class _Release(TypedDict):
    tag_name: str
    draft: bool
    prerelease: bool
    assets: list[_ReleaseAsset]


class Downloads:
    def __init__(self, directory: Path, timeout: float) -> None:
        self.directory = directory
        self.timeout = timeout

    def get(self, url: str) -> Path:
        url = quote(url, safe="/:?=&%+@")
        path = self.directory / sha(url.encode())
        if path.exists():
            return path
        headers = {"User-Agent": "physiclaw-asset-check", "Accept-Encoding": "identity"}
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if urlsplit(url).netloc == "api.github.com" and token:
            headers["Authorization"] = f"Bearer {token}"
        # Each call owns its opener and temporary file, including parallel calls.
        pending = path.with_suffix(".part")
        attempt = 0
        while True:
            try:
                started = time.monotonic()
                with (
                    build_opener(Redirects).open(
                        Request(url, headers=headers), timeout=self.timeout
                    ) as response,
                    pending.open("wb") as output,
                ):
                    require(response.status == 200, f"HTTP {response.status}: {url}")
                    while chunk := response.read(256 * 1024):
                        output.write(chunk)
                        require(
                            time.monotonic() - started < self.timeout * 10,
                            f"download exceeded {self.timeout * 10:g}s: {url}",
                        )
                    size = response.headers.get("Content-Length")
                    require(
                        size is None or output.tell() == int(size),
                        f"truncated response: {url}",
                    )
                require(pending.stat().st_size > 0, f"empty response: {url}")
                pending.replace(path)
                return path
            except (OSError, ValueError, HTTPException) as exc:
                pending.unlink(missing_ok=True)
                retryable = not isinstance(exc, HTTPError) or exc.code in {
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                }
                if attempt == 2 or not retryable:
                    raise
                attempt += 1
                time.sleep(attempt)

    def json(self, url: str) -> Any:
        # The URL selects a GitHub object, a page of releases, or a site manifest.
        return json.loads(self.get(url).read_bytes())


def archive_files(
    source: Path | bytes | io.BytesIO, prefix: str = "", depth: int = 0
) -> dict[str, str]:
    """Exact file names and leaf digests, including recursively nested ZIPs."""
    require(depth < 10, "nested ZIP depth exceeds 10")
    files = {}
    # Older release ZIPs used UTF-8 names without setting the ZIP UTF-8 flag.
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    with zipfile.ZipFile(source, metadata_encoding="utf-8") as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            require(
                not PurePosixPath(name).is_absolute()
                and ".." not in PurePosixPath(name).parts
                and "\\" not in name,
                f"unsafe ZIP filename: {name!r}",
            )
            key = prefix + name
            require(key not in files, f"duplicate ZIP filename: {key}")
            if name.lower().endswith(".zip"):
                data = archive.read(entry)
                files[key] = sha(data)
                files.update(archive_files(data, key + "!/", depth + 1))
            else:
                with archive.open(entry) as stream:
                    # ZipFile.open returns a buffered ZipExtFile in read mode.
                    member = cast(zipfile.ZipExtFile, stream)
                    files[key] = hashlib.file_digest(member, "sha256").hexdigest()
    require(files, "empty ZIP archive")
    return files


class References(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.refs: set[str] = set()
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        for key in ("href", "src"):
            if ref := values.get(key):
                self.refs.add(ref)
        for candidate in (values.get("srcset") or "").split(","):
            if parts := candidate.split():
                self.refs.add(parts[0])


class BoardGallery(HTMLParser):
    """Original JPEG and generated thumbnail pairs, in display order."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.photos: list[tuple[str, str]] = []
        self.empty = False
        self.canonical: str | None = None
        self.original: str | None = None
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        classes = (values.get("class") or "").split()
        if tag == "link" and values.get("rel") == "canonical":
            self.canonical = values.get("href")
        if "gallery-empty" in classes:
            self.empty = True
        if tag == "a" and "gallery-item" in classes:
            self.original = values.get("href") or ""
        elif tag == "img" and self.original is not None:
            self.photos.append((self.original, values.get("src") or ""))
            self.original = None

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            require(self.original is None, "gallery photo has no thumbnail")


def board_photos(files: Mapping[str, str], prefix: str) -> dict[str, str]:
    """Match docs-site's board folders, JPG filter and photo order."""

    def photo_order(name: str) -> tuple[int, str]:
        stem = PurePosixPath(name).stem.casefold()
        return {"top": 0, "bottom": 1}.get(stem, 2), stem

    folders = {board.lower() for board in BOARDS}
    photos = []
    for name in files:
        folder, _, filename = name.partition("/")
        if folder in folders and re.fullmatch(r"[^./][^/]*\.jpg", filename, re.I):
            photos.append(name)
    require(photos, "no board photos in PCB gallery release")
    names = sorted(
        (name for name in photos if name.startswith(prefix)), key=photo_order
    )
    return {name: files[name] for name in names}


def is_webp(data: bytes) -> bool:
    """Astro creates thumbnails at build time, so only the originals have release hashes."""
    return (
        data[:4] == b"RIFF"
        and data[8:12] == b"WEBP"
        and int.from_bytes(data[4:8], "little") + 8 == len(data)
    )


class Terminal:
    def __init__(self, quiet: bool = False, verbose: bool = False) -> None:
        self.quiet = quiet
        self.verbose = verbose
        self.interactive = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
        self.color = self.interactive and "NO_COLOR" not in os.environ
        self.started = time.monotonic()
        self.passed = self.failed = self.pending = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.clear()

    def style(self, text: str, color: int) -> str:
        return f"\033[{color}m{text}\033[0m" if self.color else text

    def clear(self) -> None:
        if self.pending:
            print("\r" + " " * self.pending + "\r", end="", flush=True)
            self.pending = 0

    def write(self, text: str = "") -> None:
        self.clear()
        print(text, flush=True)

    def section(self, number: int, title: str) -> None:
        if not self.quiet:
            self.write(self.style(f"\n[{number}/6] {title}", 36))

    def note(self, text: str, verbose: bool = False) -> None:
        if not self.quiet and (not verbose or self.verbose):
            self.write(self.style(f"      {text}", 2))

    def result(self, entry: Asset, row: CheckResult) -> None:
        failed = row.status == "FAIL"
        self.failed += failed
        self.passed += not failed
        label = f"{urlsplit(row.web_url).netloc}/{row.file}"
        if " | " in row.web_url:
            label = f"{row.file} (reconstructed from all model parts)"
        if (
            failed
            or self.verbose
            or (
                not self.quiet
                and not row.archive_member
                and not entry.prefix
                and entry.check != "gallery"
            )
        ):
            self.write(f"  {self.style(row.status, 31 if failed else 32)}  {label}")
        if failed:
            width = max(40, min(100, shutil.get_terminal_size().columns))
            for name, value in (
                ("Reason", row.detail),
                ("Web", row.web_url),
                ("Source", row.github_source_url),
                ("Release", row.release_asset_url),
                ("Member", row.release_member),
            ):
                if value:
                    self.write(
                        textwrap.fill(
                            f"{name}: {value}",
                            width=width,
                            initial_indent="        ",
                            subsequent_indent="        ",
                        )
                    )
        if self.interactive and not self.quiet and not self.verbose:
            progress = f"      {self.passed} passed, {self.failed} failed"
            print("\r" + progress, end="", flush=True)
            self.pending = len(progress)

    def summary(self, report: Path | None = None) -> None:
        minutes, seconds = divmod(round(time.monotonic() - self.started), 60)
        elapsed = (f"{minutes}m " if minutes else "") + f"{seconds}s"
        status = "FAIL" if self.failed else "PASS"
        self.write(
            f"\n  {self.style(status, 31 if self.failed else 32)}  {self.passed} passed, {self.failed} failed ({elapsed})"
        )
        if report:
            self.write(f"  Report: {report.resolve()}")


class Audit:
    def __init__(
        self,
        downloads: Downloads,
        inventory: Inventory,
        workers: int,
        quiet: bool = False,
        terminal: Terminal | None = None,
    ) -> None:
        self.downloads = downloads
        self.inventory = inventory
        self.workers = workers
        self.terminal = terminal or Terminal(quiet=quiet)
        self.rows: list[CheckResult] = []
        self.release_cache: dict[str, _Release] = {}
        self.release_paths: dict[str, Path] = {}
        self.release_hashes: dict[Path, dict[str, str]] = {}
        self.trees: dict[tuple[str, str], tuple[str, dict[str, str]]] = {}
        self.allowed = {entry.web_url for entry in inventory.files}

    def record(
        self, entry: Asset, error: str = "", suffix: str = "", *, detail: str = ""
    ) -> None:
        member = suffix.removeprefix("!/")
        release_member = entry.member or member
        if member and entry.check == "pcb-kit":
            release_member = "jlc/" + member
        elif member and entry.check == "member":
            release_member = entry.member + suffix
        row = CheckResult(
            file=entry.file + suffix,
            web_url=entry.web_url,
            github_source_url=entry.github_source_url,
            release_asset_url=entry.release_asset_url,
            archive_member=member,
            release_member=release_member,
            status="FAIL" if error else "PASS",
            detail=error or detail or "matches newest GitHub content",
        )
        self.rows.append(row)
        self.terminal.result(entry, row)

    def run(self, entry: Asset, operation: Callable[[Asset], object]) -> None:
        try:
            operation(entry)
        except Exception as exc:
            self.record(entry, str(exc) or type(exc).__name__)

    def group(
        self, entries: Sequence[Asset], operation: Callable[[Sequence[Asset]], object]
    ) -> None:
        error = ""
        start = len(self.rows)
        try:
            operation(entries)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        recorded = {r.web_url for r in self.rows[start:] if not r.archive_member}
        for entry in entries:
            if entry.web_url not in recorded:
                self.record(entry, error or "file was not verified")

    def source_inventory(self) -> None:
        """New tracked public/source assets must be added to the inventory."""
        sources = {
            entry.github_source_url
            for entry in (*self.inventory.files, *self.inventory.expand)
        }
        for repo, origin in self.inventory.public_repositories.items():
            commit, tree = self.tree(repo)
            for name in sorted(tree):
                if name in {
                    "public/_headers",
                    "public/_redirects",
                }:
                    continue  # Hosting configuration is not served as an asset.
                if name.startswith("public/"):
                    file = name.removeprefix("public/")
                    listed = origin + "/" + file in self.allowed
                elif name.startswith("src/assets/"):
                    file = name
                    listed = f"https://github.com/{repo}/blob/main/{name}" in sources
                else:
                    continue
                url = origin + "/" + file
                if not listed:
                    self.record(
                        Asset(
                            file=file,
                            web_url=url,
                            github_source_url=f"https://github.com/{repo}/blob/{commit}/{name}",
                        ),
                        "new GitHub asset missing from inventory",
                    )

    def check(self, entry: Asset) -> None:
        check = entry.check
        if check == "source":
            self.source_file(entry)
        elif check in {"release-tag", "pcb-tag"}:
            tag = (
                self.inventory.pcb_tag
                if check == "pcb-tag"
                else self.inventory.hardware_tag
            )
            require(tag, "release tag was not resolved")
            self.compare(entry, (tag + "\n").encode())
        elif check == "pcb-links":
            self.pcb_links(entry)
        elif check == "pcb-kit":
            self.pcb_kit(entry)
        elif check in {"member", "html"}:
            self.member(entry)
        elif check in {"release", "repack"}:
            self.compare(
                entry,
                self.release_file(entry),
                zipped=entry.file.endswith(".zip"),
                repack=check == "repack",
            )
        else:
            raise ValueError(f"unknown inventory check: {check}")

    def tree(self, repo: str, ref: str = "main") -> tuple[str, dict[str, str]]:
        key = repo, ref
        if key not in self.trees:
            commit = self.downloads.json(
                f"{API}/repos/{repo}/commits/{quote(ref, safe='')}"
            )["sha"]
            result = self.downloads.json(
                f"{API}/repos/{repo}/git/trees/{commit}?recursive=1"
            )
            require(
                not result.get("truncated"), f"GitHub tree truncated: {repo}@{commit}"
            )
            self.trees[key] = self.trees[repo, commit] = (
                commit,
                {r["path"]: r["sha"] for r in result["tree"] if r["type"] == "blob"},
            )
            self.terminal.note(f"Source: {repo}@{commit[:12]}", verbose=True)
        return self.trees[key]

    def release(self, tag: str) -> _Release:
        if tag not in self.release_cache:
            self.release_cache[tag] = self.downloads.json(
                f"{API}/repos/{REPO}/releases/tags/{tag}"
            )
        return self.release_cache[tag]

    def newest_hardware(self, pinned: str | None) -> str:
        return pinned or self.newest_release(HARDWARE_PREFIX)

    @cached_property
    def published_tags(self) -> list[str]:
        """List both release series once and keep the asset metadata for downloads."""
        tags = []
        page = 1
        while True:
            batch = self.downloads.json(
                f"{API}/repos/{REPO}/releases?per_page=100&page={page}"
            )
            for release in batch:
                if release["draft"] or release["prerelease"]:
                    continue
                tag = release["tag_name"]
                self.release_cache[tag] = release
                tags.append(tag)
            if len(batch) < 100:
                return tags
            page += 1

    def newest_release(self, prefix: str) -> str:
        versions = {}
        for tag in self.published_tags:
            version = tag.removeprefix(prefix)
            if tag.startswith(prefix) and re.fullmatch(r"\d+(\.\d+)*", version):
                # Match docs-site's numeric comparison: v1.10 > v1.9 and v1.0 == v1.
                parts = list(map(int, version.split(".")))
                while parts and parts[-1] == 0:
                    parts.pop()
                versions[tag] = parts
        require(versions, f"no published release matching {prefix}*")
        return max(versions, key=versions.__getitem__)

    def release_file(self, entry: Asset) -> Path:
        url = entry.release_asset_url
        if url in self.release_paths:
            return self.release_paths[url]
        tag, name = url.removeprefix(RELEASES + "/").split("/", 1)
        matches = [a for a in self.release(tag)["assets"] if a["name"] == name]
        require(len(matches) == 1, f"release {tag} must contain exactly one {name}")
        asset = matches[0]
        path = self.downloads.get(asset["browser_download_url"])
        require(
            path.stat().st_size == asset["size"], f"GitHub asset size mismatch: {url}"
        )
        if asset.get("digest"):
            require(
                "sha256:" + file_sha(path) == asset["digest"],
                f"GitHub asset digest mismatch: {url}",
            )
        self.release_paths[url] = path
        return path

    def release_members(self, source: Path | bytes) -> dict[str, str]:
        """One release ZIP can supply several downloads or gallery pages."""
        if isinstance(source, bytes):
            return archive_files(source)
        if source not in self.release_hashes:
            self.release_hashes[source] = archive_files(source)
        return self.release_hashes[source]

    def compare(
        self,
        entry: Asset,
        expected: Path | bytes,
        actual: Path | None = None,
        zipped: bool = False,
        repack: bool = False,
    ) -> None:
        path = actual or self.downloads.get(entry.web_url)
        data = path.read_bytes()
        prefix = data.lstrip()[:15].lower()
        require(
            data and not prefix.startswith((b"<!doctype html", b"<html")),
            "received HTML instead of a download",
        )
        if zipped:
            want = self.release_members(expected)
            have = archive_files(path)
            if repack:
                require(len(want) == 1, "assembly release ZIP must contain one file")
                old = next(iter(want))
                target = PurePosixPath(entry.file).stem + PurePosixPath(old).suffix
                want = {target: want[old]}
                entry = replace(entry, member=old)
            self.compare_members(entry, want, have)
        if not repack:
            expected_hash = (
                sha(expected) if isinstance(expected, bytes) else file_sha(expected)
            )
            actual_hash = sha(data)
            require(
                actual_hash == expected_hash,
                f"stale or different content: served sha256={actual_hash}, newest={expected_hash}",
            )
        self.record(entry)

    def compare_members(
        self, entry: Asset, want: Mapping[str, str], have: Mapping[str, str]
    ) -> None:
        for name in sorted(want.keys() | have.keys()):
            error = ""
            if name not in have:
                error = "missing file"
            elif name not in want:
                error = "extra file"
            elif want[name] != have[name]:
                error = f"stale or different content: served sha256={have[name]}, newest={want[name]}"
            self.record(entry, error, "!/" + name)
        require(want == have, "ZIP file list/content differs; see member rows")

    def source_file(self, entry: Asset) -> None:
        match = re.fullmatch(
            r"https://github.com/([^/]+/[^/]+)/blob/([^/]+)/(.+)",
            entry.github_source_url,
        )
        if match is None:
            raise ValueError("invalid GitHub source URL in inventory")
        repo, ref, name = match.groups()
        commit, tree = self.tree(repo, ref)
        entry = replace(
            entry, github_source_url=f"https://github.com/{repo}/blob/{commit}/{name}"
        )
        require(name in tree, f"file missing from newest GitHub source: {name}")
        data = self.downloads.get(entry.web_url).read_bytes()
        require(
            blob(data) == tree[name],
            f"stale or different content from {repo}@{commit}:{name}",
        )
        self.record(entry)

    def html(self, entry: Asset, expected: bytes) -> None:
        text = expected.decode("utf-8")
        if entry.member == "design/schematic.html":
            text = text.replace("pcb-routing.en.html#", "../routing/#")
        if entry.rewrite_downloads:
            names = "|".join(
                re.escape(name) for name in self.inventory.rewrite_downloads
            )
            text = re.sub(
                r"https://github\.com/[^\"'\s]*/releases/(?:download/physiclaw-hardware-v[^\"'\s/]+/|latest/download/)("
                + names
                + r")",
                lambda m: "/downloads/" + m[1],
                text,
            )
        if not re.search(r'<link[^>]*rel=["\']?(?:shortcut )?icon', text, re.I):
            text = re.sub(
                r"<head(\s[^>]*)?>",
                lambda m: m[0] + "\n" + FAVICONS,
                text,
                count=1,
                flags=re.I,
            )
        actual = self.downloads.get(entry.web_url).read_bytes()
        require(
            actual == text.encode(),
            "served HTML differs from newest release after the site's documented rewrites",
        )
        self.record(entry)

    def member(self, entry: Asset) -> None:
        path = self.release_file(entry)
        with zipfile.ZipFile(path, metadata_encoding="utf-8") as archive:
            expected = archive.read(entry.member)
        if entry.check == "html":
            self.html(entry, expected)
        else:
            self.compare(entry, expected, zipped=entry.file.endswith(".zip"))

    def pcb_kit(self, entry: Asset) -> None:
        # docs-site copies just the four production files to the ZIP root.
        board = PurePosixPath(entry.release_asset_url).stem
        required = {f"jlc/{name}" for name in jlc_files(board)}
        bundle = self.release_members(self.release_file(entry))
        missing = required - bundle.keys()
        require(not missing, f"missing release files: {', '.join(sorted(missing))}")
        expected = {
            name.removeprefix("jlc/"): digest
            for name, digest in bundle.items()
            if name.partition("!/")[0] in required
        }
        self.compare_members(
            entry, expected, archive_files(self.downloads.get(entry.web_url))
        )
        self.record(entry)

    def pcb_links(self, entry: Asset) -> None:
        text = self.downloads.get(entry.web_url).read_text(encoding="utf-8")
        links = {urljoin(entry.web_url, ref) for ref in References(text).refs}
        for board in BOARDS:
            base = entry.web_url + board.lower()
            expected = {
                f"{base}/routing/",
                f"{base}/schematic/",
                f"{base}/gallery/",
                f"{DOCS}/hardware/pcb/{board.lower()}/{board}-JLC.zip",
                f"https://github.com/{REPO}/tree/{self.inventory.pcb_tag}/pcb/{board}/kicad",
            }
            missing = sorted(expected - links)
            require(not missing, f"missing PCB links: {', '.join(missing)}")
        self.record(entry, detail="PCB links point to the selected boards and release")

    def expanded_files(self, rule: Asset) -> None:
        with zipfile.ZipFile(
            self.release_file(rule), metadata_encoding="utf-8"
        ) as archive:
            entries = []
            for member in archive.namelist():
                if member.endswith("/") or f"/{rule.prefix}" not in "/" + member:
                    continue
                # fetch-release.mjs copies assets with basename(), flattening dirs.
                name = PurePosixPath(member).name
                entries.append(
                    replace(
                        rule,
                        file=rule.file + name,
                        web_url=rule.web_url + name,
                        member=member,
                        check="member",
                    )
                )
            require(entries, f"no release files under {rule.prefix}")
            require(
                len({entry.web_url for entry in entries}) == len(entries),
                "manual assets have duplicate served filenames after flattening",
            )
            self.allowed.update(entry.web_url for entry in entries)
            # Prefetch independent files; comparisons and output remain ordered.
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                pending = [
                    pool.submit(self.downloads.get, entry.web_url) for entry in entries
                ]
                for entry, future in zip(entries, pending, strict=True):
                    try:
                        path = future.result()
                        self.compare(entry, archive.read(entry.member), actual=path)
                    except Exception as exc:
                        self.record(entry, str(exc) or type(exc).__name__)

    def source_images(self, rule: Asset) -> None:
        recorded: set[str] = set()

        def check_page(page: Asset) -> None:
            text = self.downloads.get(page.web_url).read_text(encoding="utf-8")
            name = PurePosixPath(rule.file)
            pattern = re.escape(name.stem) + r"\.[\w-]+" + re.escape(name.suffix)
            urls = {
                urljoin(page.web_url, ref)
                for ref in References(text).refs
                if re.fullmatch(pattern, PurePosixPath(urlsplit(ref).path).name)
            }
            require(len(urls) == 1, f"expected exactly one built {rule.file} image")
            url = urls.pop()
            require(
                urlsplit(url).netloc == urlsplit(page.web_url).netloc,
                f"built image is not served by the expected website: {url}",
            )
            self.allowed.add(url)
            if url not in recorded:
                self.source_file(rule.at_url(url))
                recorded.add(url)

        for locale in LOCALES:
            self.run(
                replace(
                    rule,
                    file=f"{locale}/",
                    web_url=rule.web_url.format(locale=locale),
                ),
                check_page,
            )

    def vision(self, entries: Sequence[Asset]) -> None:
        require(
            [e.part for e in entries] == list(range(len(entries))),
            "vision part list must be contiguous from 00",
        )
        paths = [self.downloads.get(entry.web_url) for entry in entries]
        expected = self.release_file(entries[0])
        encoded = base64.b64encode(expected.read_bytes())
        chunk_size = (len(encoded) + len(entries) - 1) // len(entries)
        for index, path in enumerate(paths):
            require(
                path.read_bytes()
                == encoded[index * chunk_size : (index + 1) * chunk_size],
                f"stale or incorrectly split vision part: {entries[index].web_url}",
            )
        del encoded
        # Parts split the base64 TEXT, potentially in the middle of a quartet.
        output = self.downloads.directory / "vision.zip"
        tail = b""
        with output.open("wb") as stream:
            for path in paths:
                with path.open("rb") as part:
                    while chunk := part.read(256 * 1024):
                        chunk = tail + chunk
                        end = len(chunk) // 4 * 4
                        stream.write(base64.b64decode(chunk[:end], validate=True))
                        tail = chunk[end:]
            require(not tail, "truncated base64 vision model")
        combined = replace(
            entries[0],
            file="downloads/local_vision_model.zip",
            web_url=" | ".join(e.web_url for e in entries),
        )
        self.compare(combined, expected, actual=output, zipped=True)
        for entry in entries:
            self.record(entry)

    def skills(self, entries: Sequence[Asset]) -> None:
        by_check = {e.check: e for e in entries}
        pack = by_check["skills"]
        path = self.downloads.get(pack.web_url)
        latest = by_check["skills-latest"]
        metadata = self.downloads.json(latest.web_url)
        checksum = by_check["skills-checksum"]
        declared = (
            self.downloads.get(checksum.web_url).read_text(encoding="utf-8").split()
        )
        require(
            len(declared) == 2
            and declared[1].lstrip("*") == PurePosixPath(pack.file).name,
            "invalid skills checksum filename",
        )
        require(
            declared[0].lower() == file_sha(path),
            "skills ZIP/checksum mismatch",
        )
        self.record(checksum)
        with zipfile.ZipFile(path, metadata_encoding="utf-8") as archive:
            all_files = archive_files(path)
            require(
                archive.namelist().count("source.json") == 1,
                "skills ZIP must contain exactly one source.json",
            )
            source = json.loads(archive.read("source.json"))
            commit, tree = self.tree(REPO)
            wanted = {
                name: value
                for name, value in tree.items()
                if name.startswith("skills/")
            }
            require(wanted, "newest GitHub source has no skills")
            current = {
                name: blob(archive.read(name))
                for name in archive.namelist()
                if not name.endswith("/") and name != "source.json"
            }
            # Verify both the newest file set and the pack's declared provenance.
            _, provenance = self.tree(REPO, source["commit"])
            require(
                source.get("repo") == REPO and source.get("subdir") == "skills",
                "incorrect skills provenance",
            )
            require(
                current
                == {n: h for n, h in provenance.items() if n.startswith("skills/")},
                "skills files differ from declared source commit",
            )
            for name in sorted(wanted.keys() | current.keys()):
                error = (
                    "missing file"
                    if name not in current
                    else "extra file"
                    if name not in wanted
                    else "stale or different content"
                    if current[name] != wanted[name]
                    else ""
                )
                child = replace(
                    pack,
                    github_source_url=f"https://github.com/{REPO}/blob/{commit}/{name}",
                )
                self.record(child, error, "!/" + name)
            require(
                current == wanted,
                "skills ZIP differs from newest GitHub skills file list/content",
            )
            names = {
                n.split("/")[1]
                for n in wanted
                if n.count("/") >= 2 and n.endswith("/SKILL.md")
            }
            require(
                {s["name"] for s in source["skills"]} == names
                and len(source["skills"]) == len(names),
                "skills manifest file list differs",
            )
            for skill in source["skills"]:
                prefix = f"skills/{skill['name']}/"
                digest = hashlib.sha256()
                for name in sorted(n for n in current if n.startswith(prefix)):
                    digest.update(
                        name.removeprefix(prefix).encode() + b"\0" + archive.read(name)
                    )
                require(
                    skill.get("path") == prefix.rstrip("/")
                    and skill.get("hash") == "sha256:" + digest.hexdigest(),
                    f"invalid skills manifest hash/path: {skill['name']}",
                )
            for name in sorted(n for n in all_files if "!/" in n):
                self.record(pack, suffix="!/" + name)
        self.record(pack, suffix="!/source.json")
        self.record(pack)
        require(
            metadata.get("schemaVersion") == source.get("schemaVersion") == 1
            and metadata.get("commit") == source["commit"]
            and metadata.get("builtAt") == source.get("builtAt")
            and metadata.get("skillCount") == len(names),
            "latest.json differs from packaged source.json",
        )
        self.record(latest)

    def gallery(self, rule: Asset) -> None:
        entries = tuple(
            replace(
                rule,
                file=rule.file.format(locale=locale),
                web_url=rule.web_url.format(locale=locale),
            )
            for locale in LOCALES
        )

        def check_pages(entries: Sequence[Asset]) -> None:
            expected = self.release_members(self.release_file(rule))
            check = self.gallery_page
            if rule.prefix:
                expected = board_photos(expected, rule.prefix)
                check = self.pcb_gallery_page
            verified: dict[str, str] = {}
            for entry in entries:
                self.run(entry, lambda page: check(page, expected, verified))

        self.group(entries, check_pages)

    def pcb_gallery_page(
        self, entry: Asset, expected: Mapping[str, str], verified: dict[str, str]
    ) -> None:
        gallery = BoardGallery(
            self.downloads.get(entry.web_url).read_text(encoding="utf-8")
        )
        require(
            gallery.canonical in (None, entry.web_url),
            f"wrong gallery page: {gallery.canonical}",
        )
        require(gallery.empty == (not expected), "incorrect PCB gallery placeholder")
        require(
            len(gallery.photos) == len(expected),
            f"expected {len(expected)} board photos, found {len(gallery.photos)}",
        )
        for name, (href, src) in zip(expected, gallery.photos, strict=True):
            original = urljoin(entry.web_url, href)
            thumb = urljoin(entry.web_url, src)
            for url in (original, thumb):
                require(
                    url.startswith(f"{DOCS}/_astro/"),
                    f"invalid gallery image URL for {name}: {url}",
                )
            # Astro adds a transformation hash to the original stem when generating WebP.
            require(
                thumb.startswith(original.rsplit(".", 1)[0] + "_")
                and thumb.endswith(".webp"),
                f"wrong thumbnail for {name}: {thumb}",
            )
            # Both languages share images, but each must preserve the release order.
            digest = verified.get(original) or file_sha(self.downloads.get(original))
            require(
                digest == expected[name],
                f"wrong PCB photo or order: expected {name}, got {original}",
            )
            if original not in verified:
                self.record(entry.at_url(original, name))
                verified[original] = digest
            if thumb not in verified:
                data = self.downloads.get(thumb).read_bytes()
                require(is_webp(data), f"invalid WebP thumbnail: {thumb}")
                self.record(
                    entry.at_url(thumb, name), detail="generated WebP thumbnail"
                )
                verified[thumb] = sha(data)
        self.record(
            entry,
            detail="PCB gallery matches the release"
            if expected
            else "no photos released for this board",
        )

    def gallery_page(
        self, entry: Asset, expected: Mapping[str, str], verified: dict[str, str]
    ) -> None:
        data = self.downloads.get(entry.web_url).read_text(encoding="utf-8")
        refs = References(data).refs
        urls = sorted(
            {
                urljoin(entry.web_url, ref)
                for ref in refs
                if re.search(r"/gallery_[^/]+\.webp(?:\?|$)", ref)
            }
        )
        require(urls, f"gallery has no images: {entry.web_url}")
        for url in urls:
            require(
                urlsplit(url).netloc == urlsplit(entry.web_url).netloc,
                f"gallery image is not served by the expected website: {url}",
            )
        new_urls = [url for url in urls if url not in verified]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            paths = list(pool.map(self.downloads.get, new_urls))
        have = {url: file_sha(path) for url, path in zip(new_urls, paths, strict=True)}
        covered = set()
        for url in urls:
            digest = verified[url] if url in verified else have[url]
            matching = [
                name
                for name, value in expected.items()
                if value == digest
                and re.fullmatch(
                    re.escape(PurePosixPath(name).stem) + r"(?:\.[^.]+)?\.webp",
                    unquote(PurePosixPath(urlsplit(url).path).name),
                )
            ]
            covered.update(matching)
            if url not in verified:
                child = entry.at_url(url, matching[0] if matching else "")
                self.record(
                    child,
                    "image filename/content not in newest gallery release"
                    if not matching
                    else "",
                )
                verified[url] = digest
        for name in expected:
            require(
                name in covered,
                f"newest gallery file missing from {entry.web_url}: {name}",
            )
        self.record(entry)

    def linked_inventory(self) -> None:
        """Check discovered download/manual links against the explicit file list."""
        for entry in self.inventory.files:
            if entry.check != "html":
                continue
            try:
                text = self.downloads.get(entry.web_url).read_text(encoding="utf-8")
                for ref in sorted(References(text).refs):
                    url = urljoin(entry.web_url, ref).split("#", 1)[0]
                    local = urlsplit(url)
                    root = urlsplit(entry.web_url)
                    if local.netloc == root.netloc and (
                        local.path.startswith("/downloads/") or "/assets/" in local.path
                    ):
                        require(
                            unquote(url) in self.allowed,
                            f"extra linked file outside inventory: {url}",
                        )
            except Exception as exc:
                self.record(entry, str(exc) or type(exc).__name__)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, help="write every file/member row as CSV"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print configured inventory without network requests",
    )
    parser.add_argument(
        "--hardware-tag",
        help="check a pinned hardware tag instead of the newest published version",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30,
        help="socket timeout in seconds (default: 30)",
    )
    parser.add_argument("--workers", type=int, default=6)
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "--quiet", action="store_true", help="print failures and summary only"
    )
    verbosity.add_argument(
        "--verbose", action="store_true", help="show every file and ZIP member"
    )
    args = parser.parse_args(argv)
    require(
        args.timeout > 0 and args.workers > 0, "timeout and workers must be positive"
    )
    inventory = INVENTORY
    if args.list:
        print(json.dumps(asdict(inventory), ensure_ascii=False, indent=2))
        return 0
    with (
        Terminal(quiet=args.quiet, verbose=args.verbose) as terminal,
        tempfile.TemporaryDirectory(prefix="physiclaw-assets-") as directory,
    ):
        if not args.quiet:
            terminal.write(terminal.style("\nPhysiClaw asset check", 1))
            terminal.note(
                "physiclaw.ai + docs.physiclaw.ai -> current GitHub sources/releases"
            )
        audit = Audit(
            Downloads(Path(directory), args.timeout),
            inventory,
            args.workers,
            terminal=terminal,
        )
        terminal.section(1, "Resolve hardware and PCB releases")
        tag = audit.newest_hardware(args.hardware_tag)
        terminal.note(
            tag + (" (pinned)" if args.hardware_tag else " (newest published version)")
        )
        pcb_tag = ""
        if any("{pcb_tag}" in entry.release_asset_url for entry in inventory.files):
            pcb_tag = audit.newest_release(PCB_PREFIX)
            terminal.note(f"{pcb_tag} (newest published version)")
        inventory = inventory.for_releases(tag, pcb_tag)
        audit.inventory = inventory
        terminal.section(2, "Check the listed downloads and source files")
        seen = set()
        for entry in inventory.files:
            require(
                entry.web_url not in seen,
                f"duplicate inventory URL: {entry.web_url}",
            )
            require(
                unquote(urlsplit(entry.web_url).path).lstrip("/") == entry.file,
                f"inventory filename/URL mismatch: {entry.file}",
            )
            seen.add(entry.web_url)
            check = entry.check
            if check in {"vision", "skills", "skills-checksum", "skills-latest"}:
                continue
            audit.run(entry, audit.check)
        vision = [e for e in inventory.files if e.check == "vision"]
        terminal.section(
            3, f"Reconstruct and verify the vision model ({len(vision)} parts)"
        )
        audit.group(vision, audit.vision)
        skills = [e for e in inventory.files if e.check.startswith("skills")]
        terminal.section(4, "Verify official skills, checksum and metadata")
        audit.group(skills, audit.skills)
        terminal.section(5, "Check manual diagrams and site images")
        for rule in inventory.expand:
            operation = {
                "members": audit.expanded_files,
                "source-image": audit.source_images,
                "gallery": audit.gallery,
            }[rule.check]
            audit.run(rule, operation)
        terminal.section(6, "Check for missing or unlisted assets")
        audit.linked_inventory()
        audit.source_inventory()
        if args.report:
            with args.report.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[field.name for field in fields(CheckResult)],
                )
                writer.writeheader()
                writer.writerows(asdict(row) for row in audit.rows)
        terminal.summary(args.report)
        return int(terminal.failed > 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"\n  ERROR  Asset check could not finish: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n  Asset check interrupted.", file=sys.stderr)
        sys.exit(130)
