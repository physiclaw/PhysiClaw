#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["esptool>=4,<5", "littlefs-python>=0.12"]
# ///
"""Build the ``physiclaw flash`` firmware bundle from a FluidNC release.

Combines one ESP32 application and the MKS DLC32 V2.1 and PCW-MC-01
filesystems in ``firmware/output/fluidnc.zip``.

    make firmware
    uv run firmware/firmware.py --help

This standalone script needs only the two board profiles and its declared
image-building dependencies. uv installs those dependencies automatically.
"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from http.client import HTTPResponse
from pathlib import Path
from typing import Never, NotRequired, TypedDict
from urllib.error import HTTPError
from urllib.parse import quote

DEFAULT_TAG = "v4.1.1"
# GitHub release sizes and SHA-256 hashes. Update together with DEFAULT_TAG.
PINNED_ASSETS = {
    "fluidnc-v4.1.1-posix.zip": (
        15_956_543,
        "9012318d5c9f46319a92648b68ad7c2da4d11645280e9d5c4b290740111a31b0",
    ),
    "esp32-noradio-firmware.elf": (
        49_984_324,
        "435ec85111001ae5a245cf672f119ba01c24cf1da096803cd076b81685d058e6",
    ),
}
BUNDLE_NAME = "fluidnc.zip"  # version-free; fluidnc_version.txt inside records it
FIRMWARE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = FIRMWARE_DIR / "output"
CACHE_DIR = OUTPUT_DIR / ".cache"
DEFAULT_OUTPUT = OUTPUT_DIR / BUNDLE_NAME
_ASCII_SYMBOLS = str.maketrans({"✓": "OK", "↓": "Downloading", "•": "-", "·": "|"})

# Paths inside the upstream POSIX release zip, relative to fluidnc-<tag>-posix/.
BOOT_IMAGES = {
    "bootloader.bin": "wifi/bootloader.bin",
    "partitions.bin": "wifi/partitions.bin",
    "boot_app0.bin": "common/boot_app0.bin",
}

# Checked against the installed CLI by tests/firmware/test_consistency.py.
BOARD_NAMES = {"mks-dlc32": "MKS-DLC32 V2.1", "pcw-mc-01": "PCW-MC-01 v1.0"}
FLASH_OFFSETS = {
    "bootloader.bin": 0x1000,
    "partitions.bin": 0x8000,
    "boot_app0.bin": 0xE000,
    "firmware.bin": 0x10000,
    "littlefs.bin": 0x3D0000,
}
FLASH_SIZE = 4 * 1024 * 1024
LFS_BLOCK_SIZE = 4096
COREDUMP_SIZE = 64 * 1024
COREDUMP_OFFSET = FLASH_SIZE - COREDUMP_SIZE

# ESP-IDF partition record: magic, type, subtype, offset, size, label, flags.
_RECORD = struct.Struct("<HBBII16sI")
_TABLE_SIZE = 0xC00  # ESP-IDF reserves the last 1 KiB of the sector for signatures.
_COREDUMP = (1, 0x03)
_LITTLEFS = (1, 0x82)
# ESP-IDF partition type and subtype for each image after the table.
_PARTITIONS = {
    (1, 0): "boot_app0.bin",
    (0, 0x10): "firmware.bin",
    _LITTLEFS: "littlefs.bin",
}

ORDER = [
    *BOOT_IMAGES,
    "firmware.bin",
    "fluidnc_version.txt",
    *(
        f"{board}/{name}"
        for board in BOARD_NAMES
        for name in ("littlefs.bin", "config.yaml")
    ),
    "checksums.json",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def styled(message: str, color: str, *, error: bool = False) -> str:
    """Use color in terminals, while keeping redirected logs and NO_COLOR plain."""
    stream = sys.stderr if error else sys.stdout
    # Redirected Windows output can use a legacy code page, even with Unicode paths.
    encoding = getattr(stream, "encoding", None) or "utf-8"
    try:
        message.encode(encoding)
    except UnicodeEncodeError:
        message = message.translate(_ASCII_SYMBOLS)
        message = message.encode(encoding, "backslashreplace").decode(encoding)
    if stream.isatty() and "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb":
        codes = {
            "cyan": "1;36",
            "green": "1;32",
            "yellow": "33",
            "red": "1;31",
            "dim": "2",
        }
        return f"\033[{codes[color]}m{message}\033[0m"
    return message


def log(message: str, color: str = "cyan", *, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    print(styled(message, color, error=error), file=stream, flush=True)


def fail(message: str) -> Never:
    sys.exit(styled(f"error: {message}", "red", error=True))


def fetch(
    url: str, dest: Path, *, digest: str | None = None, size: int | None = None
) -> bool:
    """Reuse only checksum-verified files; resume downloads only within this call."""
    if (
        digest
        and not dest.is_symlink()
        and dest.is_file()
        and (size is None or dest.stat().st_size == size)
        and file_sha256(dest) == digest
    ):
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Never resume an unverified prefix from a previous run.
    dest.unlink(missing_ok=True)
    if size is not None:
        log(f"↓ {dest.name} · {size / 1048576:.1f} MiB", "dim")
    for attempt in range(1, 9):
        try:
            _download_once(url, dest)
            if (size is not None and dest.stat().st_size != size) or (
                digest is not None and file_sha256(dest) != digest
            ):
                dest.unlink()
                raise ValueError(
                    "download does not match the GitHub asset checksum or size"
                )
            return False
        except Exception as e:
            # Any transport failure can retry from a verified prefix.
            if isinstance(e, HTTPError):
                e.close()
                if e.code == 404:
                    fail(
                        "FluidNC release or asset not found (HTTP 404).\n"
                        f"  {url}\n"
                        "Check --tag and available assets at "
                        "https://github.com/bdring/FluidNC/releases."
                    )
                if e.code == 416:
                    # A rejected range does not prove our cached bytes are complete.
                    dest.unlink(missing_ok=True)
            log(f"  Download attempt {attempt}/8 failed: {e}", "yellow", error=True)
            if attempt < 8:
                time.sleep(2)
    fail(f"download failed after 8 attempts: {url}")


def _download_once(url: str, dest: Path) -> None:
    """Append one validated response; leave incomplete bytes for the next attempt."""
    offset = dest.stat().st_size if dest.is_file() else 0
    request = urllib.request.Request(url)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status == 200:  # Server ignored Range: replace the partial file.
            offset = 0
        expected, total = _response_size(response, offset)
        received = 0
        with dest.open("ab" if offset else "wb") as target:
            while chunk := response.read(1 << 16):
                target.write(chunk)
                received += len(chunk)
        if not received or (expected is not None and received != expected):
            raise ValueError("incomplete download response")
        if total is not None and offset + received != total:
            raise ValueError("download has more bytes to fetch")


def _response_size(
    response: HTTPResponse, offset: int
) -> tuple[int | None, int | None]:
    """Validate a resumed response before appending; return body and file sizes."""
    length = response.headers.get("Content-Length")
    expected = int(length) if length is not None else None
    if expected is not None and expected <= 0:
        raise ValueError("empty or invalid download length")
    if response.status == 200:
        return expected, expected
    if response.status != 206:
        raise ValueError(f"unexpected download status {response.status}")
    match = re.fullmatch(
        r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
    )
    if match is None:
        raise ValueError("missing or invalid Content-Range")
    start, end, total = map(int, match.groups())
    if start != offset or not start <= end < total:
        raise ValueError("Content-Range does not match the cached prefix")
    size = end - start + 1
    if expected is not None and expected != size:
        raise ValueError("Content-Length does not match Content-Range")
    return size, total


def elf2image(elf: Path, out: Path) -> None:
    """Convert the noradio ELF to the ESP32 image expected by the flash command."""
    import esptool  # type: ignore[import-not-found]  # PEP 723 script dep

    args = [
        "--chip", "esp32",
        "elf2image",
        "--flash_mode", "dio",
        "--flash_freq", "80m",
        "--flash_size", "4MB",
        "-o", str(out),
        str(elf),
    ]  # fmt: skip
    diagnostics = io.StringIO()
    try:
        with redirect_stdout(diagnostics):
            esptool.main(args)
    except BaseException as error:
        if isinstance(error, SystemExit) and not error.code:
            return
        if details := diagnostics.getvalue().strip():
            log(details, "red", error=True)
        log(f"Image conversion failed: {error}", "red", error=True)
        raise


def _partition_entries(
    partitions: bytes,
) -> Iterator[tuple[int, int, int, int, bytes, int]]:
    """Read complete partition records, stopping at the MD5 or end marker."""
    if len(partitions) > LFS_BLOCK_SIZE:
        raise ValueError("partitions.bin exceeds its flash region.")
    if len(partitions) % _RECORD.size:
        raise ValueError("Truncated partition record in partitions.bin")
    for i in range(0, len(partitions), _RECORD.size):
        entry = partitions[i : i + _RECORD.size]
        if entry == b"\xff" * _RECORD.size:
            break
        if i + _RECORD.size >= _TABLE_SIZE:
            raise ValueError("Missing partition table end marker in partitions.bin")
        if entry[:2] == b"\xeb\xeb":  # ESP-IDF partition table checksum
            digest = hashlib.md5(partitions[:i], usedforsecurity=False).digest()
            if entry[16:] != digest:
                raise ValueError("Invalid partition table checksum in partitions.bin")
            if partitions[i + _RECORD.size :].rstrip(b"\xff"):
                raise ValueError("Unexpected data after partition table checksum")
            break
        magic, kind, subtype, offset, size, label, flags = _RECORD.unpack(entry)
        if magic != 0x50AA:
            raise ValueError(f"Invalid partition record at {i:#x} in partitions.bin")
        yield kind, subtype, offset, size, label, flags


def _with_coredump(table: bytes) -> bytes:
    """Split only FluidNC's original filesystem, preserving labels, flags and OTA slots."""
    entries = list(_partition_entries(table))
    start = FLASH_OFFSETS["littlefs.bin"]
    for i, (kind, subtype, offset, size, label, flags) in enumerate(entries):
        if (kind, subtype, offset, size) == (*_LITTLEFS, start, FLASH_SIZE - start):
            entries[i] = (*_LITTLEFS, start, COREDUMP_OFFSET - start, label, flags)
            break
    else:
        return table

    entries.append((*_COREDUMP, COREDUMP_OFFSET, COREDUMP_SIZE, b"coredump", 0))
    if (len(entries) + 2) * _RECORD.size > _TABLE_SIZE:  # MD5 and end marker
        raise ValueError("No room for the core dump partition in partitions.bin")
    records = b"".join(_RECORD.pack(0x50AA, *entry) for entry in entries)
    digest = hashlib.md5(records, usedforsecurity=False).digest()
    return (records + b"\xeb\xeb" + b"\xff" * 14 + digest).ljust(_TABLE_SIZE, b"\xff")


def image_capacities(partitions: bytes) -> dict[str, int]:
    """Reject layouts incompatible with the fixed flash addresses and 4 MB image."""
    capacities = {
        "bootloader.bin": FLASH_OFFSETS["partitions.bin"]
        - FLASH_OFFSETS["bootloader.bin"],
        "partitions.bin": LFS_BLOCK_SIZE,
    }
    end = FLASH_OFFSETS["partitions.bin"] + LFS_BLOCK_SIZE
    entries = sorted(_partition_entries(partitions), key=lambda entry: entry[2])
    has_coredump = False
    for ptype, subtype, offset, size, label, _ in entries:
        name = _PARTITIONS.get((ptype, subtype))
        if (ptype, subtype) == _COREDUMP:
            if (offset, size) != (COREDUMP_OFFSET, COREDUMP_SIZE):
                raise ValueError("Invalid core dump partition in partitions.bin")
            has_coredump = True
        elif name:
            if name in capacities:
                raise ValueError(f"Expected one partition for {name} in partitions.bin")
            if offset != FLASH_OFFSETS[name]:
                raise ValueError(
                    f"{name} partition moved to {offset:#x}, expected {FLASH_OFFSETS[name]:#x}."
                )
            capacities[name] = size

        # FluidNC looks up data partitions by label, regardless of subtype.
        if ptype == 1:
            has_fs_label = label.partition(b"\0")[0] in (b"spiffs", b"littlefs")
            if has_fs_label != (name == "littlefs.bin"):
                raise ValueError("Invalid LittleFS partition label in partitions.bin")

        alignment = 0x10000 if ptype == 0 else LFS_BLOCK_SIZE
        if size <= 0 or size % LFS_BLOCK_SIZE or offset % alignment:
            raise ValueError(f"Invalid partition alignment or size at {offset:#x}")
        if offset < end:
            raise ValueError(
                f"Partition at {offset:#x} overlaps another partition or reserved flash"
            )
        if offset + size > FLASH_SIZE:
            raise ValueError(
                f"Flash partition at {offset:#x} extends beyond the 4 MB flash layout"
            )
        end = offset + size

    for name in _PARTITIONS.values():
        if name not in capacities:
            raise ValueError(f"Expected one partition for {name} in partitions.bin")
    if not has_coredump:
        raise ValueError("Missing core dump partition in partitions.bin")
    if capacities["littlefs.bin"] != COREDUMP_OFFSET - FLASH_OFFSETS["littlefs.bin"]:
        raise ValueError("Invalid LittleFS partition size in partitions.bin")
    return capacities


def validate_image_sizes(
    files: Mapping[str, bytes], capacities: Mapping[str, int]
) -> None:
    """Check each image before it can overwrite an adjacent flash region."""
    for name, data in files.items():
        image = name.rsplit("/", 1)[-1]
        size, capacity = len(data), capacities[image]
        if not 0 < size <= capacity:
            raise ValueError(
                f"{name} is {size} bytes; its flash region allows 1–{capacity} bytes"
            )
        if image == "littlefs.bin" and size != capacity:
            raise ValueError(
                f"{name} must fill its {capacity}-byte partition, got {size} bytes"
            )


def config_path(board: str) -> Path:
    return FIRMWARE_DIR / board / "config.yaml"


def read_config(path: Path, board: str) -> bytes:
    """Guard against swapped profiles using our plain top-level board field."""
    # Universal newlines keep the ZIP and LittleFS identical after a CRLF checkout.
    text = path.read_text(encoding="utf-8")
    labels = [
        line
        for line in text.splitlines()
        if line.partition(":")[0].rstrip().lower() == "board"
    ]
    if labels != [f"board: {board}"]:
        fail(f"{path} must contain exactly one top-level 'board: {board}'")
    return text.encode("utf-8")


def build_littlefs(config: bytes, block_count: int) -> bytes:
    """Build the board's filesystem with /config.yaml as its only file."""
    from littlefs import LittleFS  # type: ignore[import-not-found]  # PEP 723 dep

    fs = LittleFS(block_size=LFS_BLOCK_SIZE, block_count=block_count)
    with fs.open("/config.yaml", "wb") as f:
        f.write(config)
    with fs.open("/config.yaml", "rb") as f:
        stored = f.read()
    fs.unmount()
    if stored != config:
        raise ValueError("The LittleFS /config.yaml does not match the board profile.")
    return bytes(fs.context.buffer)


def write_bundle(files: Mapping[str, bytes], out: Path) -> None:
    """Publish a complete deterministic zip, preserving any previous bundle on failure."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".physiclaw-fw-", dir=out.parent) as td:
        pending = Path(td) / out.name
        with zipfile.ZipFile(pending, "w") as zf:
            for name in ORDER:
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3  # fixed Unix attributes on every build host
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, files[name])
        pending.replace(out)


class _ReleaseAsset(TypedDict):
    browser_download_url: str
    size: int
    digest: NotRequired[str | None]


def _validate_tag(tag: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", tag):
        raise ValueError(
            f"--tag must be a release name such as {DEFAULT_TAG} (no path separators)"
        )


def _release_assets(tag: str) -> dict[str, _ReleaseAsset]:
    """The pinned release can be verified offline, including after a CI cache restore."""
    directory = CACHE_DIR / tag
    if directory.is_symlink():
        fail(f"Cache release directory must not be a symlink: {directory}")
    if tag == DEFAULT_TAG:
        return {
            name: {
                "browser_download_url": f"https://github.com/bdring/FluidNC/releases/download/{tag}/{name}",
                "size": size,
                "digest": f"sha256:{digest}",
            }
            for name, (size, digest) in PINNED_ASSETS.items()
        }

    metadata = directory / "release.json"
    fetch(
        f"https://api.github.com/repos/bdring/FluidNC/releases/tags/{quote(tag, safe='')}",
        metadata,
    )
    return {
        asset["name"]: asset for asset in json.loads(metadata.read_bytes())["assets"]
    }


def resolve_release_assets(
    tag: str, *, posix_zip: Path | None = None, elf: Path | None = None
) -> tuple[Path, Path]:
    """Use supplied local assets, downloading only the inputs that were omitted."""
    _validate_tag(tag)
    assets = _release_assets(tag) if posix_zip is None or elf is None else {}

    def resolve(name: str, local: Path | None) -> Path:
        label = "POSIX" if name.endswith(".zip") else "ELF"
        if local is not None:
            log(f"• {label} · local input", "dim")
            return local
        if name not in assets:
            fail(
                f"FluidNC {tag} has no {name}.\nCheck --tag and available assets at https://github.com/bdring/FluidNC/releases."
            )
        asset = assets[name]
        reported = asset.get("digest") or ""
        digest = (
            reported.removeprefix("sha256:") if reported.startswith("sha256:") else None
        )
        if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
            fail(f"Invalid GitHub SHA-256 checksum for {name}")
        dest = CACHE_DIR / tag / name
        cached = fetch(
            asset["browser_download_url"], dest, digest=digest, size=asset["size"]
        )
        if digest is None:
            result = "downloaded fresh; upstream has no SHA-256"
        else:
            result = f"{'cached' if cached else 'downloaded'} · GitHub SHA-256 verified"
        log(f"✓ {label} · {dest.stat().st_size / 1048576:.1f} MiB · {result}", "green")
        return dest

    return resolve(f"fluidnc-{tag}-posix.zip", posix_zip), resolve(
        "esp32-noradio-firmware.elf", elf
    )


def build_bundle(*, tag: str, posix_zip: Path, elf: Path, out: Path) -> None:
    """Build a complete flash bundle from local assets without downloading."""
    _validate_tag(tag)
    _check_paths(out, posix_zip, elf)
    prefix = f"fluidnc-{tag}-posix"
    with zipfile.ZipFile(posix_zip) as archive:
        files = {
            name: archive.read(f"{prefix}/{member}")
            for name, member in BOOT_IMAGES.items()
        }

    files["partitions.bin"] = _with_coredump(files["partitions.bin"])
    capacities = image_capacities(files["partitions.bin"])
    validate_image_sizes(files, capacities)
    block_count = capacities["littlefs.bin"] // LFS_BLOCK_SIZE
    configs = {
        board: read_config(config_path(board), label)
        for board, label in BOARD_NAMES.items()
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".build-", dir=OUTPUT_DIR) as td:
        app = Path(td) / "firmware.bin"
        elf2image(elf, app)
        image = app.read_bytes()
        validate_image_sizes({app.name: image}, capacities)
        files[app.name] = image

    for board, config in configs.items():
        name = f"{board}/littlefs.bin"
        image = build_littlefs(config, block_count)
        validate_image_sizes({name: image}, capacities)
        files[name] = image
        files[f"{board}/config.yaml"] = config

    files["fluidnc_version.txt"] = f"{tag}\n".encode()
    checksums = {name: sha256(data) for name, data in files.items()}
    files["checksums.json"] = (
        json.dumps(checksums, indent=2, sort_keys=True).encode() + b"\n"
    )
    write_bundle(files, out)
    cwd = Path.cwd()
    display = out.relative_to(cwd) if out.is_relative_to(cwd) else out
    log(f"✓ {display} · {out.stat().st_size:,} bytes · {len(ORDER)} files", "green")
    log(f"SHA-256 {file_sha256(out)}", "dim")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI options without downloading or importing image build tools."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tag", default=DEFAULT_TAG, help="FluidNC release tag (default: %(default)s)"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"output zip (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument("--posix-zip", type=Path, help="local fluidnc posix zip")
    parser.add_argument("--elf", type=Path, help="local esp32-noradio-firmware.elf")
    args = parser.parse_args(argv)
    try:
        _validate_tag(args.tag)
    except ValueError as error:
        parser.error(str(error))
    return args


def _same_path(left: Path, right: Path) -> bool:
    """Catch case aliases on macOS without following a symlink during cleanup."""
    if left == right:
        return True
    try:
        return os.path.samestat(left.lstat(), right.lstat())
    except FileNotFoundError:
        return False


def _inside(path: Path, directory: Path) -> bool:
    return any(_same_path(parent, directory) for parent in (path, *path.parents))


def _clean_output_dir() -> None:
    """Remove generated outputs, keeping the download cache and its active lock."""
    try:
        for path in OUTPUT_DIR.iterdir():
            if _same_path(path, CACHE_DIR):
                continue
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
    except OSError as error:
        fail(f"Could not clear {OUTPUT_DIR}: {error}")


@contextmanager
def build_workspace() -> Iterator[None]:
    """One builder owns the output tree; OS locks release automatically on exit."""
    for directory in (OUTPUT_DIR, CACHE_DIR):
        if directory.is_symlink():
            directory.unlink()
        directory.mkdir(parents=True, exist_ok=True)
    lock_path = CACHE_DIR / ".build.lock"
    if lock_path.is_symlink():
        fail(f"Remove the unexpected lock symlink: {lock_path}")
    with lock_path.open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                if lock.tell() == 0:
                    lock.write(b"\0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fail(
                f"Another firmware build is using {OUTPUT_DIR}; wait for it to finish."
            )
        # Keep this file: unlinking it lets another process lock a different inode.
        _clean_output_dir()
        yield


def _check_paths(out: Path, posix_zip: Path | None, elf: Path | None) -> None:
    """Protect inputs before CLI cleanup and direct Python builds."""
    resolved_out = out.resolve()
    if (
        _inside(Path(os.path.abspath(out)), CACHE_DIR)
        or _inside(resolved_out, CACHE_DIR.resolve())
        or _same_path(resolved_out, OUTPUT_DIR.resolve())
    ):
        fail("--out must be a bundle file outside output/.cache")
    configs = [config_path(board) for board in BOARD_NAMES]
    for source in (posix_zip, elf, *configs, Path(__file__)):
        if source is None:
            continue
        resolved_source = source.resolve()
        if _same_path(resolved_source, resolved_out):
            fail(f"Output would overwrite an input: {source}")
        if any(
            _inside(path, OUTPUT_DIR) and not _inside(path, CACHE_DIR)
            for path in {Path(os.path.abspath(source)), resolved_source}
        ):
            fail(
                f"Local input would be deleted during cleanup: {source}. Move it outside output/ or into output/.cache/."
            )


def main(argv: Sequence[str] | None = None) -> None:
    """Clear managed outputs, resolve release inputs, and build the bundle."""
    args = parse_args(argv)
    try:
        _check_paths(args.out, args.posix_zip, args.elf)
        with build_workspace():
            log(f"FluidNC {args.tag} · ESP32 noradio · clean output · cache kept")
            posix_zip, elf = resolve_release_assets(
                args.tag, posix_zip=args.posix_zip, elf=args.elf
            )
            build_bundle(tag=args.tag, posix_zip=posix_zip, elf=elf, out=args.out)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        fail(str(error))
    except KeyboardInterrupt:
        fail("Build cancelled.")


if __name__ == "__main__":
    main()
