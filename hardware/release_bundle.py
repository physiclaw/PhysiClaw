"""Package hardware artifacts and verify the contents of an offline release bundle."""

import re
import shutil
import zipfile
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

from hardware.documents.filenames import DRAWING_PDFS, DRAWINGS, MANUALS, SOURCING
from hardware.port.filesystem import is_link, is_nonempty_file
from hardware.scheme import PRINT_GUIDES
from hardware.scheme import PRINT_ZIP as PRINT_ZIP

FRAME_STEP = "camera_40_frame_assembled.step"
FRAME_ZIP = "physiclaw_camera_frame_assembled.zip"
MANUAL_ZIP = "physiclaw-assembly-manual.zip"
SOURCING_ZIP = "physiclaw-sourcing-guide.zip"
MANIFEST = "manifest.json"
ASSETS = frozenset(
    [PRINT_ZIP, FRAME_ZIP, MANUAL_ZIP, SOURCING_ZIP] + list(DRAWING_PDFS.values())
)


class ReleaseError(RuntimeError):
    """A hardware release could not be prepared, verified, or published."""


def require_artifact(path: Path, *, root: Path | None = None) -> None:
    """Check the file and the directory chain inside its packaging root."""
    if root is None:
        root = path.parent
    if not path.is_relative_to(root) or not _relative_path(
        path.relative_to(root).as_posix()
    ):
        raise ReleaseError(f"Unsafe artifact path: {path}")
    for directory in path.parents:
        if is_link(directory):
            raise ReleaseError(f"Refusing to use linked output directory: {directory}")
        if directory == root:
            break
    if not is_nonempty_file(path):
        raise ReleaseError(f"Missing, empty or symlink artifact: {path}")


def _validate_bytes(name: str, data: bytes) -> None:
    if not data:
        raise ReleaseError(f"Empty artifact: {name}")
    suffix = Path(name).suffix
    if suffix == ".pdf" and not (
        data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    ):
        raise ReleaseError(f"Incomplete PDF: {name}")
    if suffix == ".step" and not (
        data.lstrip().startswith(b"ISO-10303-21;")
        and data.rstrip().endswith(b"END-ISO-10303-21;")
    ):
        raise ReleaseError(f"Incomplete STEP: {name}")
    if suffix == ".svg":
        try:
            root = ET.fromstring(data)
            if root.tag.split("}")[-1] != "svg":
                raise ValueError("not an SVG")
        except (ET.ParseError, ValueError, LookupError) as exc:
            raise ReleaseError(f"Invalid SVG: {name}: {exc}") from exc
    if suffix == ".html" and b"</html>" not in data.lower():
        raise ReleaseError(f"Incomplete HTML: {name}")


class _AssetReferences(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.has_html_tag = False
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "html":
            self.has_html_tag = True
        elif tag in {"img", "script", "link"}:
            for name, value in attrs:
                if name in {"src", "href"} and value:
                    self.refs.append(value)


def _document_assets(name: str, data: bytes) -> set[str]:
    parser = _AssetReferences()
    try:
        parser.feed(data.decode("utf-8"))
        parser.close()
    except (ValueError, AssertionError) as exc:
        raise ReleaseError(f"Invalid HTML: {name}: {exc}") from exc
    if not parser.has_html_tag:
        raise ReleaseError(f"Incomplete HTML: {name}")
    assets = set()
    for ref in parser.refs:
        try:
            url = urlsplit(ref)
        except ValueError as exc:
            raise ReleaseError(f"Invalid document asset URL: {name}: {ref}") from exc
        if url.scheme == "data":
            continue
        if url.scheme or url.netloc:
            raise ReleaseError(f"Offline document depends on remote asset: {ref}")
        local = unquote(url.path)
        if not _relative_path(local):
            raise ReleaseError(f"Missing or unsafe document asset: {name}: {ref}")
        assets.add((PurePosixPath(name).parent / local).as_posix())
    return assets


def _relative_path(name: str) -> bool:
    """Reject empty names, anchored paths, parent traversal, backslashes and NULs."""
    return (
        bool(name)
        and not PureWindowsPath(name).anchor
        and ".." not in PurePosixPath(name).parts
        and "\\" not in name
        and "\x00" not in name
    )


def _validate_members(members: Mapping[str, bytes], *, archive: str = "") -> None:
    """Check every member and collect the files referenced by required HTML."""
    required = DOCUMENTS.get(archive, set())
    expected = set(required)
    for name, data in members.items():
        if not _relative_path(name):
            raise ReleaseError(f"Unsafe archive path: {name}")
        _validate_bytes(name, data)
        if not name.endswith(".html"):
            continue
        for target in _document_assets(name, data):
            if target not in members:
                raise ReleaseError(
                    f"Missing or unsafe document asset: {name}: {target}"
                )
            if name in required:
                expected.add(target)
    if not required.issubset(members):
        raise ReleaseError(f"Document package is missing required files: {archive}")
    if required and members.keys() != expected:
        raise ReleaseError(f"Document package contains unexpected files: {archive}")


def _read_zip(path: Path) -> dict[str, bytes]:
    require_artifact(path)
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            if len(names) != len(set(names)):
                raise ReleaseError(f"Duplicate archive entries: {path.name}")
            members = {name: zf.read(name) for name in names}
    except zipfile.BadZipFile as exc:
        raise ReleaseError(f"Corrupt archive: {path.name}") from exc
    _validate_members(members, archive=path.name)
    return members


def _required_documents(
    mapping: Mapping[str, str], directory: str, pdf: bool
) -> set[str]:
    names = {f"{directory}/{name}" for name in mapping.values()}
    if pdf:
        names |= {Path(name).with_suffix(".pdf").as_posix() for name in names}
    return names


DOCUMENTS = {
    MANUAL_ZIP: _required_documents(MANUALS, "manual", True),
    SOURCING_ZIP: _required_documents(SOURCING, "sourcing", False)
    | _required_documents(DRAWINGS, "drawing", True),
}


def document_files(output: Path, required: AbstractSet[str]) -> list[Path]:
    names = set(required)
    for name in sorted(required):
        path = output / name
        require_artifact(path, root=output)
        if path.suffix == ".html":
            names.update(_document_assets(name, path.read_bytes()))
    for name in sorted(names - required):
        require_artifact(output / name, root=output)
    return [output / name for name in sorted(names)]


def _print_inventory(name: str, data: bytes) -> set[str]:
    """Read a guide and check each quantity against its STEP filename."""
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ReleaseError(f"Invalid print parts guide: {name}") from exc
    filenames = set()
    for line in lines:
        if ".step" not in line:
            continue
        row = re.fullmatch(
            r"(\S+_x([1-9][0-9]*)\.step)\s+([1-9][0-9]*)\s+.+", line.strip()
        )
        if not row or row[1] in filenames or row[2] != row[3]:
            raise ReleaseError(f"Invalid print parts guide inventory: {name}")
        filenames.add(row[1])
    return filenames


def _validate_print_package(print_parts: Mapping[str, bytes]) -> None:
    guides = set(PRINT_GUIDES.values())
    steps = {
        name
        for name in print_parts
        if Path(name).suffix == ".step" and len(Path(name).parts) == 1
    }
    if not guides.issubset(print_parts) or not steps:
        raise ReleaseError("Print package is missing its parts or bilingual guides")
    if print_parts.keys() != guides | steps:
        raise ReleaseError("Print package contains unexpected files")
    for name in sorted(guides):
        if _print_inventory(name, print_parts[name]) != steps:
            raise ReleaseError(f"Missing or unexpected STEP files for guide: {name}")


def validate_assets(bundle: Path) -> None:
    """Validate archives separately to keep only one set of STEP files in memory."""
    _validate_print_package(_read_zip(bundle / PRINT_ZIP))
    if set(_read_zip(bundle / FRAME_ZIP)) != {FRAME_STEP}:
        raise ReleaseError(
            "Camera-frame archive must contain exactly its assembled STEP"
        )
    _read_zip(bundle / MANUAL_ZIP)
    sourcing = _read_zip(bundle / SOURCING_ZIP)
    for pdf in DRAWING_PDFS.values():
        path = bundle / pdf
        require_artifact(path)
        if sourcing[f"drawing/{pdf}"] != path.read_bytes():
            raise ReleaseError(f"Direct and bundled extrusion drawings differ: {pdf}")


def write_zip(path: Path, root: Path, files: Iterable[Path]) -> None:
    entries = sorted(files)
    for file in entries:
        require_artifact(file, root=root)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in entries:
            # Stable zip metadata; repeated packaging doesn't change hashes.
            info = zipfile.ZipInfo(
                file.relative_to(root).as_posix(), (1980, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            info.file_size = file.stat().st_size
            with file.open("rb") as source, zf.open(info, "w") as member:
                shutil.copyfileobj(source, member)
