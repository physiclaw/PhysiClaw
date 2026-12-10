"""Package hardware artifacts and verify the contents of an offline release bundle."""

import re
import zipfile
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

from hardware.documents.filenames import DRAWING_PDFS, DRAWINGS, MANUALS, SOURCING

PRINT_ZIP = "physiclaw_custom_parts.zip"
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


def require_artifact(path: Path) -> None:
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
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
        except (ET.ParseError, ValueError) as exc:
            raise ReleaseError(f"Invalid SVG: {name}: {exc}") from exc
    if suffix == ".html" and b"</html>" not in data.lower():
        raise ReleaseError(f"Incomplete HTML: {name}")


class _AssetReferences(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"img", "script", "link"}:
            for name, value in attrs:
                if name in {"src", "href"} and value:
                    self.refs.append(value)


def _document_assets(name: str, data: bytes) -> set[str]:
    parser = _AssetReferences()
    parser.feed(data.decode("utf-8"))
    assets = set()
    for ref in parser.refs:
        url = urlsplit(ref)
        if url.scheme == "data":
            continue
        if url.scheme or url.netloc:
            raise ReleaseError(f"Offline document depends on remote asset: {ref}")
        local = unquote(url.path)
        target = Path(name).parent / local
        if target.is_absolute() or ".." in target.parts or "\\" in local:
            raise ReleaseError(f"Missing or unsafe document asset: {name}: {ref}")
        assets.add(target.as_posix())
    return assets


def _validate_members(members: Mapping[str, bytes]) -> None:
    for name, data in members.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ReleaseError(f"Unsafe archive path: {name}")
        _validate_bytes(name, data)
        if path.suffix == ".html":
            for target in _document_assets(name, data):
                if target not in members:
                    raise ReleaseError(
                        f"Missing or unsafe document asset: {name}: {target}"
                    )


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
    _validate_members(members)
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


def _document_names(
    required: AbstractSet[str], read: Callable[[str], bytes]
) -> set[str]:
    names = set(required)
    for name in sorted(required):
        if Path(name).suffix == ".html":
            names.update(_document_assets(name, read(name)))
    return names


def document_files(output: Path, required: AbstractSet[str]) -> list[Path]:
    for name in sorted(required):
        require_artifact(output / name)
    names = _document_names(required, lambda name: (output / name).read_bytes())
    return [output / name for name in names]


def _print_inventory(
    members: Mapping[str, bytes], guides: AbstractSet[str]
) -> set[str]:
    """Both generated guides must declare the same filenames and print quantities."""
    inventories = []
    for name in sorted(guides):
        try:
            lines = members[name].decode("utf-8").splitlines()
        except UnicodeDecodeError as exc:
            raise ReleaseError(f"Invalid print parts guide: {name}") from exc
        rows = [
            match
            for line in lines
            if (
                match := re.fullmatch(
                    r"(\S+_x([1-9][0-9]*)\.step)\s+([1-9][0-9]*)\s+.+", line.strip()
                )
            )
        ]
        filenames = {row[1] for row in rows}
        if (
            not rows
            or len(filenames) != len(rows)
            or any(row[2] != row[3] for row in rows)
        ):
            raise ReleaseError(f"Invalid print parts guide inventory: {name}")
        inventories.append(filenames)
    if inventories[0] != inventories[1]:
        raise ReleaseError("Bilingual print parts guides list different parts")
    return inventories[0]


def validate_assets(bundle: Path) -> None:
    for name in ASSETS:
        path = bundle / name
        require_artifact(path)
        if path.suffix == ".pdf":
            _validate_bytes(name, path.read_bytes())
    print_parts = _read_zip(bundle / PRINT_ZIP)
    guides = {"3d_printed_parts_guide.txt", "3d打印零件说明.txt"}
    steps = {
        name
        for name in print_parts
        if Path(name).suffix == ".step" and len(Path(name).parts) == 1
    }
    if not guides.issubset(print_parts) or not steps:
        raise ReleaseError("Print package is missing its parts or bilingual guides")
    if set(print_parts) != guides | steps:
        raise ReleaseError("Print package contains unexpected files")
    if steps != _print_inventory(print_parts, guides):
        raise ReleaseError("Print package contains missing or unexpected STEP files")
    frame = _read_zip(bundle / FRAME_ZIP)
    if set(frame) != {FRAME_STEP}:
        raise ReleaseError(
            "Camera-frame archive must contain exactly its assembled STEP"
        )
    documents = {name: _read_zip(bundle / name) for name in DOCUMENTS}
    for archive, required in DOCUMENTS.items():
        members = documents[archive]
        if not required.issubset(members):
            raise ReleaseError(f"Document package is missing required files: {archive}")
        expected = _document_names(required, members.__getitem__)
        if set(members) != expected:
            raise ReleaseError(f"Document package contains unexpected files: {archive}")
    for pdf in DRAWING_PDFS.values():
        if documents[SOURCING_ZIP][f"drawing/{pdf}"] != (bundle / pdf).read_bytes():
            raise ReleaseError(f"Direct and bundled extrusion drawings differ: {pdf}")


def write_zip(path: Path, root: Path, files: Iterable[Path]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(files):
            require_artifact(file)
            # Stable zip metadata; repeated packaging doesn't change hashes.
            info = zipfile.ZipInfo(
                file.relative_to(root).as_posix(), (1980, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, file.read_bytes())
