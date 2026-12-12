"""Read sourcing data, validate vendor IDs, and save scaffolded vendor files."""

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import cast

from hardware.documents import BuildError
from hardware.documents.common import HTML_LANG
from hardware.documents.dimensions import resolve_dimensions
from hardware.documents.source import (
    read_json,
    require_fields,
    text_value,
    write_json,
)
from hardware.documents.sourcing.links import extract_urls, platform_for
from hardware.documents.sourcing.types import (
    DITTO,
    SUPPLIERS_PER_ROW,
    OptionalTool,
    VendorEntry,
)

# Each guide edition uses suppliers for its corresponding market.
_SOURCE_DIR = Path(__file__).resolve().parent
OPTIONAL_TOOLS_FILE = _SOURCE_DIR / "optional_tools.json"
VENDOR_FILES = {
    "zh": _SOURCE_DIR / "vendors" / "cn.json",
    "en": _SOURCE_DIR / "vendors" / "global.json",
}


def _vendor_rows(entries: object, source: str) -> list[object]:
    if not isinstance(entries, list):
        raise BuildError(f"{source} must be a JSON array of vendor entries")
    return entries


def _detail_rows(value: object, where: str) -> Iterator[tuple[dict[str, object], str]]:
    if not isinstance(value, list):
        raise BuildError(f"{where}: expected an array")
    for index, row in enumerate(value):
        if not isinstance(row, dict):
            raise BuildError(f"{where}[{index}]: expected an object")
        yield row, f"{where}[{index}]"


def _check_prose(value: object, where: str) -> None:
    """Check bare and inline links in every translation before rendering the guide."""
    extract_urls(text_value(value, where), where=where)


def _prose_fields(
    row: Mapping[str, object], fields: tuple[str, ...], where: str
) -> None:
    for field in fields:
        if field in row:
            _check_prose(row[field], f"{where}.{field}")


def _check_details(value: object, where: str) -> None:
    if not isinstance(value, dict):
        raise BuildError(f"{where}: expected an object")
    for key in ("label", "title", "heading"):
        text_value(value.get(key), f"{where}.{key}")
    _prose_fields(value, ("instructions",), where)
    for part, path in _detail_rows(value.get("parts", []), f"{where}.parts"):
        if not isinstance(part.get("part_number"), str):
            raise BuildError(f"{path}.part_number: expected text")
        if type(part.get("qty")) not in (int, str):
            raise BuildError(f"{path}.qty: expected an integer or text")
        text_value(part.get("description"), f"{path}.description")
    for step, path in _detail_rows(value.get("steps", []), f"{where}.steps"):
        text_value(step.get("title"), f"{path}.title")
        _check_prose(step.get("text"), f"{path}.text")
        for setting, field in _detail_rows(
            step.get("settings", []), f"{path}.settings"
        ):
            text_value(setting.get("label"), f"{field}.label")
            text_value(setting.get("value"), f"{field}.value")


def _check_supplier(value: object, where: str, *, accessory: bool = False) -> None:
    if not isinstance(value, dict):
        raise BuildError(f"{where}: expected a supplier object")
    if accessory or "name" in value:
        text_value(value.get("name"), f"{where}.name")
    _prose_fields(value, ("product", "spec"), where)
    if "url" in value or accessory:
        url = value.get("url")
        if not isinstance(url, str):
            raise BuildError(f"{where}.url: expected text")
        if (url or accessory) and platform_for(url, where=f"{where}.url") is None:
            raise BuildError(f"{where}.url: expected an HTTP or HTTPS URL")
    if "details" in value:
        _check_details(value["details"], f"{where}.details")


def _check_offers(value: object, where: str, *, accessory: bool = False) -> None:
    if not isinstance(value, list):
        raise BuildError(f"{where}: expected an array")
    for index, offer in enumerate(value):
        _check_supplier(offer, f"{where}[{index}]", accessory=accessory)


def _check_entry(entry: dict[str, object], where: str) -> None:
    _prose_fields(entry, ("ref", "inquiry", "note"), where)
    suppliers = entry.get("suppliers", [])
    if suppliers != DITTO:
        if not isinstance(suppliers, list) or len(suppliers) > SUPPLIERS_PER_ROW:
            raise BuildError(
                f"{where}.suppliers: expected 'Ditto' or an array of up to "
                f"{SUPPLIERS_PER_ROW} suppliers"
            )
        for index, slot in enumerate(suppliers):
            if slot not in (None, DITTO):
                _check_supplier(slot, f"{where}.suppliers[{index}]")
    _check_offers(entry.get("accessories", []), f"{where}.accessories", accessory=True)


def load_sourcing_data(vendor_file: Path, *, missing_ok: bool = True) -> list[object]:
    """Read authored vendor rows. Scaffolding can start with a missing file."""
    try:
        entries = read_json(vendor_file)
    except FileNotFoundError as exc:
        if missing_ok:
            return []
        raise BuildError(f"{vendor_file.name} not found") from exc
    except ValueError as exc:
        raise BuildError(f"{vendor_file.name} is not valid JSON ({exc})") from exc
    except OSError as exc:
        raise BuildError(f"Cannot read {vendor_file}: {exc}") from exc
    return _vendor_rows(entries, vendor_file.name)


def index_vendor_entries(entries: object, *, source: str) -> dict[str, VendorEntry]:
    """Index authored rows by part ID before comparing or rewriting a vendor file."""
    by_id = {}
    duplicates = set()
    for number, entry in enumerate(_vendor_rows(entries, source), start=1):
        if not isinstance(entry, dict):
            raise BuildError(f"{source} row {number} must be an object with a part_id")
        part_id = entry.get("part_id")
        if not isinstance(part_id, str) or not part_id:
            raise BuildError(f"{source} row {number} needs a non-empty string part_id")
        if part_id in by_id:
            duplicates.add(part_id)
        _check_entry(entry, f"{source} row {number} ({part_id!r})")
        by_id[part_id] = cast(VendorEntry, entry)
    if duplicates:
        raise BuildError(
            f"duplicate part_id(s) in {source}: {', '.join(sorted(duplicates))}"
        )
    return by_id


def write_sourcing_file(entries: list[VendorEntry], vendor_file: Path) -> None:
    write_json(vendor_file, entries)


def load_optional_tools(path: Path = OPTIONAL_TOOLS_FILE) -> list[OptionalTool]:
    """Read the optional tools listed separately from the purchasing BOM."""
    try:
        tools = read_json(path)
        if not isinstance(tools, list):
            raise ValueError("expected a JSON array")
        for number, tool in enumerate(tools, start=1):
            where = f"{path.name} row {number}"
            if not isinstance(tool, dict):
                raise BuildError(f"{where}: expected a tool object")
            text_value(tool.get("name"), f"{where}.name")
            text_value(tool.get("purpose"), f"{where}.purpose")
            _prose_fields(tool, ("spec",), where)
            sources = require_fields(
                tool.get("sources", {}), (), f"{where}.sources", tuple(HTML_LANG)
            )
            for lang, offers in sources.items():
                _check_offers(offers, f"{where}.sources.{lang}")
        return resolve_dimensions(tools, source=str(path))
    except (OSError, ValueError) as exc:
        raise BuildError(f"Cannot read optional tools {path}: {exc}") from exc
