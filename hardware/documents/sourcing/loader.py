"""Read sourcing data, validate vendor IDs, and save scaffolded vendor files."""

import json
from pathlib import Path
from typing import cast

from hardware.documents import BuildError
from hardware.documents.sourcing.types import OptionalTool, VendorEntry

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


def load_sourcing_data(vendor_file: Path, *, missing_ok: bool = True) -> list[object]:
    """Read authored vendor rows. Scaffolding can start with a missing file."""
    try:
        entries = json.loads(vendor_file.read_text(encoding="utf-8"))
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
        # Only part_id has been validated. The remaining fields come from the vendor file.
        by_id[part_id] = cast(VendorEntry, entry)
    if duplicates:
        raise BuildError(
            f"duplicate part_id(s) in {source}: {', '.join(sorted(duplicates))}"
        )
    return by_id


def write_sourcing_file(entries: list[VendorEntry], vendor_file: Path) -> None:
    vendor_file.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_optional_tools(path: Path = OPTIONAL_TOOLS_FILE) -> list[OptionalTool]:
    """Read the optional tools listed separately from the purchasing BOM."""
    try:
        tools = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(tools, list):
            raise ValueError("expected a JSON array")
        return tools
    except (OSError, ValueError) as exc:
        raise BuildError(f"Cannot read optional tools {path}: {exc}") from exc
