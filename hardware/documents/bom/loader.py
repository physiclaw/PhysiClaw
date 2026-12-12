"""Authored purchasing list shared by the manual, sourcing guide and drawings.

This is separate from hardware.assembly.bom, which collects parts from CAD builds.
"""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from hardware.documents import BuildError
from hardware.documents.bom import PurchasingRow
from hardware.documents.dimensions import resolve_dimensions
from hardware.documents.source import (
    boolean_field,
    read_json,
    require_fields,
    string_fields,
    text_fields,
)

BOM_FILE = Path(__file__).resolve().parent / "bom.json"


def read_bom_rows() -> list[object]:
    """Read the shared list; leave row validation to builders or the static gate."""
    try:
        rows = read_json(BOM_FILE)
    except (OSError, ValueError) as exc:
        raise BuildError(f"Cannot read purchasing BOM {BOM_FILE}: {exc}") from exc
    if not isinstance(rows, list):
        raise BuildError(f"Purchasing BOM {BOM_FILE} must be a JSON array")
    return resolve_dimensions(rows, source=str(BOM_FILE))


def bom_row_findings(rows: Sequence[object]) -> list[str]:
    """Validate the join keys without assuming every authored row is well formed."""
    if not rows:
        return ["no purchasing BOM rows"]
    findings = []
    if malformed := sum(not isinstance(row, dict) for row in rows):
        findings.append(f"{malformed} malformed BOM row(s) (not an object)")
    ids = [row.get("part_id") for row in rows if isinstance(row, dict)]
    if missing := sum(not isinstance(part_id, str) or not part_id for part_id in ids):
        findings.append(
            f"{missing} BOM row(s) missing a part_id (non-empty string required)"
        )
    counts = Counter(part_id for part_id in ids if isinstance(part_id, str) and part_id)
    if duplicates := sorted(part_id for part_id, count in counts.items() if count > 1):
        findings.append(f"duplicate BOM part_id(s): {', '.join(duplicates)}")
    return findings


def load_bom_rows() -> list[dict[str, object]]:
    """Check row IDs and preserve the authored order for joins and cut lists."""
    rows = read_bom_rows()
    if findings := bom_row_findings(rows):
        raise BuildError("\n".join(findings))
    return cast(list[dict[str, object]], rows)


def validate_purchasing_rows(rows: Sequence[object], where: str) -> None:
    """Validate all fields used by the manual and the sourcing guide."""
    for i, value in enumerate(rows):
        at = f"{where}[{i}]"
        row = require_fields(
            value,
            ("part_id", "cls", "component", "spec", "qty", "desc"),
            at,
            ("break_before",),
        )
        string_fields(row, ("part_id", "qty"), at, nonempty=True)
        # Grouping and pagination access the English keys directly.
        text_fields(row, ("cls", "component"), at, localized=True)
        text_fields(row, ("spec", "desc"), at)
        boolean_field(row, "break_before", at)


def load_purchasing_rows() -> list[PurchasingRow]:
    """Load complete purchasing rows for the sourcing guide and link review."""
    rows = load_bom_rows()
    validate_purchasing_rows(rows, BOM_FILE.name)
    return cast(list[PurchasingRow], rows)
