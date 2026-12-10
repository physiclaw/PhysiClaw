"""Match suppliers to purchasing rows and resolve cells shared across rows."""

from collections.abc import Sequence
from typing import Final, Literal

from hardware.documents import BuildError
from hardware.documents.bom import PurchasingRow
from hardware.documents.sourcing.loader import index_vendor_entries
from hardware.documents.sourcing.types import SupplierSlot, VendorEntry

SUPPLIERS_PER_ROW = 3
DITTO: Final = "Ditto"


def sync_entries[Entry](
    rows: Sequence[PurchasingRow],
    entries: list[Entry],
    *,
    source: str = "sourcing entries",
) -> tuple[list[VendorEntry], list[str], list[str]]:
    """Return vendor rows in BOM order, followed by the added and stale ID lists.

    Matching rows retain their authored fields. Each missing row starts with
    just its part ID. Stale rows are omitted from the ordered result.
    """
    by_id = index_vendor_entries(entries, source=source)
    row_ids = {r["part_id"] for r in rows}
    synced: list[VendorEntry] = []
    added: list[str] = []
    for row in rows:
        pid = row["part_id"]
        entry = by_id.get(pid)
        if entry is None:
            added.append(pid)
            entry = {"part_id": pid}
        synced.append(entry)
    stale = [pid for pid in by_id if pid not in row_ids]
    return synced, added, stale


def ditto_walk[T](
    values: Sequence[T | Literal["Ditto"]], col: str, ids: Sequence[str]
) -> tuple[list[int], list[T]]:
    """Resolve one column's ``"Ditto"`` marks in a single walk, returning
    ``(spans, resolved)``: a non-Ditto value opens a cell of span 1; each
    following ``"Ditto"`` extends that cell (span 0 — no cell emitted) and
    inherits the anchor's value into ``resolved``. ``"Ditto"`` on the first
    row has nothing to merge with."""
    spans = [0] * len(values)
    resolved: list[T] = []
    anchor = -1
    for i, value in enumerate(values):
        if value == DITTO:
            if anchor < 0:
                raise BuildError(
                    f'"{DITTO}" in {col!r} of entry {ids[i]!r} '
                    "has no row above to merge with"
                )
            spans[anchor] += 1
            resolved.append(resolved[anchor])
        else:
            anchor = i
            spans[i] = 1
            resolved.append(value)
    return spans, resolved


def supplier_columns(
    entries: Sequence[VendorEntry],
) -> list[list[SupplierSlot]]:
    """The three supplier columns as per-row value lists. An entry's
    ``suppliers`` may be ``"Ditto"`` (all three slots merge), an array of up
    to three slots (each a supplier dict or ``"Ditto"``), or missing."""
    columns: list[list[SupplierSlot]] = [[] for _ in range(SUPPLIERS_PER_ROW)]
    for entry in entries:
        suppliers = entry.get("suppliers")
        if suppliers == DITTO:
            suppliers = [DITTO] * SUPPLIERS_PER_ROW
        slots = iter(suppliers if suppliers is not None else ())
        for column in columns:
            column.append(next(slots, None))
    return columns
