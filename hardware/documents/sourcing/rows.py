"""Match suppliers to purchasing rows and resolve cells shared across rows."""

from collections.abc import Sequence
from typing import Literal, NamedTuple

from hardware.documents import BuildError
from hardware.documents.bom import PurchasingRow
from hardware.documents.common import HTML_LANG, loc
from hardware.documents.sourcing.loader import index_vendor_entries
from hardware.documents.sourcing.types import (
    DITTO,
    SUPPLIERS_PER_ROW,
    Accessory,
    Supplier,
    SupplierSlot,
    VendorEntry,
)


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
    return sync_vendor_ids([row["part_id"] for row in rows], entries, source=source)


def sync_vendor_ids(
    ids: Sequence[str], entries: object, *, source: str
) -> tuple[list[VendorEntry], list[str], list[str]]:
    """Join by ID even when the static checker has only partial BOM rows."""
    by_id = index_vendor_entries(entries, source=source)
    authored = list(by_id.values())
    if list(by_id) == list(ids):
        return authored, [], []

    synced: list[VendorEntry] = [by_id.get(pid, {"part_id": pid}) for pid in ids]
    retained = set(ids)
    # Reordering must preserve the value of each inherited cell.
    before = _inherited_cells(authored)
    after = _inherited_cells(synced)
    for key, value in before.items():
        pid, field = key
        if pid not in retained:
            continue
        where = f'{source}: "{DITTO}" in {field!r} of entry {pid!r}'
        if key not in after:
            raise BuildError(f"{where} has no row above to merge with")
        if after[key] != value:
            raise BuildError(
                f"{where} would change value in purchasing order. "
                "Update the vendor rows or supply the value explicitly."
            )

    added = [pid for pid in ids if pid not in by_id]
    stale = [pid for pid in by_id if pid not in retained]
    return synced, added, stale


class Column[T](NamedTuple):
    spans: list[int]
    values: list[T]


class VendorColumns(NamedTuple):
    refs: Column[str]
    notes: Column[str]
    inquiries: list[str]
    suppliers: list[Column[Supplier | None]]
    accessories: list[list[Accessory]]


def ditto_walk[T](
    values: Sequence[T | Literal["Ditto"]], col: str, ids: Sequence[str]
) -> Column[T]:
    """Resolve shared values. Only the first row of each cell has a positive span."""
    spans = [0] * len(values)
    resolved: list[T] = []
    if values and values[0] == DITTO:
        raise BuildError(
            f'"{DITTO}" in {col!r} of entry {ids[0]!r} has no row above to merge with'
        )
    anchor = 0
    for i, value in enumerate(values):
        if value == DITTO:
            spans[anchor] += 1
            resolved.append(resolved[anchor])
        else:
            anchor = i
            spans[i] = 1
            resolved.append(value)
    return Column(spans, resolved)


def supplier_columns(
    entries: Sequence[VendorEntry],
) -> list[list[SupplierSlot]]:
    """Split supplier rows into columns, padding missing slots with None.

    A row-level ``"Ditto"`` applies to all columns. Individual slots can
    contain a supplier, a ``"Ditto"`` marker or an explicit null.
    """
    columns: list[list[SupplierSlot]] = [[] for _ in range(SUPPLIERS_PER_ROW)]
    for entry in entries:
        suppliers = entry.get("suppliers")
        if suppliers == DITTO:
            suppliers = [DITTO] * SUPPLIERS_PER_ROW
        slots = iter(suppliers or ())
        for column in columns:
            column.append(next(slots, None))
    return columns


def _inherited_cells(entries: Sequence[VendorEntry]) -> dict[tuple[str, str], object]:
    """Record the value each ``"Ditto"`` inherits from a preceding row.

    A leading marker may gain a value when rows move into purchasing order.
    ``ditto_walk`` rejects any marker that still leads a column after this move.
    """
    inherited: dict[tuple[str, str], object] = {}

    def collect(field: str, values: Sequence[object]) -> None:
        anchor: object = DITTO
        for entry, value in zip(entries, values, strict=True):
            if value != DITTO:
                anchor = value
            elif anchor != DITTO:
                inherited[entry["part_id"], field] = anchor

    for field in ("ref", "inquiry"):
        collect(field, [entry.get(field) for entry in entries])

    def note_cell(entry: VendorEntry) -> object:
        # A merged note also shares its accessories and copy button.
        note = entry.get("note")
        if note == DITTO:
            return DITTO
        inquiry = None
        if any("{inquiry}" in loc(note or "", lang) for lang in HTML_LANG):
            inquiry = inherited.get((entry["part_id"], "inquiry"), entry.get("inquiry"))
        return note, entry.get("accessories", []), inquiry

    collect("note", [note_cell(entry) for entry in entries])
    for index, column in enumerate(supplier_columns(entries)):
        collect(f"suppliers[{index}]", column)
    return inherited


def has_offer(supplier: Supplier, lang: str) -> bool:
    """A blank name or a dash marks a cell without an offer."""
    return loc(supplier.get("name") or "", lang).strip() not in ("", "—")


def offer_description(offer: Supplier | Accessory, lang: str) -> str:
    """Use the same option text in the guide, issue drafts and URL review."""
    product = loc(offer.get("product") or "", lang)
    spec = loc(offer.get("spec") or "", lang)
    if product and spec and product != spec:
        return f"{product} · {spec}"
    return product or spec


def resolve_columns(entries: Sequence[VendorEntry], lang: str) -> VendorColumns:
    """Resolve merged cells in purchasing order before translating their values."""
    ids = [entry["part_id"] for entry in entries]

    def text_column(field: Literal["ref", "note", "inquiry"]) -> Column[str]:
        # Resolve markers before translation so a translation of "Ditto"
        # remains ordinary text.
        spans, values = ditto_walk([e.get(field) for e in entries], field, ids)
        return Column(spans, [loc(value or "", lang) for value in values])

    refs = text_column("ref")
    notes = text_column("note")
    inquiries = text_column("inquiry").values
    suppliers = [
        ditto_walk(column, f"suppliers[{index}]", ids)
        for index, column in enumerate(supplier_columns(entries))
    ]
    accessories = [entry.get("accessories", []) for entry in entries]
    anchor = 0
    for index, pid in enumerate(ids):
        inquiry = inquiries[index]
        has_button = "{inquiry}" in notes.values[index]
        if not notes.spans[index]:
            if accessories[index]:
                raise BuildError(
                    f"entry {pid!r} has accessories on a merged note. "
                    "Place them on the first row of the note."
                )
            if inquiry and inquiry != inquiries[anchor]:
                raise BuildError(
                    f"entry {pid!r} has a conflicting inquiry on a merged note. "
                    "Give it its own note or share the first row's inquiry."
                )
            accessories[index] = accessories[anchor]
            if has_button:
                inquiries[index] = inquiries[anchor]
            continue
        anchor = index
        if has_button and not inquiry.strip():
            raise BuildError(
                f"note of entry {pid!r} uses "
                "{inquiry} but the part has no inquiry message"
            )
        for accessory in accessories[index]:
            if not loc(accessory["name"], lang).strip():
                raise BuildError(f"entry {pid!r} has an empty accessory name")
    return VendorColumns(refs, notes, inquiries, suppliers, accessories)
