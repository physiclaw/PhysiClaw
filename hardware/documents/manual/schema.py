"""Validate authored page shapes and references before rendering.

Keep this module standard-library-only so hw-check can give authors the chapter,
page and field to fix without loading CAD or generating any documents. Text and
inline CSS remain authored presentation, including trusted HTML and translations.
"""

from collections.abc import Mapping, Sequence

from hardware.documents import BuildError
from hardware.documents.assets import NOTE_ICONS
from hardware.documents.bom.loader import validate_purchasing_rows
from hardware.documents.manual.paginate import paginate_bom_pages
from hardware.documents.manual.types import Page, contents_rows
from hardware.documents.source import (
    boolean_field,
    require_fields,
    string_fields,
    text_fields,
)

# Required top-level fields for each renderer.
LAYOUT_FIELDS = {
    "cover": ("render", "title", "tag"),
    "toc": ("rows",),
    "intro": ("notes", "links"),
    "hardware-ref": ("entries",),
    "printed-parts": ("notesBefore", "specs", "notesAfter"),
    "opener": ("secnum", "h1", "lede"),
    "solo": ("figures",),
    "tall-left": ("figures",),
    "wide-top": ("figures",),
    "main-inset-br": ("main",),
    "back": ("stamp", "h2", "quote", "brand"),
    "bom": ("rows",),
}

# Most layouts accept only a heading in addition to their required fields.
_OVERLAYS = ("head", "labels", "notes", "bom")
_LAYOUT_OPTIONAL = {
    "cover": (),
    "solo": _OVERLAYS,
    "tall-left": (*_OVERLAYS, "variant", "gridStyle"),
    "wide-top": _OVERLAYS,
    "main-inset-br": (*_OVERLAYS, "inset", "notesInside"),
    "back": ("sub",),
}


def _choice(
    value: Mapping[str, object], field: str, choices: tuple[str, ...], where: str
) -> None:
    if field in value and value[field] not in choices:
        raise BuildError(
            f"{where}.{field}: unknown {field} {value[field]!r}; expected one of {choices}"
        )


def _items(
    value: Mapping[str, object], field: str, where: str
) -> list[dict[str, object]]:
    items = value.get(field, [])
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise BuildError(f"{where}.{field}: expected an array of objects")
    return items


def _source(value: Mapping[str, object], where: str) -> None:
    src = value["src"]
    if not isinstance(src, str) or not src.strip():
        raise BuildError(f"{where}.src: expected a nonempty filename")
    if not src.endswith(".svg") or "/" in src or "\\" in src:
        raise BuildError(f"{where}.src: expected an SVG filename without a directory")


def _figure(value: object, where: str, *, cover: bool = False) -> None:
    value = require_fields(value, ("src",), where, () if cover else ("style", "alt"))
    _source(value, where)
    string_fields(value, ("style", "alt"), where)


def _entry_icon(item: Mapping[str, object], where: str) -> None:
    if "src" in item:
        _source(item, where)
        if "iconLabel" in item:
            raise BuildError(
                f"{where}.iconLabel: use either src or iconLabel, not both"
            )
    elif "iconLabel" in item:
        string_fields(item, ("iconLabel",), where)
    else:
        raise BuildError(f"{where}.iconLabel: required when src is absent")


def validate_page(page: dict[str, object], *, source: str, number: int) -> None:
    """Check a loaded page, after resolving its shared purchasing rows."""
    where = f"{source}: page {page.get('page', f'#{number}')!r}"
    kind = page.get("type")
    if not isinstance(kind, str) or kind not in LAYOUT_FIELDS:
        raise BuildError(f"{where}.type: unknown layout {kind!r}")
    page_id = page.get("page")
    if not isinstance(page_id, str) or not page_id.strip():
        raise BuildError(f"{where}.page: expected a nonempty page id")
    optional = _LAYOUT_OPTIONAL.get(kind, ("head",))
    require_fields(page, ("type", "page", *LAYOUT_FIELDS[kind]), where, optional)
    text_fields(
        page,
        (
            "title",
            "tag",
            "secnum",
            "h1",
            "lede",
            "stamp",
            "h2",
            "quote",
            "brand",
            "sub",
        ),
        where,
    )

    string_fields(page, ("gridStyle",), where)
    _choice(page, "variant", ("hero",), where)
    boolean_field(page, "notesInside", where)
    for field in ("render", "main"):
        if field in page:
            _figure(page[field], f"{where}.{field}", cover=field == "render")
    if page.get("inset") is not None:
        _figure(page["inset"], f"{where}.inset")
    figures = _items(page, "figures", where)
    if kind in ("tall-left", "wide-top") and not figures:
        raise BuildError(f"{where}.figures: this layout requires at least one figure")
    for i, figure in enumerate(figures):
        _figure(figure, f"{where}.figures[{i}]")

    if (head := page.get("head")) is not None:
        at = f"{where}.head"
        head = require_fields(head, (), at, ("title", "small"))
        text_fields(head, ("title",), at)
        string_fields(head, ("small",), at)
        if "small" in head and "title" not in head:
            raise BuildError(f"{at}.title: required when small is provided")
    for field in ("notes", "notesBefore", "notesAfter"):
        for i, note in enumerate(_items(page, field, where)):
            at = f"{where}.{field}[{i}]"
            require_fields(
                note, ("classes", "h3", "body"), at, ("style", "h3Style", "icon")
            )
            text_fields(note, ("h3", "body"), at)
            string_fields(note, ("classes",), at, nonempty=True)
            string_fields(note, ("style", "h3Style"), at)
            _choice(note, "icon", tuple(NOTE_ICONS), at)
    for field, required, texts, optional in (
        ("labels", ("style", "text"), ("text",), ()),
        ("links", ("logo", "word", "url"), ("word",), ()),
        ("specs", ("k", "v"), ("k", "v"), ()),
        ("entries", ("h3", "body"), ("h3", "body", "ref"), ("ref", "src", "iconLabel")),
    ):
        for i, item in enumerate(_items(page, field, where)):
            at = f"{where}.{field}[{i}]"
            require_fields(item, required, at, optional)
            text_fields(item, texts, at)
            if field == "labels":
                string_fields(item, ("style",), at)
            elif field == "links":
                _choice(item, "logo", ("github", "crab"), at)
                string_fields(item, ("url",), at, nonempty=True)
            elif field == "entries":
                _entry_icon(item, at)

    if "bom" in page:
        at = f"{where}.bom"
        bom = require_fields(page["bom"], ("label", "rows"), at, ("style",))
        text_fields(bom, ("label",), at)
        string_fields(bom, ("style",), at)
        for i, row in enumerate(_items(bom, "rows", at)):
            row_at = f"{at}.rows[{i}]"
            require_fields(row, ("component", "spec", "qty"), row_at)
            text_fields(row, ("component", "spec"), row_at)
            string_fields(row, ("qty",), row_at, nonempty=True)
    if kind == "bom":
        validate_purchasing_rows(_items(page, "rows", where), f"{where}.rows")
    if kind == "toc":
        for i, row in enumerate(_items(page, "rows", where)):
            at = f"{where}.rows[{i}]"
            require_fields(row, ("page", "label"), at)
            if not isinstance(row["page"], str) or not row["page"].strip():
                raise BuildError(f"{at}.page: expected a nonempty page id")
            text_fields(row, ("label",), at)


def validate_page_links(chapters: Mapping[str, Sequence[Page]]) -> None:
    """Check document-wide references before rendering, also used by hw-check."""
    ids: dict[str, str] = {}
    contents = []
    bom_source = None
    bom_pages = []
    for source, pages in chapters.items():
        for page in pages:
            where = f"{source}: page {page['page']!r}"
            if page["page"] in ids:
                raise BuildError(
                    f"{where}.page: duplicate page id; first defined in {ids[page['page']]}"
                )
            ids[page["page"]] = source
            if page["type"] == "toc":
                contents.append((where, page))
            elif page["type"] == "bom":
                if bom_source is not None:
                    raise BuildError(
                        f"{where}.type: only one BOM table page is supported; first defined in {bom_source}"
                    )
                bom_source = source
                bom_pages = [page.copy()]
    if not ids:
        raise BuildError("no manual pages found in content/*.json")
    # Reserve exactly the continuation IDs the renderer will generate, without
    # changing the authored rows or headings returned by the loader.
    if bom_source is not None:
        paginate_bom_pages(bom_pages)
        for page in bom_pages[1:]:
            pid = page["page"]
            if pid in ids:
                raise BuildError(
                    f"{ids[pid]}: page {pid!r}.page: duplicate page id; "
                    f"generated by the BOM table in {bom_source}"
                )
            ids[pid] = bom_source
    for where, page in contents:
        for i, row in enumerate(contents_rows(page)):
            if row["page"] not in ids:
                raise BuildError(
                    f"{where}.rows[{i}].page: unknown page id {row['page']!r}"
                )
