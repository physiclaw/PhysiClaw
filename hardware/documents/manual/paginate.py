"""Page numbering and BOM pagination for the manual build.

Split the purchasing table before numbering pages and updating the table
of contents. Both operations modify the page list in place.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import groupby, pairwise
from typing import NamedTuple

from hardware.documents import BuildError
from hardware.documents.bom import PurchasingRow, component_key
from hardware.documents.common import loc
from hardware.documents.manual.types import Page, contents_rows, purchasing_rows

# Max table rows per BOM page. Tuned to the landscape page height for airy
# spacing (leaving margin below the last row); if the parts list grows, more
# pages are added automatically.
BOM_ROWS_PER_PAGE = 16

# A missing translated title still gets its own language's continuation marker.
BOM_CONT_SUFFIX = {"en": " (cont.)", "zh": "（续）"}


def assign_page_numbers(pages: Iterable[Page]) -> None:
    """Number pages from one and resolve table of contents entries by page ID.

    Store each page's position in ``_pageno`` and the number referenced by
    each table of contents row in ``_pgno``. The cover and back count toward
    page numbers even though they have no footer.
    """
    # Page IDs also serve as HTML anchors, so they must be unique.
    id_to_no: dict[str, int] = {}
    toc_pages: list[Page] = []
    for i, page in enumerate(pages, start=1):
        page["_pageno"] = i
        if page["type"] == "toc" and "rows" in page:
            toc_pages.append(page)
        pid = page.get("page")
        if pid is None:
            raise ValueError(
                f"page #{i} (type {page.get('type')!r}) is missing a 'page' id"
            )
        if pid in id_to_no:
            raise ValueError(
                f"duplicate page id {pid!r} (pages #{id_to_no[pid]} and #{i})"
            )
        id_to_no[pid] = i
    # Resolve each TOC row's printed number now that the full position map is
    # built — a row may reference a page that follows the TOC itself.
    for page in toc_pages:
        for row in contents_rows(page):
            ref = row.get("page")
            if ref is None or ref not in id_to_no:
                raise ValueError(f"TOC row references unknown page id {ref!r}")
            row["_pgno"] = id_to_no[ref]


class _PageBreak(NamedTuple):
    page_count: int
    squared_gaps: int
    start: int


def _balanced_split(
    rows: list[PurchasingRow], per_page: int
) -> list[list[PurchasingRow]]:
    """Fit whole component groups on as few pages as possible, then balance them."""
    if not rows:
        return [[]]
    # At each component boundary, try all final pages that fit. The best
    # layout for the preceding rows is already known. Squaring each page's
    # unused space penalizes sparse pages when page counts are equal.
    best = {0: _PageBreak(0, 0, 0)}
    end = 0
    for (_, component), group in groupby(rows, component_key):
        end += sum(1 for _ in group)
        choices = []
        for start in reversed(best):
            gap = per_page - (end - start)
            if gap < 0:
                break
            previous = best[start]
            choices.append(
                _PageBreak(
                    previous.page_count + 1, previous.squared_gaps + gap**2, start
                )
            )
        if not choices:
            raise BuildError(
                f"BOM component {component!r} exceeds {per_page} rows per page. "
                "Set break_before on a row to split the group."
            )
        best[end] = min(choices)

    pages = []
    while end:
        start = best[end].start
        pages.append(rows[start:end])
        end = start
    return pages[::-1]


def _paginate_bom(
    rows: list[PurchasingRow], per_page: int
) -> list[list[PurchasingRow]]:
    """Balance rows between forced breaks. Each break_before row starts a page."""
    forced = [
        0,
        *(i for i in range(1, len(rows)) if rows[i].get("break_before")),
        len(rows),
    ]
    pages: list[list[PurchasingRow]] = []
    for a, b in pairwise(forced):
        pages.extend(_balanced_split(rows[a:b], per_page))
    return pages


def paginate_bom_pages(pages: list[Page]) -> None:
    """Split the purchasing table into continuation pages before numbering."""
    idx = next((i for i, p in enumerate(pages) if p["type"] == "bom"), None)
    if idx is None:
        return
    template = pages[idx]
    chunks = _paginate_bom(purchasing_rows(template), BOM_ROWS_PER_PAGE)
    template["rows"] = chunks[0]

    extras: list[Page] = []
    for n, chunk in enumerate(chunks[1:], start=2):
        cont = template.copy()
        cont["page"] = f"{template['page']}-{n}"
        cont["rows"] = chunk
        if (original := template.get("head")) is not None:
            head = original.copy()
            if title := head.get("title"):
                head["title"] = {
                    lang: loc(title, lang) + suffix
                    for lang, suffix in BOM_CONT_SUFFIX.items()
                }
            cont["head"] = head
        extras.append(cont)
    pages[idx + 1 : idx + 1] = extras
