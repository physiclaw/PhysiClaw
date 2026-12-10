#!/usr/bin/env python3
"""Render the bilingual PhysiClaw sourcing guide from purchasing and supplier data.

Rows come from the shared purchasing BOM. The English guide joins them
to vendors/global.json by part_id, and the Chinese guide uses vendors/cn.json.
With --scaffold each edition saves its vendor rows after its HTML renders.
Rows follow BOM order. Missing IDs get an empty entry, stale IDs are removed,
and matching entries keep their authored data.

A vendor entry can supply a reference price (ref), a shop message (inquiry),
up to three suppliers, a note, and accessories. A supplier can include a
name, URL, product description, and details for an ordering dialog. A details
object supplies a button label, a dialog title, and a heading. It can also
include instructions, parts, and steps. Each part has a part_number, qty,
and description. Each step has a title, text, and optional label/value settings.
Notes and dialog instructions accept trusted inline HTML. Include {inquiry}
in a note to show the copy button for the shop message.

Use "Ditto" to share a value with the preceding row. It works for ref,
inquiry, note, the whole supplier list, or an individual supplier slot.
There must be a preceding value. Shared table cells span the covered rows.

A missing supplier shows as pending. A supplier named "—" marks the slot
as inapplicable. Accessories appear in the notes for their part. Optional
tools come from optional_tools.json and do not count toward the checklist.
Both languages share checklist progress for the same manual version when
served from the same origin.
"""

from __future__ import annotations

import argparse
import html
from collections.abc import Iterable, Sequence
from pathlib import Path
from urllib.parse import urlencode

from hardware import buildlog
from hardware.build_lock import locked_main
from hardware.documents import BuildError
from hardware.documents.assets import icon
from hardware.documents.bom import PurchasingRow
from hardware.documents.bom.loader import load_bom_rows
from hardware.documents.common import (
    HTML_LANG,
    URL_MARK,
    _rowspans,
    loc,
    manual_version,
    typeset_quantities,
)
from hardware.documents.dimensions import resolve_dimensions

# Shared localization, table grouping, timing and document chrome conventions.
from hardware.documents.filenames import SOURCING as LANG_FILENAME
from hardware.documents.sourcing import (
    VENDOR_FILES,
    load_sourcing_data,
)
from hardware.documents.sourcing.links import clean_supplier_url
from hardware.documents.sourcing.loader import (
    OPTIONAL_TOOLS_FILE,
    load_optional_tools,
    write_sourcing_file,
)
from hardware.documents.sourcing.rows import DITTO as DITTO
from hardware.documents.sourcing.rows import (
    SUPPLIERS_PER_ROW,
    ditto_walk,
    supplier_columns,
    sync_entries,
)
from hardware.documents.sourcing.types import (
    GuideDetails,
    OptionalTool,
    Supplier,
    VendorEntry,
)
from hardware.scheme import OUTPUT_DIR as _OUTPUT_ROOT

# --------------------------------------------------------------------------- #
# Paths — package files are resolved relative to this file; output paths come
# from hardware.scheme, so the cwd does not matter.
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = SCRIPT_DIR.parent / "assets" / "sourcing"
STYLES_CSS = ASSETS_DIR / "styles.css"
# Each document owns its output directory and cleanup.
OUTPUT_DIR = _OUTPUT_ROOT / "sourcing"


# localStorage key prefix for the bought checklist; the version-suffixed key
# and the prefix both reach the page as body data attributes, so the JS never
# restates this literal.
STORE_PREFIX = "physiclaw-sourcing-"

# UI chrome strings (content strings come localized from the JSON sources).
UI = {
    "doc_title": {"en": "PhysiClaw.ai Sourcing Guide", "zh": "PhysiClaw.ai 采购指南"},
    "h1": {"en": "Sourcing guide", "zh": "采购指南"},
    "pending": {"en": "to be found", "zh": "待补充"},
    "inquiry_label": {"en": "Inquiry message", "zh": "询价信息"},
    "supplier_n": {"en": "Supplier", "zh": "商家"},
    "close": {"en": "Close", "zh": "关闭"},
    "copy": {"en": "Copy", "zh": "复制"},
    "report_link": {
        "en": "Report link issue (opens GitHub in a new tab)",
        "zh": "反馈链接问题（在新标签页打开 GitHub）",
    },
    "report_tip": {"en": "Something off?", "zh": "发现问题？"},
    "opened_link": {"en": "Last opened", "zh": "上次打开"},
    "report_prompt": {
        "en": "Please describe the problem (unavailable link, wrong product, "
        "or changed options). If possible, include a replacement link:",
        "zh": "请说明问题（链接失效、商品不符或选项变更）。如有替代链接，请一并提供：",
    },
    # Bought-checklist chrome. tally_fmt/tally_done are JS templates
    # ({n} ticked / {t} rows).
    "th_bought": {"en": "Bought", "zh": "已购"},
    "tally_fmt": {"en": "{n}/{t} bought", "zh": "已购 {n}/{t}"},
    "tally_done": {"en": "All {t} parts bought", "zh": "全部 {t} 项已购齐"},
    "reset": {"en": "reset", "zh": "重置"},
    "reset_confirm": {"en": "Clear all bought marks?", "zh": "清除所有已购标记？"},
    "hl": {"en": "highlight", "zh": "高亮"},
    "th_cls": {"en": "Class", "zh": "类别"},
    "th_component": {"en": "Component", "zh": "组件"},
    "th_spec": {"en": "Spec", "zh": "规格"},
    "th_qty": {"en": "Qty", "zh": "数量"},
    "th_guide_part": {"en": "Part / machining", "zh": "零件 / 加工"},
    "th_desc": {"en": "Application", "zh": "用途"},
    "th_ref": {"en": "Ref. price", "zh": "参考价"},
    "th_note": {"en": "Notes", "zh": "备注"},
    "optional_tools_title": {
        "en": "Optional tools",
        "zh": "可选工具",
    },
    "th_tool": {"en": "Tool", "zh": "工具"},
}


def ui(key: str, lang: str) -> str:
    return loc(UI[key], lang)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _span_attr(span: int) -> str:
    return f' rowspan="{span}"' if span > 1 else ""


def _inquiry_button(
    message: str, lang: str, flip: bool = False, label: str | None = None
) -> str:
    """The click-to-copy 询价信息 control: copy icon + label; hovering shows
    the message in a tooltip, clicking copies it (icon morphs to a check).
    ``flip`` opens the tooltip leftward — for buttons near the table's right
    edge, where it would otherwise be clipped."""
    # &#10; keeps the message's line breaks intact inside the attribute;
    # the CSS tooltip renders it via content:attr(data-q) + pre-line, so
    # the hover preview and the copied text are the same string.
    msg_attr = html.escape(message, quote=True).replace("\n", "&#10;")
    cls = "copy flip" if flip else "copy"
    aria = (
        f' aria-label="{html.escape(label + ": " + message, quote=True)}"'
        if label
        else ""
    )
    return (
        f'<button class="{cls}" type="button" data-q="{msg_attr}"{aria}>'
        f"{icon.copy_svg}{icon.check_svg}"
        f"<span>{html.escape(label) if label is not None else ui('inquiry_label', lang)}</span></button>"
    )


def _report_link(supplier: Supplier, lang: str, item: str, source: str = "") -> str:
    """Return a link to an editable issue draft with this supplier's details."""
    name = loc(supplier.get("name") or "", lang)
    if not supplier.get("url") or not name or name == "—":
        return ""
    fields = {
        "Item / part IDs": item,
        "Supplier": name,
        "Product / option": loc(
            supplier.get("product") or supplier.get("spec") or "", lang
        ),
        "URL": clean_supplier_url(supplier["url"]),
        "Guide version": manual_version(),
        "Market": VENDOR_FILES[lang].stem,
        "Source": source
        or f"hardware/documents/sourcing/vendors/{VENDOR_FILES[lang].name}",
    }
    details = "\n".join(
        f"- {label}: {value}" for label, value in fields.items() if value
    )
    body = f"{ui('report_prompt', lang)}\n\n\n---\n{details}"
    title = f"Sourcing link: {name}"
    if item:
        title += f" — {item.split('; ', 1)[0]}"
    query = urlencode({"title": title, "body": body})
    href = html.escape(
        f"https://github.com/physiclaw/PhysiClaw/issues/new?{query}", quote=True
    )
    label = html.escape(f"{ui('report_link', lang)}: {name}", quote=True)
    tip = html.escape(ui("report_tip", lang), quote=True)
    return (
        f'<a class="report-link" href="{href}" target="_blank" '
        f'rel="noopener noreferrer" aria-label="{label}" data-tooltip="{tip}">'
        f"{icon.report_svg}</a>"
    )


def render_supplier_offer(
    supplier: Supplier, lang: str, *, item: str = "", source: str = ""
) -> str:
    """Shared supplier name/link and product spec for required and optional items."""
    name = html.escape(loc(supplier.get("name") or "", lang))
    if supplier.get("url"):
        href = html.escape(clean_supplier_url(supplier["url"]), quote=True)
        name = f'<a href="{href}" target="_blank" rel="noopener">{name}</a>'
    product = loc(supplier.get("product") or "", lang)
    product_html = (
        f'<div class="v-prod">{html.escape(product)}</div>' if product else ""
    )
    return (
        f'<div class="v-vendor">{name}</div>{product_html}'
        f"{_report_link(supplier, lang, item, source)}"
    )


def render_supplier_cell(
    supplier: Supplier | None,
    lang: str,
    span: int,
    guide_id: str = "",
    *,
    item: str = "",
) -> str:
    """One supplier cell: the shop name (linked to its url) over its product spec."""
    name = loc(supplier.get("name") or "", lang) if supplier else ""
    if supplier is None or not name:
        return f'<td class="offer pending"{_span_attr(span)}>{ui("pending", lang)}</td>'
    if name == "—":
        return f'<td class="offer na"{_span_attr(span)}>—</td>'
    details_html = ""
    if guide_id and supplier.get("details"):
        label = html.escape(loc(supplier["details"]["label"], lang))
        details_html = (
            f'<button class="guide-open" type="button" data-guide="{guide_id}" '
            f'aria-haspopup="dialog" aria-controls="{guide_id}">{label}</button>'
        )
    cell_class = "offer reportable" if supplier.get("url") else "offer"
    return (
        f'<td class="{cell_class}"{_span_attr(span)}>'
        f"{render_supplier_offer(supplier, lang, item=item)}{details_html}</td>"
    )


def render_supplier_guide_body(details: GuideDetails, lang: str) -> str:
    """Render structured ordering details, escaping data and preserving inline prose."""
    body = f"<h3>{html.escape(loc(details['heading'], lang))}</h3>\n"
    if details.get("instructions"):
        body += f"<p>{loc(details['instructions'], lang)}</p>\n"
    if details.get("steps"):
        body += '<ol class="guide-steps">'
        for step in details["steps"]:
            body += (
                f"<li><h4>{html.escape(loc(step['title'], lang))}</h4>"
                f"<p>{loc(step['text'], lang)}</p>"
            )
            settings_rows = "".join(
                f'<tr><th scope="row">{html.escape(loc(setting["label"], lang))}</th>'
                f"<td>{html.escape(loc(setting['value'], lang))}</td></tr>"
                for setting in step.get("settings", [])
            )
            if settings_rows:
                body += f'<table class="guide-settings"><tbody>{settings_rows}</tbody></table>'
            body += "</li>"
        body += "</ol>"
    rows = []
    for part in details.get("parts", []):
        number = part["part_number"]
        description = html.escape(loc(part["description"], lang))
        qty = html.escape(str(part["qty"]))
        rows.append(
            '<tr><td><div class="guide-part">'
            f"<code>{html.escape(number)}</code>"
            f"{_inquiry_button(number, lang, label=ui('copy', lang))}</div>"
            f'<div class="guide-spec">{description}</div></td>'
            f'<td><span class="guide-qty">{qty}</span></td></tr>'
        )
    if not rows:
        return body
    return body + (
        '<table class="guide-parts"><thead><tr>'
        f'<th scope="col">{ui("th_guide_part", lang)}</th>'
        f'<th scope="col">{ui("th_qty", lang)}</th></tr></thead><tbody>\n'
        + "\n".join(rows)
        + "\n</tbody></table>"
    )


def render_supplier_guides(entries: Sequence[VendorEntry], lang: str) -> str:
    """Keep long supplier instructions outside the BOM table and its checklist."""
    guides = []
    for idx, entry in enumerate(entries):
        suppliers = entry.get("suppliers")
        if not isinstance(suppliers, list):
            continue  # Ditto uses the anchor row's dialog.
        for slot, supplier in enumerate(suppliers[:SUPPLIERS_PER_ROW]):
            if not isinstance(supplier, dict) or not supplier.get("details"):
                continue
            name = loc(supplier.get("name") or "", lang)
            if not name or name == "—":
                continue  # Match the pending/empty cells, which have no dialog action.
            details = supplier["details"]
            guide_id = f"supplier-guide-{idx}-{slot}"
            title = html.escape(loc(details["title"], lang))
            body = render_supplier_guide_body(details, lang)
            guides.append(
                f'<dialog class="supplier-guide" id="{guide_id}" '
                f'aria-label="{title}">'
                '<form method="dialog" class="guide-close">'
                f'<button aria-label="{ui("close", lang)}" title="{ui("close", lang)}" autofocus>'
                '<span aria-hidden="true">×</span></button></form>'
                f'<div class="guide-body">{body}</div>'
                "</dialog>"
            )
    return "".join(guides)


def render_accessories(
    accessories: Iterable[Supplier], lang: str, *, item: str = ""
) -> str:
    """Variant-specific purchases within a part's note; never checklist rows."""
    offers = []
    for accessory in accessories:
        spec = loc(accessory.get("spec") or "", lang)
        name = html.escape(loc(accessory["name"], lang))
        href = html.escape(clean_supplier_url(accessory["url"]), quote=True)
        spec_html = (
            f'<div class="accessory-spec">{html.escape(spec)}</div>' if spec else ""
        )
        offers.append(
            '<div class="accessory-offer reportable">'
            f'<a href="{href}" target="_blank" rel="noopener">{name}</a>'
            f"{spec_html}{_report_link(accessory, lang, item)}</div>"
        )
    return f'<div class="note-accessory">{"".join(offers)}</div>'


def render_optional_tools(tools: Sequence[OptionalTool], lang: str) -> str:
    """Use the sourcing table's cells and supplier renderer, with one supplier column."""
    if not tools:
        return ""
    rows = []
    for tool in tools:
        name = loc(tool["name"], lang)
        spec = loc(tool.get("spec") or "", lang)
        spec_html = f'<div class="tool-spec">{html.escape(spec)}</div>' if spec else ""
        purpose = html.escape(loc(tool["purpose"], lang))
        item = name
        if tool.get("spec"):
            item += f" ({spec})"
        offers = "".join(
            f'<div class="supplier-offer{" reportable" if supplier.get("url") else ""}">'
            f"{render_supplier_offer(supplier, lang, item=item, source='hardware/documents/sourcing/optional_tools.json')}</div>"
            for supplier in tool.get("sources", {}).get(lang, [])
            if loc(supplier.get("name") or "", lang).strip()
        )
        offer_class = "offer" if offers else "offer pending"
        rows.append(
            f'<tr><td class="comp">{html.escape(name)}{spec_html}</td>'
            f'<td class="desc">{purpose}</td><td class="{offer_class}">'
            f"{offers or ui('pending', lang)}</td></tr>"
        )
    headings = "".join(
        f'<th scope="col">{ui(key, lang)}</th>'
        for key in ("th_tool", "th_desc", "supplier_n")
    )
    return (
        '<section class="optional-tools" aria-labelledby="optional-tools-title">'
        f'<h2 id="optional-tools-title">{ui("optional_tools_title", lang)}</h2>'
        '<div class="table-wrap"><table class="sourcing optional-sourcing" aria-labelledby="optional-tools-title">'
        f"<thead><tr>{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        "</div></section>"
    )


def render_table(
    rows: Sequence[PurchasingRow], entries: Sequence[VendorEntry], lang: str
) -> str:
    """Render the shared purchasing rows and their matching vendor entries.

    Consecutive rows can share supplier, reference-price, or note cells.
    """
    ids = [r["part_id"] for r in rows]
    cls_span = _rowspans(rows, lambda r: r["cls"]["en"])
    comp_span = _rowspans(rows, lambda r: (r["cls"]["en"], r["component"]["en"]))

    ref_spans, refs = ditto_walk([e.get("ref") for e in entries], "ref", ids)
    note_spans, notes = ditto_walk([e.get("note") for e in entries], "note", ids)
    sup_walks = [
        ditto_walk(col, f"suppliers[{j}]", ids)
        for j, col in enumerate(supplier_columns(entries))
    ]
    # The inquiry has no cell of its own — it rides as a copy control inside
    # the part's note ({inquiry}), so only its resolved values are used.
    _, inquiries = ditto_walk([e.get("inquiry") for e in entries], "inquiry", ids)

    def report_item(index: int, span: int) -> str:
        return "; ".join(
            f"{loc(part['component'], lang)} ({part['part_id']})"
            for part in rows[index : index + span]
        )

    body: list[str] = []
    bought_label = ui("th_bought", lang)
    for idx, row in enumerate(rows):
        comp = loc(row["component"], lang)
        cells = ""
        if cls_span[idx]:
            cells += f'<td class="cls"{_span_attr(cls_span[idx])}>{loc(row["cls"], lang)}</td>'
        if comp_span[idx]:
            cells += f'<td class="comp"{_span_attr(comp_span[idx])}>{comp}</td>'
        # Identify the checkbox by part name as well as its column heading.
        aria = html.escape(f"{bought_label}: {comp}", quote=True)
        cells += (
            f'<td class="spec">{loc(row["spec"], lang)}</td>'
            f'<td class="qty">{row["qty"]}</td>'
            f'<td class="desc">{loc(row["desc"], lang)}</td>'
            f'<td class="get"><input type="checkbox" aria-label="{aria}"></td>'
        )

        message = loc(inquiries[idx] or "", lang)
        for slot, (spans, col) in enumerate(sup_walks):
            if spans[idx]:
                cells += render_supplier_cell(
                    col[idx],
                    lang,
                    spans[idx],
                    f"supplier-guide-{idx}-{slot}",
                    item=report_item(idx, spans[idx]),
                )
        if ref_spans[idx]:
            ref = loc(refs[idx] or "", lang) or "—"
            cells += (
                f'<td class="ref"{_span_attr(ref_spans[idx])}>{html.escape(ref)}</td>'
            )
        if note_spans[idx]:
            # Notes are prose — emitted as trusted HTML, like the manual's
            # content strings.
            note = loc(notes[idx] or "", lang)
            if "{inquiry}" in note:
                if not message:
                    raise BuildError(
                        f"note of entry {ids[idx]!r} uses "
                        "{inquiry} but the part has no inquiry message"
                    )
                note = note.replace(
                    "{inquiry}", _inquiry_button(message, lang, flip=True)
                )
            accessories = entries[idx].get("accessories")
            if accessories:
                note += render_accessories(
                    accessories, lang, item=report_item(idx, note_spans[idx])
                )
            cells += f'<td class="note"{_span_attr(note_spans[idx])}>{note or "—"}</td>'

        # Only class starts get a heavier separator; the full cell grid
        # already delineates components, so no `sub` class here.
        row_cls = ' class="grp"' if cls_span[idx] else ""
        body.append(f'<tr{row_cls} data-pid="{row["part_id"]}">{cells}</tr>')

    supplier_ths = "".join(
        f"<th>{ui('supplier_n', lang)} {j + 1}</th>" for j in range(SUPPLIERS_PER_ROW)
    )
    head = (
        f"<tr><th>{ui('th_cls', lang)}</th><th>{ui('th_component', lang)}</th>"
        f"<th>{ui('th_spec', lang)}</th><th>{ui('th_qty', lang)}</th>"
        f"<th>{ui('th_desc', lang)}</th>"
        f'<th class="get">{ui("th_bought", lang)}</th>'
        f"{supplier_ths}<th>{ui('th_ref', lang)}</th>"
        f"<th>{ui('th_note', lang)}</th></tr>"
    )
    return (
        f'<div class="table-wrap"><table class="sourcing">'
        f"<thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>"
    )


# Both editions use the same checklist script and supply localized labels
# through HTML data attributes. If storage is unavailable, checkboxes still
# work for the current visit. Copy buttons use the browser's Clipboard API.
PAGE_JS = (ASSETS_DIR / "checklist.js").read_text(encoding="utf-8")


def render_document(
    rows: Sequence[PurchasingRow], entries: list[VendorEntry], css: str, lang: str
) -> str:
    entries = resolve_dimensions(entries, source=str(VENDOR_FILES[lang]))
    optional_tools = load_optional_tools(OPTIONAL_TOOLS_FILE)
    # The checklist line sits left-aligned just above the table: the tally
    # (JS fills it from the localized templates) and the reset / highlight
    # buttons (hidden until something is ticked; reset's confirm text rides
    # the button).
    checklist = (
        '<div class="checklist">'
        '<span class="tally" id="tally" '
        f'data-fmt="{html.escape(ui("tally_fmt", lang), quote=True)}" '
        f'data-done="{html.escape(ui("tally_done", lang), quote=True)}"></span>'
        '<button id="reset" type="button" hidden '
        f'data-confirm="{html.escape(ui("reset_confirm", lang), quote=True)}">'
        f"{ui('reset', lang)}</button>"
        f'<button class="hl" id="hl" type="button" hidden>{ui("hl", lang)}</button>'
        "</div>"
    )
    body = (
        '<div class="wrap">'
        f'<header class="mast"><h1>{ui("h1", lang)}</h1>'
        f'<span class="url">{URL_MARK}</span></header>'
        f"{checklist}{render_table(rows, entries, lang)}"
        f"{render_optional_tools(optional_tools, lang)}</div>"
        f"{render_supplier_guides(entries, lang)}"
    )
    body = typeset_quantities(body)
    # A revision starts clean; both languages share the same state key.
    # The prefix lets the script remove stale revisions.
    store_key = f"{STORE_PREFIX}{manual_version()}"
    return (
        f'<!DOCTYPE html>\n<html lang="{HTML_LANG[lang]}">\n<head>\n'
        '<meta charset="UTF-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{ui('doc_title', lang)}</title>\n"
        f"<style>\n{css}</style>\n</head>\n"
        f'<body data-store-key="{html.escape(store_key, quote=True)}" '
        f'data-store-prefix="{html.escape(STORE_PREFIX, quote=True)}" '
        f'data-opened-label="{html.escape(ui("opened_link", lang), quote=True)}">\n{body}\n'
        f"<script>\n{PAGE_JS}</script>\n</body>\n</html>\n"
    )


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build(langs: Iterable[str], out_dir: Path, scaffold: bool) -> list[Path]:
    rows = load_bom_rows()
    css = STYLES_CSS.read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for lang in langs:
        vendor_file = VENDOR_FILES[lang]
        with buildlog.step(f"Load sourcing [{lang}]"):
            entries, added, stale = sync_entries(
                rows, load_sourcing_data(vendor_file), source=vendor_file.name
            )
        # Finish this edition before replacing its authored vendor rows.
        path = out_dir / LANG_FILENAME[lang]
        with buildlog.step(f"Render HTML [{lang}]"):
            path.write_text(
                render_document(rows, entries, css, lang),
                encoding="utf-8",
                newline="\n",
            )
        if scaffold or not vendor_file.exists():
            write_sourcing_file(entries, vendor_file)
            buildlog.event(
                "vendors_synced",
                vendor_file.name,
                level="debug",
                path=str(vendor_file),
                added=added,
            )
        elif added:
            buildlog.event(
                "vendors_missing",
                f"Run with --scaffold to add missing entries to {vendor_file.name}",
                level="warning",
                path=str(vendor_file),
                missing=added,
            )
        if stale:
            buildlog.event(
                "vendors_stale",
                f"Stale entries in {vendor_file.name}",
                level="warning",
                path=str(vendor_file),
                stale=stale,
            )
        written.append(path)
    return written


@locked_main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--lang",
        choices=("en", "zh", "all"),
        default="all",
        help="language(s) to render (default: all)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_DIR,
        help="output directory (default: hardware/output/sourcing)",
    )
    parser.add_argument(
        "--scaffold",
        action="store_true",
        help="after each edition builds, save its vendor rows in BOM order, adding missing IDs and removing stale ones",
    )
    buildlog.add_arguments(parser)
    args = parser.parse_args()

    langs = ["en", "zh"] if args.lang == "all" else [args.lang]
    out = args.out.resolve()
    with buildlog.command(
        "Hardware sourcing guide", args, name="sourcing", output_dir=out
    ) as run:
        written = build(langs, out, scaffold=args.scaffold)
        run.artifacts(written)


if __name__ == "__main__":
    main()
