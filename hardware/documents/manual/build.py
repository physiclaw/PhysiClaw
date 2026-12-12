#!/usr/bin/env python3
"""Render the bilingual PhysiClaw assembly manual from JSON content files.

Each chapter in content/ supplies pages in reading order. The builder
validates them, numbers the pages, and writes an HTML file per language.
By default it copies the illustrations into an assets directory beside
the HTML. Use --assets inline to embed them for offline reading.

Run make hw-manual for HTML or make hw-manual-pdf for HTML and PDF.
PDF output requires Chrome or Chromium, or Edge on Windows with
--browser edge. HTML builds need the source illustrations but no browser.
"""

from __future__ import annotations

import argparse
import re
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Literal

from hardware import buildlog
from hardware.build_lock import locked_main
from hardware.documents import BuildError
from hardware.documents.assets import NOTE_ICONS as NOTE_ICONS
from hardware.documents.assets import icon
from hardware.documents.bom import component_key
from hardware.documents.common import (
    HTML_LANG,
    URL_MARK,
    _rowspans,
    loc,
    manual_version,
    typeset_quantities,
)
from hardware.documents.filenames import MANUALS as LANG_FILENAME
from hardware.documents.manual.assets import (
    ASSETS_SUBDIR,
    Assets,
    ExternalAssets,
    InlineAssets,
    prepare_figures,
)
from hardware.documents.manual.pages import load_pages
from hardware.documents.manual.paginate import assign_page_numbers, paginate_bom_pages
from hardware.documents.manual.types import (
    Figure,
    Label,
    Note,
    OverlayBOM,
    Page,
    PageHead,
    contents_rows,
    purchasing_rows,
)
from hardware.documents.pdf import render_pdf
from hardware.port.desktop import find_browser
from hardware.port.filesystem import is_link, require_local_directory
from hardware.scheme import OUTPUT_DIR as _OUTPUT_ROOT
from hardware.scheme import SVG_NAME_RE

# --------------------------------------------------------------------------- #
# Paths — package files are resolved relative to this file; output paths come
# from hardware.scheme, so the cwd does not matter.
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = SCRIPT_DIR.parent / "assets" / "manual"
STYLES_CSS = ASSETS_DIR / "styles.css"
OUTPUT_DIR = _OUTPUT_ROOT / "manual"


@dataclass(frozen=True)
class Ctx:
    """Language, assets and document date for one manual edition."""

    lang: str
    assets: Assets
    version: str = field(default_factory=manual_version)


# --------------------------------------------------------------------------- #
# Shared sub-renderers
# --------------------------------------------------------------------------- #
def render_note(note: Note, ctx: Ctx) -> str:
    """Render a `.note` block (plain, or an absolute overlay card).

    ``classes`` and the optional ``style`` are emitted verbatim; the body may
    contain its own inline markup (``<p>`` wrappers, ``<a>``, ``<span>``).

    A note with an ``icon`` is a flex callout: a leading SVG icon sits beside a
    ``<div>`` wrapping the heading + body (so the title and text stack, rather
    than becoming separate flex items).
    """
    style = f' style="{note["style"]}"' if note.get("style") else ""
    h3_style = f' style="{note["h3Style"]}"' if note.get("h3Style") else ""
    body = loc(note["body"], ctx.lang)
    # A body already wrapped in block tags (e.g. <p>…</p>) is inserted as-is;
    # a bare run of text gets a single <p> wrapper to match the source markup.
    body_html = body if body.lstrip().startswith("<") else f"<p>{body}</p>"
    heading = f"<h3{h3_style}>{loc(note['h3'], ctx.lang)}</h3>{body_html}"
    inner = (
        f"{NOTE_ICONS[note['icon']]()}<div>{heading}</div>"
        if note.get("icon")
        else heading
    )
    return f'<div class="{note["classes"]}"{style}>{inner}</div>'


def render_bom(bom: OverlayBOM, ctx: Ctx) -> str:
    """Render the bill-of-materials overlay table."""
    rows = "".join(
        f"<tr><td>{loc(r['component'], ctx.lang)}</td>"
        f'<td class="spec">{loc(r["spec"], ctx.lang)}</td>'
        f'<td class="qty">{r["qty"]}</td></tr>'
        for r in bom["rows"]
    )
    headers = [
        {"en": "Component", "zh": "组件"},
        {"en": "Spec", "zh": "规格"},
        {"en": "Qty", "zh": "数量"},
    ]
    head_cells = "".join(f"<th>{loc(h, ctx.lang)}</th>" for h in headers)
    style = f' style="{bom["style"]}"' if bom.get("style") else ""
    return (
        f'<div class="bom"{style}>'
        f'<span class="label">{loc(bom["label"], ctx.lang)}</span>'
        f"<table><thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def figure_alt(fig: Figure) -> str:
    """Accessible alt text for a figure render.

    Authors may pin an exact ``alt`` per figure; otherwise it is derived from
    the SVG ``src``: drop ``.svg``, the annotation name and the trailing ``_camN``,
    then surface the final ``_word`` (e.g. ``exploded``/
    ``assembled``) as a separate word — ``frame_10_extrusion_tnut_exploded_cam0_annotated_nut_insertion.svg``
    becomes ``frame_10_extrusion_tnut exploded``.
    """
    if isinstance(alt := fig.get("alt"), str):
        return alt
    match = SVG_NAME_RE.fullmatch(fig["src"])
    if match:
        return f"{match['stem']} {match['variant']}"
    base = re.sub(r"\.svg$", "", fig["src"])
    return re.sub(r"_([a-z]+)$", r" \1", base)


def render_figure(
    fig: Figure,
    ctx: Ctx,
    extra_class: str = "",
    style_on: Literal["img", "fig"] = "img",
) -> str:
    """Render a `.fig` cell wrapping a lazily-loaded `<img>` for one SVG render.

    ``style_on`` selects where the figure's inline style lands: on the ``<img>``
    (default — e.g. ``object-position`` framing) or on the ``.fig`` wrapper
    (``"fig"`` — e.g. the ``transform`` shifts on full-page main figures, which
    must move the clipped box, not the image inside it).
    """
    cls = f"fig {extra_class}".strip()
    style = fig.get("style") or ""
    attr = f' style="{style}"' if style else ""
    fig_attr = attr if style_on == "fig" else ""
    img_attr = attr if style_on == "img" else ""
    src = ctx.assets.figure(fig["src"])
    return (
        f'<div class="{cls}"{fig_attr}><img src="{src}" alt="{escape(figure_alt(fig))}" '
        f'loading="lazy"{img_attr}></div>'
    )


def render_label(label: Label, ctx: Ctx) -> str:
    """Render a free-floating absolutely-positioned text label over the figure."""
    return f'<div style="{label["style"]}">{loc(label["text"], ctx.lang)}</div>'


def render_notes_and_bom(page: Page, ctx: Ctx) -> str:
    """Render the page overlays: free labels, then notes, then the optional BOM."""
    out = [render_label(lbl, ctx) for lbl in page.get("labels", [])]
    out += [render_note(n, ctx) for n in page.get("notes", [])]
    if "bom" in page:
        out.append(render_bom(page["bom"], ctx))
    return "".join(out)


# --------------------------------------------------------------------------- #
# Shared page chrome
# --------------------------------------------------------------------------- #
def render_head(head: PageHead | None, ctx: Ctx) -> str:
    """Render the masthead, including the site mark even when the title is empty.

    Chapter openers put the title in the body and can omit the head field.
    """
    title_html = ""
    if head and "title" in head:
        title_html = loc(head["title"], ctx.lang)
        if head.get("small"):
            title_html += f"<small>{head['small']}</small>"
    return (
        '<div class="head">'
        f'<span class="title">{title_html}</span>'
        f'<span class="url">{URL_MARK}</span></div>'
    )


def render_foot(page: Page) -> str:
    """Render the footer: page number, a rule, then the page number again.

    The number is assigned by position in ``assign_page_numbers`` — never
    hardcoded in the content JSON."""
    num = page["_pageno"]
    return f'<div class="foot"><span>{num}</span><span class="rule"></span><span>{num}</span></div>'


def page_shell(page: Page, ctx: Ctx, body: str, section_class: str = "") -> str:
    """Wrap a page body in the standard `.page > .page-inner` chrome.

    This is the single place the header/footer boilerplate is written. Every
    interior page carries the masthead (openers get an empty title), while the
    cover and back render their own bespoke chrome and so opt out via
    ``section_class``. They keep their page IDs but have no `.foot`.
    """
    cls = f"page {section_class}".strip()
    # Each page's semantic ``page`` id doubles as its HTML anchor (so TOC and
    # any cross-links can target it); the printed number comes from position.
    # ``assign_page_numbers`` guarantees every page carries a ``page`` id.
    anchor = f' id="{escape(page["page"])}"'
    bespoke = section_class in ("cover", "back")
    head = "" if bespoke else render_head(page.get("head"), ctx)
    # Every interior page carries a numbered footer; the cover and back don't.
    foot = "" if bespoke else render_foot(page)
    return (
        f'<section class="{cls}"{anchor}>'
        f'<div class="page-inner">{head}{body}{foot}</div></section>'
    )


# --------------------------------------------------------------------------- #
# Per-type page renderers
# --------------------------------------------------------------------------- #
def render_cover(page: Page, ctx: Ctx) -> str:
    # The cover render is the largest above-the-fold image; it is preloaded in
    # <head> for a fast LCP.
    render_src = ctx.assets.figure(page["render"]["src"])
    body = (
        f'<div class="stripes">{icon.cover_stripes_svg}</div>'
        '<div class="brand"><div class="mark">'
        f'<img src="{ctx.assets.crab}" alt="PhysiClaw logo">'
        '<span class="word">PhysiClaw<span class="tld">.ai</span></span>'
        "</div></div>"
        f'<div class="render"><img src="{render_src}" '
        'alt="PhysiClaw.ai, fully assembled"></div>'
        '<div class="title-block">'
        f"<h1>{loc(page['title'], ctx.lang)}</h1>"
        f'<p class="tag"> {loc(page["tag"], ctx.lang)} </p>'
        '<div class="red-rule"></div></div>'
        f'<div class="ver">VERSION {ctx.version}</div>'
    )
    return page_shell(page, ctx, body, "cover")


def render_toc(page: Page, ctx: Ctx) -> str:
    # Each row references a page by its semantic ``page`` id; the number is
    # resolved from that page's position (see assign_page_numbers), so the TOC
    # never hardcodes page numbers either.
    rows = "".join(
        f'<a class="toc-row" href="#{escape(r["page"])}">'
        f"<span>{loc(r['label'], ctx.lang)}</span>"
        f'<span class="pg">{r["_pgno"]:02d}</span></a>'
        for r in contents_rows(page)
    )
    return page_shell(page, ctx, f'<div class="toc-grid">{rows}</div>')


def render_intro(page: Page, ctx: Ctx) -> str:
    notes = "".join(render_note(n, ctx) for n in page["notes"])
    link_cells = []
    for link in page["links"]:
        logo = (
            icon.github_svg
            if link["logo"] == "github"
            else f'<img src="{ctx.assets.crab}" alt="">'
        )
        link_cells.append(
            f'<div class="intro-logo">{logo}'
            f'<span class="word">{loc(link["word"], ctx.lang)}</span></div>'
            f'<a class="intro-url" href="{escape(link["url"])}">{escape(link["url"])}</a>'
        )
    body = (
        f'<div class="intro-body">{notes}'
        f'<div class="intro-links">{"".join(link_cells)}</div></div>'
    )
    return page_shell(page, ctx, body)


def render_hardware_ref(page: Page, ctx: Ctx) -> str:
    entries = []
    for e in page["entries"]:
        ref = f'<p class="ref">{loc(e["ref"], ctx.lang)}</p>' if e.get("ref") else ""
        # A rendered SVG (``src``) replaces the dashed-frame placeholder once
        # the part has an icon; entries still carrying only ``iconLabel`` fall
        # back to the placeholder so a half-populated page still builds.
        if e.get("src"):
            icon_markup = (
                f'<img src="{ctx.assets.figure(e["src"])}" '
                f'alt="{escape(loc(e["h3"], ctx.lang))}" loading="lazy" decoding="async">'
            )
        else:
            icon_markup = icon.hardware_placeholder_svg(e["iconLabel"])
        entries.append(
            f'<div class="hw-entry"><div class="icon">{icon_markup}</div>'
            '<div class="note">'
            f"<h3>{loc(e['h3'], ctx.lang)}</h3><p>{loc(e['body'], ctx.lang)}</p>{ref}"
            "</div></div>"
        )
    # Row count is a pure layout concern — `.hw-grid` uses `grid-auto-rows`
    # so the rows fill the fixed height evenly whatever the entry count is.
    return page_shell(page, ctx, f'<div class="hw-grid">{"".join(entries)}</div>')


def render_printed_parts(page: Page, ctx: Ctx) -> str:
    before = "".join(render_note(n, ctx) for n in page["notesBefore"])
    specs = "".join(
        f'<div class="spec-item"><p class="k">{loc(s["k"], ctx.lang)}</p>'
        f'<p class="v">{loc(s["v"], ctx.lang)}</p></div>'
        for s in page["specs"]
    )
    after = "".join(render_note(n, ctx) for n in page["notesAfter"])
    body = (
        f'<div class="print-page">{before}'
        f'<div class="spec-grid">{specs}</div>{after}</div>'
    )
    return page_shell(page, ctx, body)


def render_opener(page: Page, ctx: Ctx) -> str:
    body = (
        '<div class="opener">'
        f'<div class="secnum">{loc(page["secnum"], ctx.lang)}</div>'
        f"<h1>{loc(page['h1'], ctx.lang)}</h1>"
        f'<p class="lede"> {loc(page["lede"], ctx.lang)} </p>'
        '<div class="bar"></div></div>'
    )
    return page_shell(page, ctx, body)


def render_solo(page: Page, ctx: Ctx) -> str:
    figs = "".join(render_figure(f, ctx) for f in page["figures"])
    body = f'<div class="solo">{figs}</div>{render_notes_and_bom(page, ctx)}'
    return page_shell(page, ctx, body)


def render_tall_left(page: Page, ctx: Ctx) -> str:
    figures = page["figures"]
    # figures[0] is the tall LEFT cell; the rest stack on the right in order.
    cells = [render_figure(figures[0], ctx, "tall")]
    cells += [render_figure(f, ctx) for f in figures[1:]]
    cls = "tall-left hero" if page.get("variant") == "hero" else "tall-left"
    grid_style = f' style="{page["gridStyle"]}"' if page.get("gridStyle") else ""
    body = (
        f'<div class="{cls}"{grid_style}>{"".join(cells)}</div>'
        f"{render_notes_and_bom(page, ctx)}"
    )
    return page_shell(page, ctx, body)


def render_wide_top(page: Page, ctx: Ctx) -> str:
    figures = page["figures"]
    # figures[0] is the wide TOP cell; the rest sit below in order.
    cells = [render_figure(figures[0], ctx, "wide")]
    cells += [render_figure(f, ctx) for f in figures[1:]]
    body = (
        f'<div class="wide-top">{"".join(cells)}</div>{render_notes_and_bom(page, ctx)}'
    )
    return page_shell(page, ctx, body)


def render_main_inset_br(page: Page, ctx: Ctx) -> str:
    # By default overlays are positioned relative to the page. With
    # notesInside they use the main figure's box as their reference.
    figs = [render_figure(page["main"], ctx, "main", style_on="fig")]
    if inset := page.get("inset"):
        figs.append(render_figure(inset, ctx, "inset", style_on="fig"))
    overlays = render_notes_and_bom(page, ctx)
    if page.get("notesInside"):
        body = f'<div class="main-inset-br">{"".join(figs)}{overlays}</div>'
    else:
        body = f'<div class="main-inset-br">{"".join(figs)}</div>{overlays}'
    return page_shell(page, ctx, body)


def render_back(page: Page, ctx: Ctx) -> str:
    sub = f"<div>{loc(page['sub'], ctx.lang)}</div>" if page.get("sub") else ""
    body = (
        f'<div class="corner">{icon.back_corner_svg}</div>'
        '<div class="top">'
        f'<div class="stamp">{loc(page["stamp"], ctx.lang)}</div>'
        f"<h2>{loc(page['h2'], ctx.lang)}</h2>"
        f'<p class="quote"> {loc(page["quote"], ctx.lang)} </p></div>'
        '<div class="bottom"><div class="brand-line">'
        f'<img class="footmark" src="{ctx.assets.crab}" alt="PhysiClaw logo">'
        f"<div><div><strong>{loc(page['brand'], ctx.lang)}</strong></div>{sub}</div>"
        "</div></div>"
    )
    return page_shell(page, ctx, body, "back")


def render_bom_page(page: Page, ctx: Ctx) -> str:
    """Full-page consolidated bill of materials — a five-column table
    (Class / Component / Spec / Qty / Application). Rows are grouped so the Class
    cell merges over all its components and each Component cell merges over its
    specs (two-level rowspan). Spans are computed per page, so a class split
    across a page break simply repeats its label on the continuation page. Rows
    are authored in ``documents/bom/bom.json``; ``paginate_bom_pages`` splits an
    over-long list across continuation pages."""
    rows = purchasing_rows(page)
    cls_span = _rowspans(rows, lambda r: r["cls"]["en"])
    comp_span = _rowspans(rows, component_key)

    body_parts: list[str] = []
    for idx, r in enumerate(rows):
        cells = ""
        if cls_span[idx]:
            cells += f'<td class="cls" rowspan="{cls_span[idx]}">{loc(r["cls"], ctx.lang)}</td>'
        if comp_span[idx]:
            cells += (
                f'<td class="comp" rowspan="{comp_span[idx]}">'
                f"{loc(r['component'], ctx.lang)}</td>"
            )
        # Group separators: "grp" starts a new class, "sub" a new component.
        row_name = "grp" if cls_span[idx] else "sub" if comp_span[idx] else ""
        row_cls = f' class="{row_name}"' if row_name else ""
        body_parts.append(
            f"<tr{row_cls}>{cells}"
            f'<td class="spec">{loc(r["spec"], ctx.lang)}</td>'
            f'<td class="qty">{r["qty"]}</td>'
            f'<td class="desc">{loc(r["desc"], ctx.lang)}</td></tr>'
        )

    headers = [
        {"en": "Class", "zh": "类别"},
        {"en": "Component", "zh": "组件"},
        {"en": "Spec", "zh": "规格"},
        {"en": "Qty", "zh": "数量"},
        {"en": "Application", "zh": "用途"},
    ]
    head_cells = "".join(f"<th>{loc(h, ctx.lang)}</th>" for h in headers)
    table = (
        '<table class="bom-table"><thead><tr>'
        f"{head_cells}"
        f"</tr></thead><tbody>{''.join(body_parts)}</tbody></table>"
    )
    # The masthead title already reads "Bill of materials" (with the "(cont.)"
    # marker on overflow pages), so no small in-body label is rendered — the
    # table gets that vertical room instead.
    body = f'<div class="bom-page">{table}</div>'
    return page_shell(page, ctx, body)


# Dispatch table: page "type" -> renderer.
RENDERERS: dict[str, Callable[[Page, Ctx], str]] = {
    "cover": render_cover,
    "toc": render_toc,
    "intro": render_intro,
    "hardware-ref": render_hardware_ref,
    "printed-parts": render_printed_parts,
    "opener": render_opener,
    "solo": render_solo,
    "tall-left": render_tall_left,
    "wide-top": render_wide_top,
    "main-inset-br": render_main_inset_br,
    "bom": render_bom_page,
    "back": render_back,
}


# --------------------------------------------------------------------------- #
# Document assembly
# --------------------------------------------------------------------------- #
def cover_render_src(pages: Sequence[Page], ctx: Ctx) -> str | None:
    """The cover render's resolved src, for preloading (None if no cover)."""
    cover = next((p for p in pages if p["type"] == "cover"), None)
    return ctx.assets.figure(cover["render"]["src"]) if cover else None


def cover_title(pages: Sequence[Page], ctx: Ctx) -> str:
    """The cover's localized title, reused as the browser-tab <title> so the
    two never drift (and the ZH manual gets a ZH tab title)."""
    cover = next((p for p in pages if p["type"] == "cover"), None)
    return (
        loc(cover["title"], ctx.lang)
        if cover and "title" in cover
        else "PhysiClaw Assembly Manual"
    )


def render_document(pages: Sequence[Page], css: str, ctx: Ctx) -> str:
    """Assemble the full HTML document for one language."""
    sections = typeset_quantities(
        "\n".join(RENDERERS[p["type"]](p, ctx) for p in pages)
    )
    src = cover_render_src(pages, ctx)
    preload = ctx.assets.preload(src) if src else ""
    return (
        f'<!DOCTYPE html>\n<html lang="{HTML_LANG[ctx.lang]}">\n<head>\n'
        '<meta charset="UTF-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{cover_title(pages, ctx)}</title>\n"
        f"{preload}\n<style>\n{css}</style>\n</head>\n<body>\n"
        f"{sections}\n</body>\n</html>\n"
    )


def _clear_output_dir(out_dir: Path) -> None:
    """Remove HTML and PDF files in out_dir and SVG files in its assets subdirectory.

    Cleanup matches by extension, including files left by a different language
    or asset mode. Use a directory dedicated to manual output.
    """
    assets = out_dir / ASSETS_SUBDIR
    if is_link(assets):
        raise BuildError(f"Cannot clean a linked assets directory: {assets}")
    if assets.exists() and not assets.is_dir():
        raise BuildError(f"Expected an assets directory: {assets}")
    targets = [
        (out_dir, "*.html"),
        (out_dir, "*.pdf"),
        (assets, "*.svg"),
    ]
    files = [path for directory, pattern in targets for path in directory.glob(pattern)]
    for path in files:
        if not path.is_symlink() and not path.is_file():
            raise BuildError(f"Expected a manual output file: {path}")
    for path in files:
        path.unlink()
    buildlog.event(
        "outputs_cleared", "Cleared stale files", level="debug", count=len(files)
    )


def build(
    langs: Iterable[str],
    out_dir: Path,
    inline: bool,
    pdf: bool = False,
    *,
    browser: str = "chrome",
) -> list[Path]:
    """Render the requested languages into ``out_dir`` and return written files.

    Finish all selected editions in a temporary directory before clearing old
    outputs. A missing illustration or a failed print keeps the last build usable.
    """
    browser_path = find_browser(browser) if pdf else None
    if pdf and browser_path is None:
        raise BuildError(f"PDF requested but browser '{browser}' was not found")
    with buildlog.step("Load and number pages"):
        css = STYLES_CSS.read_text(encoding="utf-8")
        pages = load_pages()
        # Split the BOM before assigning the footer and contents page numbers.
        paginate_bom_pages(pages)
        assign_page_numbers(pages)
    require_local_directory(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_figures()
    assets: Assets = InlineAssets() if inline else ExternalAssets()

    with tempfile.TemporaryDirectory(dir=out_dir) as staging:
        stage = Path(staging)
        written = _render_editions(langs, stage, assets, pages, css, browser_path)
        if not written:
            return []
        _clear_output_dir(out_dir)
        for source in sorted(stage.rglob("*")):
            target = out_dir / source.relative_to(stage)
            if source.is_dir():
                target.mkdir(exist_ok=True)
            else:
                source.replace(target)
    return [out_dir / path.name for path in written]


def _render_editions(
    langs: Iterable[str],
    out_dir: Path,
    assets: Assets,
    pages: Sequence[Page],
    css: str,
    browser_path: str | None,
) -> list[Path]:
    """Write HTML and shared illustrations before printing any PDFs."""
    version = manual_version()
    written: list[Path] = []
    docs: dict[str, Path] = {}
    for lang in langs:
        path = out_dir / LANG_FILENAME[lang]
        with buildlog.step(f"Render HTML [{lang}]"):
            path.write_text(
                render_document(pages, css, Ctx(lang, assets, version)),
                encoding="utf-8",
                newline="\n",
            )
        written.append(path)
        docs[lang] = path
    with buildlog.step("Write assets"):
        assets.emit(out_dir)  # external mode writes the shared assets/ dir once.

    if browser_path is not None:
        for lang, path in docs.items():
            pdf_path = path.with_suffix(".pdf")
            with buildlog.step(f"Render PDF [{lang}]"):
                if not render_pdf(
                    path.read_text(encoding="utf-8"), pdf_path, browser_path
                ):
                    raise BuildError(f"PDF render failed: {pdf_path.name}")
            written.append(pdf_path)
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
        "--assets",
        choices=("external", "inline"),
        default="external",
        help="external: lazy-loaded sidecar files (default); inline: one self-contained file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_DIR,
        help="output directory (default: hardware/output/manual)",
    )
    parser.add_argument(
        "--pdf",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="also render a PDF per language (default: off — HTML only)",
    )
    parser.add_argument(
        "--browser",
        choices=("chrome", "edge"),
        default="chrome",
        help="browser for --pdf: Chrome/Chromium or Edge on Windows (default: chrome)",
    )
    buildlog.add_arguments(parser)
    args = parser.parse_args()

    langs = ["en", "zh"] if args.lang == "all" else [args.lang]
    out = args.out.absolute()
    with buildlog.command(
        "Hardware manual", args, name="manual", output_dir=out
    ) as run:
        written = build(
            langs,
            out,
            inline=args.assets == "inline",
            pdf=args.pdf,
            browser=args.browser,
        )
        run.artifacts(written)


if __name__ == "__main__":
    main()
