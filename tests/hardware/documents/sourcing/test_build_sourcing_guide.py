"""Tests for hardware/documents/sourcing/build.py — the pure data logic."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from hardware.assembly.travel_ranges import X_RAIL_LENGTH
from hardware.documents import BuildError
from hardware.documents.bom import PurchasingRow
from hardware.documents.common import loc
from hardware.documents.filenames import SOURCING as LANG_FILENAME
from hardware.documents.sourcing import VENDOR_FILES, urls
from hardware.documents.sourcing import build as bsg
from hardware.documents.sourcing.links import clean_supplier_url
from hardware.documents.sourcing.loader import load_optional_tools, write_sourcing_file
from hardware.documents.sourcing.rows import ditto_walk, supplier_columns, sync_entries
from hardware.documents.sourcing.types import (
    Accessory,
    GuideDetails,
    OptionalTool,
    Supplier,
    VendorEntry,
)


def bom_row(pid: str) -> PurchasingRow:
    return {
        "part_id": pid,
        "component": {"en": pid},
        "qty": "1",
        "desc": "",
        "spec": {"en": "spec"},
        "cls": {"en": "Frame"},
    }


def _vendor_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: list[PurchasingRow],
    content: str,
) -> Path:
    vendor = tmp_path / "global.json"
    vendor.write_text(content, encoding="utf-8")
    monkeypatch.setattr(bsg, "VENDOR_FILES", {"en": vendor})
    monkeypatch.setattr(bsg, "load_purchasing_rows", lambda: rows)
    return vendor


def test_sync_entries_adds_bare_entries_for_missing_rows():
    rows = [bom_row("p1"), bom_row("p2")]

    synced, added, stale = sync_entries(rows, [{"part_id": "p1", "ref": "¥5"}])

    assert (synced, added, stale) == (
        [{"part_id": "p1", "ref": "¥5"}, {"part_id": "p2"}],
        ["p2"],
        [],
    )


def test_sync_entries_reorders_authored_entries_to_bom_order():
    rows = [bom_row("p1"), bom_row("p2")]
    entries: list[VendorEntry] = [
        {"part_id": "p2", "ref": "b"},
        {"part_id": "p1", "ref": "a"},
    ]

    synced, _, _ = sync_entries(rows, entries)

    assert [e["part_id"] for e in synced] == ["p1", "p2"]


@pytest.mark.parametrize("scaffold", [False, True])
@pytest.mark.parametrize(
    "ids",
    [
        ["printed", "rail-x", "rail-y"],
        ["printed", "rail-x"],
        ["printed", "rail-y", "new", "rail-x"],
    ],
)
def test_changed_ditto_offer_cannot_replace_guide_or_vendor_data(
    tmp_path, monkeypatch, ids, scaffold
):
    rows = [bom_row(pid) for pid in ids]
    entries = [
        {"part_id": "printed", "suppliers": [{"name": "Print shop"}]},
        {"part_id": "rail-y", "suppliers": [{"name": "Rail shop"}]},
        {"part_id": "rail-x", "suppliers": "Ditto"},
    ]
    original = json.dumps(entries)
    vendor = _vendor_file(tmp_path, monkeypatch, rows, original)
    guide = tmp_path / LANG_FILENAME["en"]
    guide.write_text("previous guide", encoding="utf-8")
    message = r"global.json.*suppliers\[0\].*rail-x.*change value"
    with pytest.raises(BuildError, match=message):
        bsg.build(["en"], tmp_path, scaffold=scaffold)
    with pytest.raises(BuildError, match=message):
        urls.collect_candidates(rows, {"en": entries})
    assert vendor.read_text(encoding="utf-8") == original
    assert guide.read_text(encoding="utf-8") == "previous guide"


@pytest.mark.parametrize("field", ["ref", "note", "inquiry"])
def test_reordered_ditto_chain_must_keep_the_same_value(field):
    entries = [
        {"part_id": "a", field: "original"},
        {"part_id": "b", field: "Ditto"},
        {"part_id": "c", field: "Ditto"},
        {"part_id": "d", field: "different"},
    ]
    rows = [bom_row(pid) for pid in "abdc"]
    with pytest.raises(BuildError, match=rf"{field}.*'c'.*change value"):
        sync_entries(rows, entries)
    entries[3][field] = "original"
    ordered, added, stale = sync_entries(rows, entries)
    assert [entry["part_id"] for entry in ordered] == list("abdc")
    assert not added and not stale


@pytest.mark.parametrize(
    "original",
    [
        {"note": "{inquiry}", "inquiry": "Quote for A"},
        {
            "note": "Same note",
            "accessories": [{"name": "Adapter", "url": "https://shop.test"}],
        },
    ],
)
def test_ditto_note_keeps_its_accessories_and_copy_button(original):
    entries = [
        {"part_id": "a", **original},
        {"part_id": "b", "note": "Ditto"},
        {"part_id": "c", "note": original["note"], "inquiry": "Quote for C"},
    ]
    with pytest.raises(BuildError, match="note.*'b'.*change value"):
        sync_entries([bom_row(pid) for pid in "acb"], entries)


def test_sync_entries_drops_and_reports_stale_ids():
    synced, _, stale = sync_entries([bom_row("p1")], [{"part_id": "gone"}])

    assert (synced, stale) == ([{"part_id": "p1"}], ["gone"])


def test_sync_entries_with_duplicate_entry_ids_raises():
    entries: list[VendorEntry] = [{"part_id": "p1"}, {"part_id": "p1"}]

    with pytest.raises(BuildError, match="duplicate part_id"):
        sync_entries([bom_row("p1")], entries)


def test_sync_entries_requires_a_json_array():
    with pytest.raises(BuildError, match="must be a JSON array"):
        sync_entries([bom_row("p1")], ({"part_id": "p1"},))  # type: ignore[arg-type]  # Exercise malformed vendor input.


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("suppliers", "Shop"),
        ("suppliers", ["Shop"]),
        ("suppliers", [{}, {}, {}, {"name": "Hidden fourth slot"}]),
        ("suppliers", [{"url": 123}]),
        ("note", {"en": ["bad"]}),
        ("accessories", [{"name": "Adapter"}]),
    ],
)
def test_vendor_data_errors_identify_the_row_before_rendering(field, value):
    with pytest.raises(BuildError, match=rf"global.json row 1 .*p1.*{field}"):
        sync_entries(
            [bom_row("p1")],
            [{"part_id": "p1", field: value}],
            source="global.json",
        )


def test_failed_vendor_replacement_preserves_source(tmp_path, monkeypatch):
    path = tmp_path / "global.json"
    path.write_text("[]", encoding="utf-8")
    before = set(tmp_path.iterdir())

    def fail(*args):
        raise OSError("cannot replace file")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="cannot replace file"):
        write_sourcing_file([{"part_id": "p1"}], path)
    assert path.read_text(encoding="utf-8") == "[]"
    assert set(tmp_path.iterdir()) == before


def test_optional_tool_dimensions_and_nested_validation(tmp_path):
    path = tmp_path / "tools.json"
    tool = {"name": "Key", "purpose": "Assembly", "spec": "{X_RAIL_LENGTH} mm"}
    path.write_text(json.dumps([tool]), encoding="utf-8")
    assert load_optional_tools(path)[0]["spec"] == f"{X_RAIL_LENGTH:g} mm"
    invalid = {**tool, "sources": {"zh": ["Shop"]}}
    path.write_text(json.dumps([invalid]), encoding="utf-8")
    with pytest.raises(BuildError, match=r"tools.json row 1\.sources\.zh\[0\]"):
        load_optional_tools(path)


def test_optional_tools_reject_unknown_source_languages(tmp_path):
    path = tmp_path / "tools.json"
    tool = {"name": "Key", "purpose": "Assembly", "sources": {"cn": []}}
    path.write_text(json.dumps([tool]), encoding="utf-8")
    with pytest.raises(
        BuildError, match=r"tools.json row 1\.sources\.cn: unknown field"
    ):
        load_optional_tools(path)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"note": "{inquiry}"}, "no inquiry message"),
        (
            {"accessories": [{"name": " ", "url": "https://shop.test"}]},
            "empty accessory name",
        ),
        ({"suppliers": ["Ditto"]}, "no row above"),
        ({"suppliers": [{"url": "https://[bad"}]}, "invalid URL"),
        ({"suppliers": [{"url": "https://shop name/"}]}, "invalid URL"),
        (
            {"suppliers": [{"name": "Shop", "product": "https://[bad"}]},
            "product: invalid URL",
        ),
        (
            {"suppliers": [{"name": "Shop", "spec": "https://[bad"}]},
            "spec: invalid URL",
        ),
        ({"note": "{inquiry}", "inquiry": "Send https://[bad"}, "inquiry: invalid URL"),
        ({"ref": "See https://[bad"}, "ref: invalid URL"),
        ({"note": '<a href="https://[bad">Parts</a>'}, "note: invalid URL"),
        ({"note": '<a href="https:///shop">Shop</a>'}, "note: invalid URL"),
    ],
)
def test_sourcing_and_link_review_reject_the_same_invalid_rows(
    tmp_path, monkeypatch, entry, message
):
    rows = [bom_row("part")]
    authored = [{"part_id": "part", **entry}]
    _vendor_file(tmp_path, monkeypatch, rows, json.dumps(authored))
    with pytest.raises(BuildError, match=message):
        bsg.build(["en"], tmp_path / "out", scaffold=False)
    with pytest.raises(BuildError, match=message):
        urls.collect_candidates(rows, {"en": authored})


def test_merged_note_cannot_hide_an_accessory():
    entries: list[VendorEntry] = [
        {"part_id": "one", "note": "See the guide"},
        {
            "part_id": "two",
            "note": "Ditto",
            "accessories": [{"name": "Adapter", "url": "https://example.com"}],
        },
    ]
    rows = [bom_row("one"), bom_row("two")]
    with pytest.raises(BuildError, match="two.*accessories on a merged note"):
        bsg.render_table(rows, entries, "en")


def test_merged_note_cannot_hide_a_different_inquiry():
    rows = [bom_row("one"), bom_row("two")]
    entries: list[VendorEntry] = [
        {"part_id": "one", "note": "{inquiry}", "inquiry": "Quote A"},
        {
            "part_id": "two",
            "note": "Ditto",
            "inquiry": {"en": "Quote A", "zh": "Quote B"},
        },
    ]
    assert bsg.render_table(rows, entries, "en").count('data-q="Quote A"') == 1
    with pytest.raises(BuildError, match="two.*conflicting inquiry"):
        bsg.render_table(rows, entries, "zh")
    with pytest.raises(BuildError, match="two.*conflicting inquiry"):
        urls.collect_candidates(rows, {"zh": entries})


def test_render_table_rejects_mismatched_part_order():
    rows = [bom_row("one"), bom_row("two")]
    with pytest.raises(BuildError, match="purchasing list in order"):
        bsg.render_table(rows, [{"part_id": "two"}, {"part_id": "one"}], "en")


@pytest.mark.parametrize(
    ("original", "message"),
    [
        (
            '[{"part_id":"p1"},{"suppliers":[{"name":"Shop"}]}]',
            r"global\.json row 2.*part_id",
        ),
        ("{", "global.json is not valid JSON"),
        (
            '[{"part_id":"p1","suppliers":[{"url":"first","url":"second"}]}]',
            "global.json: duplicate JSON field 'url'",
        ),
        ('[{"part_id":"p1","note":"{UNKNOWN_LENGTH}"}]', "unknown hardware dimension"),
    ],
    ids=["missing-id", "invalid-json", "duplicate-field", "unknown-dimension"],
)
def test_invalid_vendor_data_survives_scaffolding(
    tmp_path, monkeypatch, original, message
):
    path = _vendor_file(tmp_path, monkeypatch, [bom_row("p1"), bom_row("p2")], original)

    with pytest.raises(BuildError, match=message):
        bsg.build(["en"], tmp_path / "out", scaffold=True)
    assert path.read_text(encoding="utf-8") == original


def test_checklist_preserves_quoted_part_ids():
    pid = 'hinge-1/2"&pin'
    table = bsg.render_table([bom_row(pid)], [{"part_id": pid}], "en")
    assert 'data-pid="hinge-1/2&quot;&amp;pin"' in table


# ── ditto_walk / supplier_columns ─────────────────────────────────────────────


def test_ditto_walk_merges_consecutive_dittos_into_the_anchor_span():
    spans, resolved = ditto_walk(
        ["¥5", "Ditto", "Ditto", "¥9"], "ref", ["a", "b", "c", "d"]
    )

    assert (spans, resolved) == ([3, 0, 0, 1], ["¥5", "¥5", "¥5", "¥9"])


def test_ditto_walk_on_the_first_row_raises_with_the_entry_id():
    with pytest.raises(BuildError, match="'ref' of entry 'p1'"):
        ditto_walk(["Ditto"], "ref", ["p1"])


def test_supplier_columns_expands_a_whole_row_ditto_to_every_slot():
    columns = supplier_columns([{"part_id": "p1", "suppliers": "Ditto"}])

    assert [col[0] for col in columns] == ["Ditto", "Ditto", "Ditto"]


def test_supplier_columns_pads_short_slots_with_none():
    columns = supplier_columns([{"part_id": "p1", "suppliers": [{"name": "shop"}]}])

    assert [col[0] for col in columns] == [{"name": "shop"}, None, None]


def test_empty_supplier_slot_renders_as_pending():
    rows = [bom_row("p1")]
    entries: list[VendorEntry] = [{"part_id": "p1", "suppliers": [""]}]  # type: ignore[list-item]  # Exercise malformed vendor input.

    assert bsg.render_table(rows, entries, "en") == bsg.render_table(
        rows, [{"part_id": "p1"}], "en"
    )


def test_unrecognized_supplier_string_reaches_the_cell_renderer():
    rows = [bom_row("p1")]
    entries: list[VendorEntry] = [{"part_id": "p1", "suppliers": ["Shop"]}]  # type: ignore[list-item]  # Exercise malformed vendor input.

    with pytest.raises(AttributeError, match="get"):
        bsg.render_table(rows, entries, "en")


# ── clean_supplier_url ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://item.taobao.com/item.htm?abbucket=14&id=12345&mi_id=xyz"
            "&skuId=67890&spm=a21xtw.123&xxc=ad",
            "https://item.taobao.com/item.htm?id=12345&skuId=67890",
        ),
        (
            "https://item.taobao.com/item.htm?ns=1&id=98765",
            "https://item.taobao.com/item.htm?id=98765",
        ),
        ("https://shop123.taobao.com/", "https://shop123.taobao.com/"),
        (
            "https://example.com/listing?id=1&color=red",
            "https://example.com/listing?id=1&color=red",
        ),
    ],
    ids=["strips-tracking", "keeps-id-only", "shop-homepage", "non-taobao"],
)
def test_clean_supplier_url_keeps_only_identifying_params(url, expected):
    assert clean_supplier_url(url) == expected


@pytest.mark.parametrize(
    "domain",
    ["aliexpress.us", "aliexpress.com", "www.aliexpress.us", "www.aliexpress.com"],
)
def test_clean_aliexpress_item_url_removes_query_and_fragment(domain):
    base = f"https://{domain}/item/3256809048539619.html"
    assert (
        clean_supplier_url(base + "?spm=tracking&sku_id=123&channel=twinner#details")
        == base
    )
    assert clean_supplier_url(base) == base


@pytest.mark.parametrize(
    "url",
    [
        "https://www.aliexpress.us/store/123?sort=price",
        "https://notaliexpress.us/item/123.html?sku_id=456",
        "https://www.aliexpress.us.example.com/item/123.html?sku_id=456",
        "https://nottaobao.com/item.htm?id=4&color=blue",
        "https://nottmall.com/item.htm?id=4&color=blue",
        "ftp://item.taobao.com/item.htm?id=4&color=blue",
    ],
)
def test_clean_supplier_url_leaves_other_links_unchanged(url):
    assert clean_supplier_url(url) == url


def report_links(markup):
    class Links(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "a" and "report-link" in attrs.get("class", "").split():
                links.append(attrs)

    links: list[dict[str, str]] = []
    Links().feed(markup)
    return links


@pytest.mark.parametrize("lang,market", [("en", "global"), ("zh", "cn")])
@pytest.mark.parametrize(
    "url,expected",
    [
        (
            "https://www.aliexpress.us/item/123.html?spm=tracking#details",
            "https://www.aliexpress.us/item/123.html",
        ),
        (
            "https://detail.tmall.com/item.htm?id=123&skuId=456&spm=tracking",
            "https://detail.tmall.com/item.htm?id=123&skuId=456",
        ),
    ],
)
def test_report_opens_encoded_issue_draft_with_listing_context(
    monkeypatch, lang, market, url, expected
):
    monkeypatch.setattr(bsg, "manual_version", lambda: "2026-10-16")
    supplier: Supplier = {"name": 'Shop <"&> 商家', "url": url, "product": 'M3 & 5/16"'}
    markup = bsg.render_supplier_cell(supplier, lang, 1, item="Stylus tip (tip)")
    (link,) = report_links(markup)
    target = urlsplit(link["href"])
    query = parse_qs(target.query)
    assert (target.scheme, target.netloc, target.path) == (
        "https",
        "github.com",
        "/physiclaw/PhysiClaw/issues/new",
    )
    assert set(query) == {"title", "body"}  # No submission or automatic labels.
    assert query["title"] == [f"Sourcing link: {supplier['name']} — Stylus tip (tip)"]
    body = query["body"][0]
    for value in (
        bsg.ui("report_prompt", lang),
        "Stylus tip (tip)",
        supplier["name"],
        supplier["product"],
        f"URL: {expected}",
        "Guide version: 2026-10-16",
        f"Market: {market}",
        f"Source: hardware/documents/sourcing/vendors/{market}.json",
    ):
        assert value in body
    assert "spm=" not in body and "#details" not in body
    assert link["target"] == "_blank"
    assert set(link["rel"].split()) == {"noopener", "noreferrer"}
    assert bsg.ui("report_link", lang) in link["aria-label"]
    assert supplier["name"] in link["aria-label"]
    assert "title" not in link  # Avoid a second, delayed browser tooltip.
    assert link["data-tooltip"] == ("Something off?" if lang == "en" else "发现问题？")
    assert '<svg viewBox="0 0 24 24"' in markup


@pytest.mark.parametrize(
    "supplier",
    [None, {}, {"name": "Shop"}, {"name": "—", "url": "https://example.com"}],
)
def test_missing_or_unlinked_supplier_has_no_report_action(supplier):
    assert report_links(bsg.render_supplier_cell(supplier, "en", 1)) == []


def test_report_market_follows_vendor_file_instead_of_language(tmp_path, monkeypatch):
    monkeypatch.setitem(VENDOR_FILES, "en", tmp_path / "cn.json")
    supplier: Supplier = {"name": "Shop", "url": "https://example.com"}
    (link,) = report_links(bsg.render_supplier_cell(supplier, "en", 1))
    body = parse_qs(urlsplit(link["href"]).query)["body"][0]
    assert "Market: cn" in body
    assert "Source: hardware/documents/sourcing/vendors/cn.json" in body


def test_shared_supplier_report_identifies_every_covered_part():
    rows = [bom_row(pid) for pid in ("p1", "p2", "p3")]
    entries: list[VendorEntry] = [
        {
            "part_id": "p1",
            "suppliers": [{"name": "Shop", "url": "https://example.com"}],
        },
        {"part_id": "p2", "suppliers": "Ditto"},
        {"part_id": "p3"},
    ]
    table = bsg.render_table(rows, entries, "en")
    (link,) = report_links(table)
    body = parse_qs(urlsplit(link["href"]).query)["body"][0]
    assert "(p1)" in body and "(p2)" in body and "p3" not in body
    assert table.count('type="checkbox"') == 3


def test_accessory_report_carries_its_own_vendor_and_selection():
    rows = [bom_row("tip")]
    entry: VendorEntry = {
        "part_id": "tip",
        "accessories": [
            {
                "name": "Adapter shop",
                "url": "https://example.com/adapter",
                "spec": "M3-M5, 5 mm",
            }
        ],
    }
    (link,) = report_links(bsg.render_table(rows, [entry], "en"))
    body = parse_qs(urlsplit(link["href"]).query)["body"][0]
    assert "(tip)" in body
    assert "Supplier: Adapter shop" in body
    assert "Product / option: M3-M5, 5 mm" in body
    assert "URL: https://example.com/adapter" in body
    assert "vendors/global.json" in body


@pytest.mark.parametrize(
    ("field", "offer_class", "fields", "expected"),
    [
        ("suppliers", "v-prod", {"spec": "8 mm"}, "8 mm"),
        ("accessories", "accessory-spec", {"product": "Adapter"}, "Adapter"),
        ("suppliers", "v-prod", {"product": "Bolt", "spec": "8 mm"}, "Bolt · 8 mm"),
    ],
)
def test_guide_report_and_url_review_show_the_same_option(
    field, offer_class, fields, expected
):
    offer = {"name": "Shop", "url": "https://item.taobao.com/item.htm?id=1", **fields}
    rows = [bom_row("p1")]
    entries, _, _ = sync_entries(rows, [{"part_id": "p1", field: [offer]}])
    table = bsg.render_table(rows, entries, "en")
    assert f'class="{offer_class}">{expected}</div>' in table
    (link,) = report_links(table)
    assert (
        f"Product / option: {expected}"
        in parse_qs(urlsplit(link["href"]).query)["body"][0]
    )
    (candidate,) = urls.collect_candidates(rows, {"en": entries})
    assert candidate.usages[0].product == expected


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_optional_tool_reports_point_to_tool_data_in_the_selected_market(lang):
    tool: OptionalTool = {
        "name": {"en": "Hex key", "zh": "内六角扳手"},
        "spec": '3/16"',
        "purpose": "Camera mount",
        "sources": {lang: [{"name": "Tool shop", "url": "https://example.com/key"}]},
    }
    (link,) = report_links(bsg.render_optional_tools([tool], lang))
    body = parse_qs(urlsplit(link["href"]).query)["body"][0]
    assert f'{loc(tool["name"], lang)} (3/16")' in body
    assert "Source: hardware/documents/sourcing/optional_tools.json" in body
    assert "URL: https://example.com/key" in body


def test_optional_supplier_without_url_has_no_report_action_or_reserved_corner():
    tool: OptionalTool = {
        "name": "Hex key",
        "purpose": "Camera mount",
        "sources": {"en": [{"name": "Local hardware store"}]},
    }
    section = bsg.render_optional_tools([tool], "en")
    assert "Local hardware store" in section
    assert report_links(section) == []
    assert "reportable" not in section


# ── accessories ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_accessories_stay_in_notes_without_changing_bom_or_checklist(lang):
    rows = [bom_row("tip")]
    accessory: Accessory = {
        "name": "Adapter <M3 & M5>",
        "url": "https://www.aliexpress.us/item/123.html?spm=tracking#details",
    }
    entries: list[VendorEntry] = [
        {
            "part_id": "tip",
            "note": "Required.",
            "accessories": [accessory],
        }
    ]
    table = bsg.render_table(rows, entries, lang)
    assert table.count("data-pid=") == 1
    assert table.count('type="checkbox"') == 1
    assert table.count('class="note-accessory"') == 1
    assert "Also buy" not in table
    assert "另需购买" not in table
    assert "Required." in table
    assert "Adapter &lt;M3 &amp; M5&gt;" in table
    assert 'href="https://www.aliexpress.us/item/123.html"' in table
    entries.append({"part_id": "other", "note": "Ditto"})
    rows.append(bom_row("other"))
    shared = bsg.render_table(rows, entries, lang)
    assert shared.count('class="note-accessory"') == 1
    assert 'class="note" rowspan="2"' in shared


@pytest.mark.parametrize("note", [None, ""])
def test_accessories_render_without_note_text(note):
    rows = [bom_row("tip")]
    entry: VendorEntry = {
        "part_id": "tip",
        "accessories": [{"name": "Adapter", "url": "https://example.com/adapter"}],
    }
    if note is not None:
        entry["note"] = note
    table = bsg.render_table(rows, [entry], "en")
    assert 'class="note-accessory"' in table
    assert 'href="https://example.com/adapter"' in table


def test_accessory_vendors_each_show_link_above_localized_spec():
    accessories: list[Accessory] = [
        {"name": "Vendor 1", "url": "https://example.com/1", "spec": "M3-M5 <5pcs>"},
        {"name": "Vendor 2", "url": "https://example.com/2", "spec": "M3-M5 <5pcs>"},
        {
            "name": "Vendor 3",
            "url": "https://example.com/3",
            "spec": {"en": "10pcs", "zh": "10个"},
        },
    ]
    rendered = bsg.render_accessories(accessories, "en")
    assert rendered.count('class="accessory-spec">M3-M5 &lt;5pcs&gt;</div>') == 2
    assert rendered.count('class="note-accessory"') == 1
    assert rendered.count('class="accessory-offer reportable"') == 3
    assert rendered.count("<a href=") == 3
    assert 'Vendor 1</a><div class="accessory-spec">' in rendered
    assert 'class="accessory-spec">10pcs</div>' in rendered
    assert 'class="accessory-spec">10个</div>' in bsg.render_accessories(
        accessories, "zh"
    )


# ── optional tools ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("lang", ["en", "zh"])
@pytest.mark.parametrize("count", [0, 1, 2])
def test_optional_tools_use_flexible_regional_links_outside_checklist(lang, count):
    sources: list[Supplier] = [
        {
            "name": f"Shop <{i}>",
            "url": f"https://www.aliexpress.us/item/{i}.html?spm=tracking",
            "product": {"en": "Small", "zh": "小号"},
        }
        for i in range(count)
    ]
    tool: OptionalTool = {
        "name": {"en": "Hex key", "zh": "内六角扳手"},
        "spec": '3/16"',
        "purpose": {"en": "Camera <mount>", "zh": "相机<支架>"},
        "sources": {
            lang: sources + [{"name": "", "url": ""}],
            "zh" if lang == "en" else "en": [
                {"name": "Other region", "url": "https://example.com/other"}
            ],
        },
    }

    section = bsg.render_optional_tools([tool], lang)

    assert section.count("<a href=") == count
    assert "Other region" not in section
    assert "data-pid=" not in section
    assert 'type="checkbox"' not in section
    assert ("Hex key" if lang == "en" else "内六角扳手") in section
    assert ("Camera &lt;mount&gt;" if lang == "en" else "相机&lt;支架&gt;") in section
    if count:
        assert bsg.ui("pending", lang) not in section
        assert "Shop &lt;0&gt;</a>" in section
        assert 'href="https://www.aliexpress.us/item/0.html"' in section
        assert ("Small" if lang == "en" else "小号") in section
    else:
        assert f'<td class="offer pending">{bsg.ui("pending", lang)}</td>' in section


def test_empty_optional_tools_omit_the_section():
    assert bsg.render_optional_tools([], "en") == ""


def test_checklists_and_issue_links_share_one_version_per_build(tmp_path, mocker):
    files = {lang: tmp_path / path.name for lang, path in VENDOR_FILES.items()}
    for path in files.values():
        write_sourcing_file(
            [
                {
                    "part_id": "p1",
                    "suppliers": [{"name": "Shop", "url": "https://example.com"}],
                }
            ],
            path,
        )
    mocker.patch.object(bsg, "VENDOR_FILES", files)
    mocker.patch.object(bsg, "load_purchasing_rows", return_value=[bom_row("p1")])
    dates = ["2026-10-15", "2026-10-16"]
    mocker.patch.object(bsg, "manual_version", side_effect=dates)
    for revision in dates:
        guides = bsg.build(["en", "zh"], tmp_path, scaffold=False)
        for guide in guides:
            markup = guide.read_text(encoding="utf-8")
            assert f'data-store-key="{bsg.STORE_PREFIX}{revision}"' in markup
            links = report_links(markup)
            assert links
            for link in links:
                body = parse_qs(urlsplit(link["href"]).query)["body"][0]
                assert f"Guide version: {revision}" in body


@pytest.mark.parametrize("langs", [["en"], ["zh"], ["en", "zh"]])
@pytest.mark.parametrize("scaffold", [False, True])
def test_build_uses_and_scaffolds_only_selected_vendor_files(
    tmp_path, monkeypatch, langs, scaffold
):
    files = {
        "en": tmp_path / "global.json",
        "zh": tmp_path / "cn.json",
    }
    originals = {}
    for lang, path in files.items():
        path.write_text(
            json.dumps([{"part_id": "p1", "suppliers": [{"name": f"shop-{lang}"}]}]),
            encoding="utf-8",
        )
        originals[lang] = path.read_bytes()
    monkeypatch.setattr(bsg, "VENDOR_FILES", files)
    monkeypatch.setattr(
        bsg, "load_purchasing_rows", lambda: [bom_row("p1"), bom_row("p2")]
    )

    def render(rows, entries, css, lang, *, version):
        assert entries[0]["suppliers"][0]["name"] == f"shop-{lang}"
        assert entries[1] == {"part_id": "p2"}
        return lang

    monkeypatch.setattr(bsg, "render_document", render)
    output = tmp_path / "output"
    written = bsg.build(langs, output, scaffold=scaffold)
    assert {p.name for p in written} == {LANG_FILENAME[lang] for lang in langs}
    for lang, path in files.items():
        if scaffold and lang in langs:
            assert json.loads(path.read_text(encoding="utf-8"))[-1] == {"part_id": "p2"}
        else:
            assert path.read_bytes() == originals[lang]


@pytest.fixture
def ordering_supplier():
    return {
        "name": "Example shop",
        "url": "https://example.com/",
        "details": {
            "label": "Ordering details",
            "title": "Parts & quantities",
            "heading": "Get a quote",
            "instructions": "Enter the parts below.",
            "parts": [
                {"part_number": "PART-123", "qty": 2, "description": "Cut to length"}
            ],
        },
    }


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"label": None}, "label"),
        ({"title": []}, "title"),
        ({"heading": {"zh": "示例"}}, "heading.en"),
        ({"instructions": {"en": "Order", "zh": "https://[bad"}}, "instructions"),
        ({"parts": {}}, "parts"),
        ({"parts": [{}]}, "parts[0].part_number"),
        ({"parts": [{"part_number": "A", "qty": True}]}, "parts[0].qty"),
        ({"parts": [{"part_number": "A", "qty": 1}]}, "parts[0].description"),
        ({"steps": [None]}, "steps[0]"),
        ({"steps": [{"title": "A"}]}, "steps[0].text"),
        ({"steps": [{"title": "A", "text": "https://[bad"}]}, "steps[0].text"),
        (
            {"steps": [{"title": "A", "text": "B", "settings": [{"label": "C"}]}]},
            "steps[0].settings[0].value",
        ),
    ],
)
def test_ordering_errors_identify_nested_fields(ordering_supplier, changes, field):
    ordering_supplier["details"].update(changes)
    entries = [{"part_id": "p1", "suppliers": [ordering_supplier]}]
    with pytest.raises(BuildError) as error:
        sync_entries([bom_row("p1")], entries, source="global.json")
    assert f"global.json row 1 ('p1').suppliers[0].details.{field}:" in str(error.value)


@pytest.mark.parametrize("ditto", ["Ditto", ["Ditto"]])
def test_supplier_details_share_one_dialog_across_ditto_rows(ordering_supplier, ditto):
    rows = [bom_row(pid) for pid in ("p1", "p2")]
    entries: list[VendorEntry] = [
        {
            "part_id": "p1",
            "suppliers": [ordering_supplier],
        },
        {"part_id": "p2", "suppliers": ditto},
    ]
    document = bsg.render_document(rows, entries, "", "en")
    assert document.count('<dialog class="supplier-guide"') == 1
    assert document.count('data-guide="supplier-guide-0-0"') == 1
    assert 'id="supplier-guide-0-0"' in document
    assert 'aria-label="Parts &amp; quantities"' in document
    assert 'class="guide-close"' in document
    assert 'aria-label="Close"' in document
    assert 'aria-hidden="true">×</span>' in document
    assert '<td class="offer reportable" rowspan="2">' in document
    assert document.index("</table></div>") < document.index("<dialog")


def test_supplier_without_details_has_no_dialog_action():
    cell = bsg.render_supplier_cell({"name": "Example"}, "en", 1, "guide")
    assert "guide-open" not in cell
    assert (
        bsg.render_supplier_guides(
            [{"part_id": "p1", "suppliers": [{"name": "Example"}]}], "en"
        )
        == ""
    )


def test_supplier_steps_render_settings_without_a_parts_table():
    details: GuideDetails = {
        "title": "Order",
        "label": "Guide",
        "heading": "Order parts",
        "steps": [
            {
                "title": {"en": "Set <options>", "zh": "设置"},
                "text": "Click <strong>Batch Edit</strong>.",
                "settings": [{"label": "Material & color", "value": "PA12 <gray>"}],
            }
        ],
    }
    rendered = bsg.render_supplier_guide_body(details, "en")
    assert '<ol class="guide-steps">' in rendered
    assert "Set &lt;options&gt;" in rendered
    assert '<th scope="row">Material &amp; color</th>' in rendered
    assert "PA12 &lt;gray&gt;" in rendered
    assert "Click <strong>Batch Edit</strong>." in rendered
    assert "guide-parts" not in rendered
    assert "设置" in bsg.render_supplier_guide_body(details, "zh")


@pytest.mark.parametrize("guide_lang", ["en", "zh"])
@pytest.mark.parametrize("ditto", ["Ditto", ["Ditto", "Ditto"]])
@pytest.mark.parametrize(
    "change", ["remove_details", "remove_supplier", "replace_supplier"]
)
def test_rebuild_follows_supplier_changes(
    tmp_path, monkeypatch, ordering_supplier, guide_lang, ditto, change
):
    rows = [bom_row(pid) for pid in ("p1", "p2")]
    suppliers = [ordering_supplier, {"name": "Other shop"}]
    entries: list[VendorEntry] = [
        {
            "part_id": "p1",
            "suppliers": suppliers,
            "inquiry": "Quote the parts",
            "note": "Ask the shop: {inquiry}",
        },
        {"part_id": "p2", "suppliers": ditto, "inquiry": "Ditto", "note": "Ditto"},
    ]
    files = {lang: tmp_path / f"vendors.{lang}.json" for lang in ("en", "zh")}
    other_lang = "zh" if guide_lang == "en" else "en"
    files[guide_lang].write_text(json.dumps(entries), encoding="utf-8")
    files[other_lang].write_text(
        json.dumps([{"part_id": row["part_id"]} for row in rows]), encoding="utf-8"
    )
    monkeypatch.setattr(bsg, "VENDOR_FILES", files)
    monkeypatch.setattr(bsg, "load_purchasing_rows", lambda: rows)
    output = tmp_path / "output"
    bsg.build(["en", "zh"], output, scaffold=False)
    path = output / LANG_FILENAME[guide_lang]
    before = path.read_text(encoding="utf-8")
    other_before = (output / LANG_FILENAME[other_lang]).read_bytes()
    assert before.count('<dialog class="supplier-guide"') == 1
    assert 'data-q="PART-123"' in before
    assert b"<dialog" not in other_before

    if change == "remove_details":
        suppliers[0].pop("details")
    elif change == "remove_supplier":
        suppliers.pop(0)
    else:
        replacement = deepcopy(ordering_supplier)
        replacement["name"] = "Replacement shop"
        replacement["details"]["parts"][0]["part_number"] = "NEW-456"
        suppliers[0] = replacement
    files[guide_lang].write_text(json.dumps(entries), encoding="utf-8")
    bsg.build(["en", "zh"], output, scaffold=False)
    after = path.read_text(encoding="utf-8")

    assert "PART-123" not in after
    assert after.count("data-pid=") == 2
    assert 'data-q="Quote the parts"' in after
    assert "Other shop" in after
    assert (output / LANG_FILENAME[other_lang]).read_bytes() == other_before
    if change == "replace_supplier":
        assert "Example shop" not in after
        assert "Replacement shop" in after
        assert 'data-q="NEW-456"' in after
        assert after.count('<dialog class="supplier-guide"') == 1
        assert after.count('data-guide="supplier-guide-0-0"') == 1
        assert 'id="supplier-guide-0-0"' in after
    else:
        assert "<dialog" not in after
        assert "data-guide=" not in after


@pytest.mark.parametrize("lang", ["en", "zh"])
@pytest.mark.parametrize(
    "name_fields",
    [{}, {"name": None}, {"name": ""}, {"name": "—"}, {"name": {"en": "", "zh": ""}}],
    ids=["missing", "null", "blank", "dash", "localized-blank"],
)
def test_hidden_supplier_has_no_orphan_dialog(ordering_supplier, lang, name_fields):
    ordering_supplier.pop("name")
    ordering_supplier.update(name_fields)
    rows = [bom_row("p1")]
    entries: list[VendorEntry] = [{"part_id": "p1", "suppliers": [ordering_supplier]}]

    document = bsg.render_document(rows, entries, "", lang)

    assert "<dialog" not in document
    assert "data-guide=" not in document
    assert "PART-123" not in document


@pytest.mark.parametrize("ditto", ["Ditto", ["Ditto", "Ditto"]])
def test_supplier_guide_targets_follow_reordered_slots(ordering_supplier, ditto):
    rows = [bom_row(pid) for pid in ("p1", "p2", "p3")]
    suppliers = [ordering_supplier, {"name": "Other shop"}]
    entries: list[VendorEntry] = [
        {"part_id": "p1"},
        {"part_id": "p2", "suppliers": suppliers},
        {"part_id": "p3", "suppliers": ditto},
    ]
    for slot in (0, 1):
        document = bsg.render_document(rows, entries, "", "en")
        targets = re.findall(r'data-guide="([^"]+)"', document)
        dialogs = re.findall(r'<dialog class="supplier-guide" id="([^"]+)"', document)
        assert targets == dialogs == [f"supplier-guide-1-{slot}"]
        suppliers.reverse()


def test_supplier_guide_reuses_inquiry_copy_controls(ordering_supplier):
    rendered = bsg.render_supplier_guides(
        [{"part_id": "p1", "suppliers": [ordering_supplier]}], "en"
    )
    assert bsg._inquiry_button("PART-123", "en", label="Copy") in rendered
    assert "<h2" not in rendered


@pytest.mark.parametrize(
    ("lang", "part_heading", "qty_heading", "copy_label"),
    [("en", "Part / machining", "Qty", "Copy"), ("zh", "零件 / 加工", "数量", "复制")],
)
def test_supplier_guide_escapes_part_data_and_preserves_inline_instructions(
    lang, part_heading, qty_heading, copy_label
):
    details: GuideDetails = {
        "title": "Order",
        "label": "Guide",
        "heading": "Parts & quantities",
        "instructions": 'Open <a href="https://example.com/">Quote</a>.',
        "parts": [
            {
                "part_number": 'PART-<&"',
                "qty": 2,
                "description": "Length < 50 mm & black",
            }
        ],
    }

    rendered = bsg.render_supplier_guide_body(details, lang)

    assert "<h3>Parts &amp; quantities</h3>" in rendered
    assert '<p>Open <a href="https://example.com/">Quote</a>.</p>' in rendered
    assert "<code>PART-&lt;&amp;&quot;</code>" in rendered
    assert 'data-q="PART-&lt;&amp;&quot;"' in rendered
    assert f'aria-label="{copy_label}: PART-&lt;&amp;&quot;"' in rendered
    assert "Length &lt; 50 mm &amp; black" in rendered
    assert '<span class="guide-qty">2</span>' in rendered
    assert f'<th scope="col">{part_heading}</th>' in rendered
    assert f'<th scope="col">{qty_heading}</th>' in rendered
