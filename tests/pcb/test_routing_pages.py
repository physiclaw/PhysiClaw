"""Standalone schematic and routing pages share controls and board references."""

import re
from xml.etree import ElementTree as ET

import pytest

from pcb import build
from pcb.tools import board_explorer, routing_zh
from pcb.tools.board_data import read_catalog


@pytest.mark.parametrize("board", build.BOARDS)
def test_chinese_component_names_cover_catalog(board):
    catalog = read_catalog(build.ROOT / board / "jlc-parts.csv")
    for code, row in catalog.items():
        name = routing_zh.component(row["Component"], row["MPN"])
        assert re.search(r"[\u4e00-\u9fff]", name), (code, name)


def test_bom_order():
    order = ["U1", "U2,U12", "U10", "Q1", "J4", "L1", "D6", "SW1", "F1"]
    order += ["Y1", "R1", "C1"]
    order += ["BT2", "BT10"]  # Unlisted prefixes follow all ranked types.
    rows = [{"Designators": ref} for ref in reversed(order)]
    rows.sort(key=board_explorer.bom_sort_key)
    assert [row["Designators"] for row in rows] == order


@pytest.mark.parametrize("name", build.BOARDS)
def test_routing_pages(tmp_path, monkeypatch, load_board, name):
    pcb_board = load_board(name)
    (tmp_path / "assembly").mkdir()
    (tmp_path / "assembly/purchase.csv").write_text(
        "MPN,LCSC,Quantity,Designators,Package,Process,Component,Specification\n"
        'B4B-XH-A-BK(LF)(SN),C566013,2,"J4,J5","Plugin,P=2.5mm",Wave,JST XH pin header,4 pins\n'
        "FRM121WFR100TM,C7467250,1,R32,1206,SMT,Resistor,0.100 Ω\n",
        encoding="utf-8",
    )
    art = ET.fromstring(
        '<svg viewBox="0 0 70 50"><a class="part-hit" id="J4" aria-label="J4, JST XH pin header"/>'
        '<text class="board-name">X motor</text>'
        '<a class="part-hit" id="R32" aria-label="R32, Resistor"/>'
        '<a class="part-hit" id="TP1" aria-label="TP1, Test point"/></svg>'
    )
    monkeypatch.setattr(board_explorer, "schematic_html", lambda *_: "")
    monkeypatch.setattr(board_explorer, "routing_art", lambda *_: art)
    board_explorer.write_board_pages(
        tmp_path, pcb_board, tmp_path / "schematic", tmp_path / "board", set()
    )

    en = (tmp_path / "pcb-routing.en.html").read_text(encoding="utf-8")
    zh = (tmp_path / "pcb-routing.zh.html").read_text(encoding="utf-8")
    schematic = (tmp_path / "schematic.html").read_text(encoding="utf-8")
    shared = (board_explorer.UI / "fullscreen.js").read_text(encoding="utf-8")
    routing = board_explorer.routing_script(pcb_board)
    sheets = (board_explorer.UI / "schematic.js").read_text(encoding="utf-8")
    for page, viewer in ((schematic, sheets), (en, routing), (zh, routing)):
        assert page.count(f"<script>{shared}\n{viewer}</script>") == 1

    for page in (en, zh):
        assert '<main class="pcb-routing">' in page
        figure = page.split('<figure class="routing-figure"', 1)[1].split(
            "</figure>", 1
        )[0]
        assert figure.count("<button ") == 1
        assert 'class="fullscreen-toggle"' in figure
        assert re.search(r'</figcaption>\s*<div class="drawing-frame"', figure)
        assert ">X motor</text>" in page
        assert 'id="bom-J4" href="#J4"' in page
        assert 'id="bom-TP1"' not in page
        assert 'id="bom-J5" href="#J5"' in page
        assert "B4B-XH-A-BK(LF)(SN)" in page
    assert '<html lang="en">' in en
    assert "J4, JST XH pin header" in en
    assert "R32, Resistor" in en
    assert "Through-hole, P=2.5mm · Wave" in en
    assert 'href="https://jlcpcb.com/partdetail/C566013"' in en
    assert '<html lang="zh-CN">' in zh
    assert "物料清单" in zh
    assert "J4，JST XH 针座" in zh
    assert '<strong id="board-view">顶层俯视图</strong>' in zh
    assert "R32，电流采样电阻" in zh
    assert 'class="component">电流采样电阻<' in zh
    assert "TP1，测试点" in zh
    assert "4 针" in zh
    assert "插件, P=2.5mm · 波峰焊" in zh
    assert 'href="https://www.jlc-smt.com/lcsc/detail/C566013.html"' in zh
    assert "jlcpcb.com" not in zh


def test_schematic_sheet_controls_and_links(tmp_path):
    schematic = tmp_path / "board.kicad_sch"
    schematic.write_text(
        '(kicad_sch (sheet (at 10 20) (size 30 40) (instances (project "board" '
        '(path "/" (page "2"))))))',
        encoding="utf-8",
    )
    for page, name in [(2, "Power &amp; controls"), (1, "")]:
        (tmp_path / f"{page}.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg">'
            f"<text>Id: {page}/2</text><text>Sheet: /{name}</text>"
            "<g><text>J4</text></g></svg>",
            encoding="utf-8",
        )

    html = board_explorer.schematic_html(schematic, tmp_path, {"J4": "Header"})
    assert html.count('tabindex="-1"') == 2
    assert html.count('class="open-sheet" hidden') == 2
    assert (
        'title="Full screen" aria-label="Full screen: System overview"></button>'
        in html
    )
    assert ">Full screen</button>" not in html
    assert html.count('aria-label="Exit full screen"') == 1
    assert "<header>" not in html
    assert html.index("System overview") < html.index("Power &amp; controls")
    assert 'href="#sheet-2"' in html
    assert 'href="pcb-routing.en.html#J4"' in html
