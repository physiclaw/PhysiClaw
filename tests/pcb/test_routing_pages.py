"""Standalone routing pages share board references and use regional catalogs."""

from xml.etree import ElementTree as ET

from pcb.tools import board_explorer


def test_routing_pages(tmp_path, monkeypatch, pcb_board):
    (tmp_path / "assembly").mkdir()
    (tmp_path / "assembly/purchase.csv").write_text(
        "MPN,LCSC,Quantity,Designators,Package,Process,Component,Specification\n"
        'B4B-XH-A-BK(LF)(SN),C566013,2,"J4,J5","Plugin,P=2.5mm",Wave,JST XH pin header,4 pins\n',
        encoding="utf-8",
    )
    art = ET.fromstring(
        '<svg viewBox="0 0 70 50"><a class="part-hit" id="J4" aria-label="J4, JST XH pin header"/>'
        '<a class="part-hit" id="TP1" aria-label="TP1, Test point"/></svg>'
    )
    monkeypatch.setattr(board_explorer, "schematic_html", lambda *_: "")
    monkeypatch.setattr(board_explorer, "routing_art", lambda *_: art)
    board_explorer.write_board_pages(tmp_path, pcb_board, None, None, set())

    en = (tmp_path / "pcb-routing.en.html").read_text(encoding="utf-8")
    zh = (tmp_path / "pcb-routing.zh.html").read_text(encoding="utf-8")
    for page in (en, zh):
        assert '<main class="pcb-routing">' in page
        assert 'id="bom-J4" href="#J4"' in page
        assert 'id="bom-TP1"' not in page
        assert 'id="bom-J5" href="#J5"' in page
        assert "B4B-XH-A-BK(LF)(SN)" in page
    assert '<html lang="en">' in en
    assert "J4, JST XH pin header" in en
    assert "Through-hole, P=2.5mm · Wave" in en
    assert 'href="https://jlcpcb.com/partdetail/C566013"' in en
    assert '<html lang="zh-CN">' in zh
    assert "物料清单" in zh
    assert "J4，JST XH 针座" in zh
    assert "TP1，测试点" in zh
    assert "4 针" in zh
    assert "插件, P=2.5mm · 波峰焊" in zh
    assert 'href="https://www.jlc-smt.com/lcsc/detail/C566013.html"' in zh
    assert "jlcpcb.com" not in zh
