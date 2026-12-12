"""Tests for hardware/documents/manual/build.py — the pure document helpers."""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from inspect import unwrap
from pathlib import Path
from unittest.mock import Mock

import pytest

from hardware import buildlog
from hardware.documents import BuildError
from hardware.documents.manual import assets as manual_assets
from hardware.documents.manual import build as build_manual
from hardware.documents.manual import pages as manual_pages
from hardware.documents.manual.assets import ExternalAssets, InlineAssets
from hardware.documents.manual.types import Page
from tests.symlink_helpers import symlink_to


@pytest.mark.parametrize("browser", ["chrome", "edge"])
def test_pdf_request_requires_browser_before_removing_existing_manual(
    tmp_path, monkeypatch, browser
):
    path = tmp_path / "previous.pdf"
    path.write_bytes(b"previous")
    monkeypatch.setattr(build_manual, "find_browser", lambda selected: None)
    with pytest.raises(BuildError, match=f"browser '{browser}' was not found"):
        build_manual.build(["en"], tmp_path, inline=False, pdf=True, browser=browser)
    assert path.read_bytes() == b"previous"


@pytest.fixture
def empty_manual(monkeypatch):
    monkeypatch.setattr(build_manual, "prepare_figures", lambda: None)
    monkeypatch.setattr(build_manual, "load_pages", list)


@pytest.mark.parametrize("browser", ["chrome", "edge"])
def test_pdf_uses_selected_browser(tmp_path, monkeypatch, empty_manual, browser):
    executable = str(tmp_path / f"{browser}.exe")
    finder = Mock(return_value=executable)
    renderer = Mock(return_value=True)
    monkeypatch.setattr(build_manual, "find_browser", finder)
    monkeypatch.setattr(build_manual, "render_pdf", renderer)

    # A one-shot language iterator must still produce both PDFs.
    paths = build_manual.build(
        iter(["en", "zh"]), tmp_path, inline=False, pdf=True, browser=browser
    )

    finder.assert_called_once_with(browser)
    assert renderer.call_count == 2
    assert [p.suffix for p in paths] == [".html", ".html", ".pdf", ".pdf"]
    assert [call.args[0] for call in renderer.call_args_list] == [
        path.read_text(encoding="utf-8") for path in paths[:2]
    ]
    assert all(call.args[2] == executable for call in renderer.call_args_list)


def test_manual_covers_share_one_version_per_build(tmp_path, mocker):
    cover = next(page for page in manual_pages.load_pages() if page["type"] == "cover")
    mocker.patch.object(build_manual, "load_pages", return_value=[cover])
    mocker.patch.object(build_manual, "prepare_figures")
    mocker.patch.object(ExternalAssets, "emit")
    dates = ["2026-10-15", "2026-10-16"]
    mocker.patch.object(build_manual, "manual_version", side_effect=dates)

    for date in dates:
        paths = build_manual.build(["en", "zh"], tmp_path, inline=False)
        for path in paths:
            assert f"VERSION {date}" in path.read_text(encoding="utf-8")


def test_html_only_does_not_require_selected_browser(
    tmp_path, monkeypatch, empty_manual
):
    finder = Mock(side_effect=AssertionError("HTML builds must not look for browsers"))
    monkeypatch.setattr(build_manual, "find_browser", finder)

    paths = build_manual.build(["en"], tmp_path, inline=False, browser="edge")

    assert paths == [tmp_path / "physiclaw_manual.html"]
    assert paths[0].exists()
    finder.assert_not_called()


def test_linked_manual_directory_cannot_redirect_cleanup(tmp_path, empty_manual):
    original = tmp_path / "original"
    original.mkdir()
    saved = original / "archive.pdf"
    saved.write_bytes(b"keep")
    output = tmp_path / "manual"
    symlink_to(output, original, target_is_directory=True)

    with pytest.raises(OSError, match="linked output directory"):
        build_manual.build(["en"], output, inline=True)

    assert list(original.iterdir()) == [saved]
    assert saved.read_bytes() == b"keep"


@pytest.mark.parametrize("inline", [False, True])
def test_linked_assets_cannot_redirect_cleanup_or_install(
    tmp_path, empty_manual, inline
):
    out = tmp_path / "manual"
    out.mkdir()
    previous = out / "physiclaw_manual.html"
    previous.write_bytes(b"old HTML")
    outside = tmp_path / "outside"
    outside.mkdir()
    original = outside / "part.svg"
    original.write_bytes(b"unrelated SVG")
    symlink_to(out / "assets", outside, target_is_directory=True)

    with pytest.raises(BuildError, match="linked assets directory"):
        build_manual.build(["en"], out, inline=inline)

    assert previous.read_bytes() == b"old HTML"
    assert list(outside.iterdir()) == [original]
    assert original.read_bytes() == b"unrelated SVG"


def test_unexpected_directory_is_detected_before_previous_manual_is_removed(
    tmp_path, empty_manual
):
    previous = tmp_path / "physiclaw_manual.html"
    previous.write_bytes(b"old HTML")
    (tmp_path / "archive.pdf").mkdir()
    with pytest.raises(BuildError, match="archive.pdf"):
        build_manual.build(["en"], tmp_path, inline=False)
    assert previous.read_bytes() == b"old HTML"
    assert (tmp_path / "archive.pdf").is_dir()


@pytest.fixture
def previous_manual(tmp_path: Path) -> Path:
    out = tmp_path / "manual"
    (out / "assets").mkdir(parents=True)
    (out / "physiclaw_manual.html").write_bytes(b"old HTML")
    (out / "physiclaw_manual.pdf").write_bytes(b"old PDF")
    (out / "assets/part.svg").write_bytes(b"old SVG")
    return out


def _manual_contents(out: Path) -> dict[str, bytes]:
    return {
        path.relative_to(out).as_posix(): path.read_bytes()
        for path in out.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("failure", ["missing-figure", "failed-print"])
def test_render_failure_keeps_the_previous_manual(
    tmp_path, monkeypatch, previous_manual, failure
):
    previous = _manual_contents(previous_manual)
    monkeypatch.setattr(manual_assets, "SVG_DIR", tmp_path / "svg")
    monkeypatch.setattr(build_manual, "find_browser", lambda _: "chrome")
    monkeypatch.setattr(build_manual, "render_pdf", lambda *args: False)
    figures = [{"src": "missing.svg"}] if failure == "missing-figure" else []
    monkeypatch.setattr(
        build_manual,
        "load_pages",
        lambda: [{"type": "solo", "page": "part", "figures": figures}],
    )

    with pytest.raises(BuildError, match="missing.svg|PDF render failed"):
        build_manual.build(["en"], previous_manual, inline=False, pdf=True)
    assert _manual_contents(previous_manual) == previous


@pytest.mark.parametrize(
    "arguments,browser", [([], "chrome"), (["--browser", "edge"], "edge")]
)
def test_cli_browser_default_and_override(tmp_path, monkeypatch, arguments, browser):
    builder = Mock(return_value=[])
    monkeypatch.setattr(build_manual, "build", builder)
    monkeypatch.setattr(buildlog, "command", lambda *a, **kw: nullcontext(Mock()))
    monkeypatch.setattr(
        sys, "argv", ["manual", "--pdf", "--out", str(tmp_path), *arguments]
    )

    unwrap(build_manual.main)()

    builder.assert_called_once_with(
        ["en", "zh"], tmp_path.resolve(), inline=False, pdf=True, browser=browser
    )


def test_figure_alt_prefers_a_pinned_alt():
    assert build_manual.figure_alt({"src": "x.svg", "alt": "the frame"}) == "the frame"


def test_figure_escapes_quotes_in_alt_text():
    figure = build_manual.render_figure(
        {"src": "part.svg", "alt": 'A 1/4" nut & bolt'},
        build_manual.Ctx("en", ExternalAssets()),
    )
    assert 'alt="A 1/4&quot; nut &amp; bolt"' in figure


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        (
            "frame_10_extrusion_tnut_exploded_cam0_annotated_nut_insertion.svg",
            "frame_10_extrusion_tnut exploded",
        ),
        ("belt_20_clamp_assembled_cam1.svg", "belt_20_clamp assembled"),
    ],
    ids=["named-annotation", "raw-view"],
)
def test_figure_alt_derives_readable_text_from_the_src(src, expected):
    assert build_manual.figure_alt({"src": src}) == expected


# ── cover helpers ─────────────────────────────────────────────────────────────


def test_cover_title_reads_the_cover_pages_localized_title():
    pages: list[Page] = [
        {
            "type": "cover",
            "page": "cover",
            "title": {"en": "Assembly Manual", "zh": "装配手册"},
        }
    ]

    title = build_manual.cover_title(pages, build_manual.Ctx("zh", InlineAssets()))

    assert title == "装配手册"


def test_cover_title_without_a_cover_falls_back_to_the_default():
    title = build_manual.cover_title([], build_manual.Ctx("en", InlineAssets()))

    assert title == "PhysiClaw Assembly Manual"


@pytest.mark.parametrize("pdf", [False, True])
def test_build_rejects_missing_units_before_touching_outputs(
    tmp_path, monkeypatch, previous_manual, pdf
):
    pages = [
        {
            "type": "solo",
            "page": "wire_splice",
            "figures": [],
            "notes": [
                {
                    "h3": {"en": "Connect the wires", "zh": "连接"},
                    "body": {"en": "Connect each joint.", "zh": "连接各接头。"},
                    "classes": "note overlay sm",
                    "style": "left:16mm; top:140; width:70;",
                }
            ],
        }
    ]
    content = tmp_path / "content"
    content.mkdir()
    (content / "10_wiring.json").write_text(json.dumps(pages), encoding="utf-8")
    monkeypatch.setattr(manual_pages, "CONTENT_DIR", content)
    monkeypatch.setattr(build_manual, "find_browser", lambda _: "chrome")
    prepare = Mock()
    renderer = Mock()
    monkeypatch.setattr(build_manual, "prepare_figures", prepare)
    monkeypatch.setattr(build_manual, "render_pdf", renderer)
    previous = _manual_contents(previous_manual)
    with pytest.raises(BuildError) as error:
        build_manual.build(["en", "zh"], previous_manual, inline=False, pdf=pdf)

    message = str(error.value)
    assert message.count("10_wiring.json: page 'wire_splice'.notes[0].style") == 2
    assert "'top:140'" in message
    assert "'width:70'" in message
    assert "Add a unit such as mm or px" in message
    assert _manual_contents(previous_manual) == previous
    prepare.assert_not_called()
    renderer.assert_not_called()
