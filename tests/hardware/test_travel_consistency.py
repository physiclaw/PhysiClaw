"""Validate fixed travel and its downstream documents and CAD geometry."""

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

from hardware.documents.drawing.extrusion_parts import PROFILES, cut_list
from hardware.documents.sourcing import VENDOR_FILES, load_sourcing_data
from hardware.documents.sourcing.loader import index_vendor_entries
from hardware.parts.standard.mgn9h_spec import rail_hole_count, rail_hole_xs
from hardware.scheme import REPO_ROOT, SVG_DIR


@pytest.mark.parametrize(
    ("length", "centers"),
    [(10, [0]), (20, [0]), (39.9, [0]), (40, [-10, 10]), (60, [-20, 0, 20])],
)
def test_rail_fastener_count_and_positions_at_pitch_boundaries(length, centers):
    assert rail_hole_count(length) == len(centers)
    assert rail_hole_xs(length) == centers


def _probe() -> None:
    import html
    import re
    from html.parser import HTMLParser
    from xml.etree import ElementTree as ET

    root = REPO_ROOT
    assert root != Path(__file__).resolve().parents[2], (
        "probe requires an isolated copy"
    )
    from hardware import check
    from hardware.assembly import travel_ranges as t
    from hardware.documents.bom.loader import load_purchasing_rows
    from hardware.documents.common import loc
    from hardware.documents.dimensions import resolve_dimensions
    from hardware.documents.drawing import extrusion as drawing
    from hardware.documents.manual import build as manual
    from hardware.documents.manual.assets import ExternalAssets
    from hardware.documents.manual.pages import load_pages
    from hardware.documents.manual.paginate import (
        assign_page_numbers,
        paginate_bom_pages,
    )
    from hardware.documents.sourcing import build as sourcing

    rows = load_purchasing_rows()
    from hardware.scheme import OUTPUT_DIR

    assert (t.X_TRAVEL, t.Y_TRAVEL) == (110, 200)
    assert SVG_DIR == OUTPUT_DIR / "svg"
    by_id = {row["part_id"]: row for row in rows}
    cuts = cut_list(rows)
    lengths = {
        "ext-2040-y": t.Y_EXTRUSION_LENGTH,
        "ext-2040-x": t.X_EXTRUSION_LENGTH,
        "ext-1020-x-beam": t.X_BEAM_LENGTH,
        "ext-1020-phone-support": t.PHONE_BED_BEAM_LENGTH,
        "rail-y": t.Y_RAIL_LENGTH,
        "rail-x": t.X_RAIL_LENGTH,
    }
    for part_id, length in lengths.items():
        for lang in ("en", "zh"):
            spec = by_id[part_id]["spec"]
            assert isinstance(spec, Mapping)
            localized = spec[lang]
            assert localized is not None
            assert f"{length:g} mm" in localized, (part_id, lang)
    assert check.check_extrusions(rows) == []
    assert check.check_sourcing(rows) == []

    pages = load_pages()
    by_page = {page["page"]: page for page in pages}
    assert next(page for page in pages if page["type"] == "bom")["rows"] == rows
    for page_id, index, part_id in (
        ("frame_10", 0, "ext-2040-y"),
        ("frame_10", 1, "ext-2040-x"),
        ("linear_30", 0, "ext-1020-x-beam"),
        ("phone_10", 0, "ext-1020-phone-support"),
        ("linear_10", 0, "rail-y"),
        ("linear_32", 0, "rail-x"),
    ):
        row = by_page[page_id]["bom"]["rows"][index]
        for lang in ("en", "zh"):
            assert f"{lengths[part_id]:g} mm" in loc(row["spec"], lang), (page_id, lang)
        assert row["qty"] == by_id[part_id]["qty"]
    paginate_bom_pages(pages)
    assign_page_numbers(pages)
    output = root / "artifacts"
    output.mkdir(exist_ok=True)

    class InquiryButtons(HTMLParser):
        def __init__(self, markup):
            super().__init__()
            self.messages = []
            self.feed(markup)

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "button" and "data-q" in attrs:
                self.messages.append(attrs["data-q"])

    for lang in ("en", "zh"):
        # Exercise the real text renderers. CAD-backed figures are checked through
        # STEP builds below; no placeholder figure files are emitted.
        manual_html = manual.render_document(
            pages, "", manual.Ctx(lang, ExternalAssets())
        )
        vendor_file = VENDOR_FILES[lang]
        authored = list(
            index_vendor_entries(
                load_sourcing_data(vendor_file), source=str(vendor_file)
            ).values()
        )
        vendor_bytes = vendor_file.read_bytes()
        entries = resolve_dimensions(authored, source=str(vendor_file))
        sourcing_html = sourcing.render_document(rows, authored, "", lang)
        drawing_html = drawing.render_document(cuts, lang)
        for name, document in (
            ("manual", manual_html),
            ("sourcing", sourcing_html),
            ("drawing", drawing_html),
        ):
            assert not re.search(r"\{[A-Z][A-Z0-9_]*\}", document), name
            (output / f"{name}-{lang}.html").write_text(document, encoding="utf-8")
        for length in lengths.values():
            assert f"{length:g}" in manual_html
            assert f"{length:g}" in sourcing_html
        for cut in cuts:
            assert f">{cut.spec.length:g} mm<" in drawing_html
            assert f">{cut.spec.length:g}<" in drawing_html
        # Measure the actual SVG faces at their declared scales, then compare
        # with the lengths checked in STEP below. Coordinates round to 0.001 mm
        # on paper, so allow only that rounding amplified by the view scale.
        match = re.search(r"<svg\b.*?</svg>", drawing_html, re.S)
        assert match is not None
        sheet = ET.fromstring(match[0])
        faces = [
            node
            for node in sheet.iter("{http://www.w3.org/2000/svg}rect")
            if float(node.get("x", "-1")) == drawing.MARGIN + 66
        ]
        scales = [
            int(match[1])
            for node in sheet.iter("{http://www.w3.org/2000/svg}text")
            if (match := re.search(r" · 1:(\d+)$", node.text or ""))
            and int(match[1]) > 1
        ]
        assert len(faces) == len(scales) == len(cuts)
        for face, scale, cut in zip(faces, scales, cuts, strict=True):
            tolerance = 0.0005 * scale + 1e-6
            assert (
                abs(float(face.attrib["width"]) * scale - lengths[cut.spec.part_id])
                <= tolerance
            )
            assert (
                abs(
                    float(face.attrib["height"]) * scale
                    - PROFILES[cut.spec.profile].size[0]
                )
                <= tolerance
            )
        inquiries = "\n".join(loc(entry.get("inquiry", ""), lang) for entry in entries)
        for length in lengths.values():
            assert f"{length:g} mm" in inquiries
        copied_messages = InquiryButtons(sourcing_html).messages
        for entry in entries:
            if entry.get("inquiry") not in (None, "Ditto"):
                assert isinstance(entry, dict)
                assert entry["inquiry"] in copied_messages
        for entry in entries:
            suppliers = entry.get("suppliers", [])
            if not isinstance(suppliers, list):
                continue
            for supplier in suppliers:
                if supplier is None or supplier == "Ditto":
                    continue
                for part in supplier.get("details", {}).get("parts", []):
                    assert part["part_number"] in html.unescape(sourcing_html)
        assert vendor_file.read_bytes() == vendor_bytes

    # Measure exported and re-imported STEP geometry, not just Python constants.
    from build123d import export_step, import_step

    from hardware.assembly.bom import collect
    from hardware.assembly.procedures import frame_10_extrusion_tnut as frame
    from hardware.assembly.procedures import phone_10_extrusion as phone
    from hardware.assembly.procedures.linear_10_y import LI10Y
    from hardware.assembly.procedures.linear_32_x import LI32X
    from hardware.parts.standard.extrusion import Extrusion1020, Extrusion2040

    assert (frame.LONG_LENGTH, frame.SHORT_LENGTH) == (
        t.Y_EXTRUSION_LENGTH,
        t.X_EXTRUSION_LENGTH,
    )
    assert phone.BEAM_LENGTH == t.PHONE_BED_BEAM_LENGTH

    def assert_step_length(shape, path, axis, expected):
        assert export_step(shape, str(path))
        restored = import_step(str(path))
        assert restored.is_valid
        assert abs(getattr(restored.bounding_box().size, axis) - expected) < 1e-5

    for cut in cuts:
        part_type = Extrusion2040 if cut.spec.profile == "2040" else Extrusion1020
        shape = part_type(length=cut.spec.length).build()
        path = output / f"{cut.spec.part_id}.step"
        assert_step_length(shape, path, "Z", cut.spec.length)

    fasteners = {}
    for cls, axis, page_id, copies in (
        (LI10Y, "y", "linear_10", 2),
        (LI32X, "x", "linear_32", 1),
    ):
        assembly = cls(exploded=False)
        parts = collect(assembly)
        screws = next(
            part.qty for part in parts if part.key == ("Screw", "BHCS", "M3", 8)
        )
        nuts = next(part.qty for part in parts if part.key == ("TNut", "hammer", "M3"))
        assert screws == nuts
        fasteners[axis] = copies * screws
        rail_rows = by_page[page_id]["bom"]["rows"]
        assert [int(row["qty"]) for row in rail_rows[1:]] == [copies * screws] * 2
        path = output / f"rail-{axis}.step"
        assert_step_length(assembly.build(), path, "X", lengths[f"rail-{axis}"])
    assert int(by_id["bhcs-m3x8"]["qty"]) == sum(fasteners.values()) + 8
    assert int(by_id["tnut-dropin-m3"]["qty"]) == sum(fasteners.values()) + 4
    assert not any(
        name == "src" or name.startswith("physiclaw") for name in sys.modules
    )


def test_travel_keeps_documents_and_step_consistent(source_tree):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(source_tree)
    env["PHYSICLAW_HW_OUTPUT"] = str(source_tree / "artifacts")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        cwd=source_tree,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _probe()
