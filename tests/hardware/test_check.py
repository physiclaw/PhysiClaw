"""Tests for hardware/check.py — the static cross-artifact consistency gate.

Each test builds (or mutates) a minimal fake world — procedures, annotations,
manual content, sourcing data — and asserts which finding the gate reports.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from hardware import check, scheme
from hardware.assembly.annotation.specs import Figure
from hardware.documents import BuildError, common
from hardware.documents.bom import loader as bom
from hardware.documents.drawing.extrusion import SPECS

# One BOM row per extrusion the model cuts, stating its length in both
# languages, so the world's BOM satisfies the extrusion gate too.
EXTRUSION_ROWS = [
    {
        "part_id": cut.part_id,
        "spec": {"en": f"Length {cut.length:g} mm", "zh": f"长度 {cut.length:g} mm"},
        "qty": "2",
    }
    for cut in SPECS
]
EXTRUSION_IDS = [row["part_id"] for row in EXTRUSION_ROWS]

BASE_PROCEDURE = textwrap.dedent(
    """
    from hardware.assembly.base import ASSEMBLED_CAM0, BaseAssembly, EXPLODED_CAM0

    class FR10Base(BaseAssembly):
        views = [EXPLODED_CAM0, ASSEMBLED_CAM0]
    """
)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A consistent fake world: one procedure with an annotated figure, manual content
    referencing its raw render, its annotated figure, and a hand figure, and a
    BOM/sourcing pair that joins cleanly."""
    procedures = tmp_path / "procedures"
    figure = Figure(view="frame_10_base_exploded_cam0", name="screws")
    figures = {figure.filename: figure}
    documents = tmp_path / "documents"
    manual = documents / "manual"
    vendors = documents / "sourcing" / "vendors"
    bom_dir = documents / "bom"
    content = manual / "content"
    for d in (procedures, content, vendors, bom_dir):
        d.mkdir(parents=True)
    monkeypatch.setattr(scheme, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(check, "PROCEDURES_DIR", procedures)
    monkeypatch.setattr(check, "FIGURES", figures)
    monkeypatch.setattr(check, "CONTENT_DIR", content)
    monkeypatch.setattr(bom, "BOM_FILE", bom_dir / "bom.json")
    monkeypatch.setattr(
        check,
        "VENDOR_FILES",
        {
            "zh": vendors / "cn.json",
            "en": vendors / "global.json",
        },
    )
    monkeypatch.setattr(check, "HAND_FIGURES", {"wire_splice.svg": "<svg/>"})

    (procedures / "frame_10_base.py").write_text(BASE_PROCEDURE, encoding="utf-8")
    (content / "01_frame.json").write_text(
        json.dumps(
            [
                {
                    "type": "solo",
                    "page": "frame",
                    "figures": [
                        {"src": "frame_10_base_assembled_cam0.svg"},
                        {"src": figure.filename},
                        {"src": "wire_splice.svg"},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    write_bom(content, vendors, [{"part_id": "p1"}, {"part_id": "p2"}])
    return SimpleNamespace(
        procedures=procedures,
        figures=figures,
        vendors=vendors,
        content=content,
        bom=bom_dir / "bom.json",
    )


def write_bom(
    content, vendors, rows: Sequence[object], extrusions=EXTRUSION_ROWS
) -> None:
    """A BOM page of ``rows`` plus the extrusion rows (the real ones unless
    a test hands in altered ones), and a vendor file that joins to every one
    of them."""
    defaults = {
        "cls": {"en": "Hardware"},
        "component": {"en": "Part"},
        "spec": "",
        "qty": "1",
        "desc": "",
    }
    rows = [
        defaults | row if isinstance(row, dict) else row for row in [*rows, *extrusions]
    ]
    (content / "11_bom.json").write_text(
        json.dumps([{"type": "bom", "page": "bom", "rows_source": "bom"}]),
        encoding="utf-8",
    )
    (content.parent.parent / "bom" / "bom.json").write_text(
        json.dumps(rows), encoding="utf-8"
    )
    for filename in ("cn.json", "global.json"):
        (vendors / filename).write_text(
            json.dumps(
                [
                    {"part_id": r["part_id"]}
                    for r in rows
                    if isinstance(r, dict) and "part_id" in r
                ]
            ),
            encoding="utf-8",
        )


def run_check() -> list[str]:
    proc_findings, views_by_stem = check.check_procedures()
    annotation_findings, generated_figures = check.check_annotations(views_by_stem)
    content_findings, pages_by_file = check.load_content()
    bom_findings, rows = check.load_purchasing_bom()
    return (
        proc_findings
        + annotation_findings
        + content_findings
        + bom_findings
        + check.check_manual(views_by_stem, generated_figures, pages_by_file)
        + check.check_sourcing(rows)
        + check.check_extrusions(rows)
    )


def assert_finding(fragment: str):
    findings = run_check()

    assert any(fragment in f for f in findings), findings


# ── clean world ───────────────────────────────────────────────────────────────


def test_consistent_world_reports_no_findings(world):
    assert run_check() == []


def test_main_on_consistent_world_returns_zero(world, capsys):
    assert (check.main([]), "SUCCESS" in capsys.readouterr().out) == (0, True)


def test_main_with_findings_returns_one(world, capsys):
    (world.procedures / "badname.py").write_text("", encoding="utf-8")

    assert (check.main([]), "1 consistency findings" in capsys.readouterr().out) == (
        1,
        True,
    )


# ── procedures ────────────────────────────────────────────────────────────────


def test_misnamed_procedure_file_is_flagged(world):
    (world.procedures / "frame_clamp.py").write_text("", encoding="utf-8")

    assert_finding("frame_clamp.py doesn't match")


def test_unknown_family_is_flagged(world):
    (world.procedures / "zzz_10_x.py").write_text("", encoding="utf-8")

    assert_finding("zzz_10_x.py doesn't match")


def test_underscore_prefixed_file_is_exempt(world):
    (world.procedures / "_helpers.py").write_text("nonsense =", encoding="utf-8")

    assert run_check() == []


def test_procedure_with_two_assembly_classes_is_flagged(world):
    (world.procedures / "frame_20_twin.py").write_text(
        "class A(BaseAssembly):\n    views = []\n"
        "class B(BaseAssembly):\n    views = []\n",
        encoding="utf-8",
    )

    assert_finding("frame_20_twin.py defines 2 assembly classes")


def test_procedure_with_no_assembly_class_is_flagged(world):
    (world.procedures / "frame_20_none.py").write_text(
        "class A:\n    pass\n", encoding="utf-8"
    )

    assert_finding("frame_20_none.py defines 0 assembly classes")


def test_procedure_syntax_error_does_not_hide_other_findings(world):
    (world.procedures / "frame_20_broken.py").write_text("class =", encoding="utf-8")
    (world.procedures / "frame_30_empty.py").write_text("", encoding="utf-8")
    findings = run_check()
    assert any("frame_20_broken.py" in f and "syntax" in f for f in findings)
    assert any("frame_30_empty.py defines 0 assembly classes" in f for f in findings)


def test_duplicate_view_tags_are_flagged(world):
    (world.procedures / "frame_20_dup.py").write_text(
        "class A(BaseAssembly):\n    views = [EXPLODED_CAM0, EXPLODED_CAM0]\n",
        encoding="utf-8",
    )

    assert_finding("frame_20_dup.py A: duplicate view tags")


def test_unknown_view_tag_is_flagged(world):
    (world.procedures / "frame_20_bad.py").write_text(
        'class A(BaseAssembly):\n    views = [("weird", 0)]\n', encoding="utf-8"
    )

    assert_finding("unknown view tag ('weird', 0)")


def test_camera_beyond_the_named_shortcuts_uses_a_literal_view_tag(world):
    path = world.procedures / "frame_20_extra.py"
    path.write_text(
        "from hardware.assembly.base import ASSEMBLED_CAM2, BaseAssembly\n"
        "class A(BaseAssembly):\n    views = [ASSEMBLED_CAM2]\n",
        encoding="utf-8",
    )
    assert_finding("unknown view name ASSEMBLED_CAM2")
    path.write_text(
        'class A(BaseAssembly):\n    views = [("assembled", 2)]\n', encoding="utf-8"
    )
    findings, views = check.check_procedures()
    assert findings == []
    assert views[path.stem] == {("assembled", 2)}


@pytest.mark.parametrize("index", [-1, True, 0.0, []])
def test_invalid_camera_index_is_reported_as_a_finding(world, index):
    (world.procedures / "frame_20_bad.py").write_text(
        f'class A(BaseAssembly):\n    views = [("assembled", {index!r})]\n',
        encoding="utf-8",
    )
    assert_finding(f"unknown view tag ('assembled', {index!r})")


def test_computed_views_expression_is_flagged(world):
    (world.procedures / "frame_20_dyn.py").write_text(
        "class A(BaseAssembly):\n    views = make_views()\n", encoding="utf-8"
    )

    assert_finding("views is not a plain list literal")


@pytest.mark.parametrize("body", ["pass", "views: list[tuple[str, int]]"])
def test_subclassing_procedure_inherits_parent_views(world, body):
    (world.procedures / "frame_20_child.py").write_text(
        "from hardware.assembly.procedures.frame_10_base import FR10Base\n"
        f"class FR20Child(FR10Base):\n    {body}\n",
        encoding="utf-8",
    )
    figure = Figure(view="frame_20_child_assembled_cam0", name="child")
    world.figures[figure.filename] = figure

    assert run_check() == []
    assert check.check_procedures()[1]["frame_20_child"] == {
        ("assembled", 0),
        ("exploded", 0),
    }


def test_views_resolve_by_import_even_with_duplicate_names_and_aliases(world):
    # The child sorts before its parent. A third module also defines FR10Base.
    (world.procedures / "frame_05_child.py").write_text(
        "from hardware.assembly.procedures.frame_10_base import FR10Base as Parent\n"
        "class Child(Parent): pass\n",
        encoding="utf-8",
    )
    (world.procedures / "frame_30_other.py").write_text(
        "class FR10Base(BaseAssembly): views = []\n", encoding="utf-8"
    )
    findings, views = check.check_procedures()
    assert findings == []
    assert views["frame_05_child"] == views["frame_10_base"]
    assert views["frame_30_other"] == set()


def test_view_shortcuts_follow_import_aliases_just_like_base_classes(world):
    (world.procedures / "frame_20_extra.py").write_text(
        "from ..base import BaseAssembly as Parent, EXPLODED_CAM1 as OTHER_VIEW\n"
        "class Extra(Parent): views = [OTHER_VIEW]\n",
        encoding="utf-8",
    )
    findings, views = check.check_procedures()
    assert findings == []
    assert views["frame_20_extra"] == {("exploded", 1)}


def test_unrelated_class_name_cannot_make_a_helper_an_assembly(world):
    (world.procedures / "frame_20_other.py").write_text(
        "class FR10Base: pass\n", encoding="utf-8"
    )
    assert_finding("frame_20_other.py defines 0 assembly classes")


def test_procedure_relative_imports_resolve_in_the_procedures_package(world):
    (world.procedures / "frame_20_parent.py").write_text(
        "from ..base import BaseAssembly\n"
        "class Parent(BaseAssembly): views = [ASSEMBLED_CAM0]\n",
        encoding="utf-8",
    )
    (world.procedures / "frame_30_child.py").write_text(
        "from .frame_20_parent import Parent\nclass Child(Parent): pass\n",
        encoding="utf-8",
    )
    findings, views = check.check_procedures()
    assert findings == []
    assert views["frame_30_child"] == {("assembled", 0)}


def test_explicit_views_none_renders_all_and_is_permissive(world):
    (world.procedures / "frame_20_all.py").write_text(
        "class A(BaseAssembly):\n    views = None\n", encoding="utf-8"
    )
    figure = Figure(view="frame_20_all_assembled_cam3", name="all")
    world.figures[figure.filename] = figure

    assert run_check() == []


# ── generated annotations ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "figure,message",
    [
        (
            Figure(view="ghost_10_gone_exploded_cam0", name="screws"),
            "names unknown procedure",
        ),
        (
            Figure(view="frame_10_base_exploded_cam1", name="screws"),
            "targets exploded_cam1",
        ),
        (
            Figure(view="frame_10_base_cam0", name="screws"),
            "must name a procedure view",
        ),
        (
            Figure(view="frame_10_base_assembled_cam0_annotated_screws", name="screws"),
            "must name a procedure view",
        ),
        (
            Figure(view="frame_10_base_assembled_cam0", name="../bad"),
            "not a valid figure filename",
        ),
        (
            Figure(
                view="frame_10_base_assembled_cam0", name="screws", crop=(0, 0, -1, 2)
            ),
            "invalid crop",
        ),
        (
            Figure(
                view="frame_10_base_assembled_cam0", name="screws", crop=(0, 0, True, 2)
            ),
            "invalid crop",
        ),
        (
            Figure(
                view="frame_10_base_assembled_cam0",
                name="screws",
                crop=(0, 0, 1, float("nan")),
            ),
            "invalid crop",
        ),
    ],
)
def test_invalid_annotation_declaration_is_reported(world, figure, message):
    world.figures[figure.filename] = figure
    assert_finding(message)


# ── manual content ────────────────────────────────────────────────────────────


def test_manual_layout_typo_is_reported_before_rendering(world):
    (world.content / "02_x.json").write_text(
        json.dumps([{"type": "tall-lefft", "page": "install", "figures": []}]),
        encoding="utf-8",
    )

    assert_finding("02_x.json: page 'install'.type: unknown layout 'tall-lefft'")


def test_manual_reference_to_unknown_render_is_flagged(world):
    (world.content / "02_x.json").write_text(
        json.dumps(
            [
                {
                    "type": "solo",
                    "page": "example",
                    "figures": [{"src": "ghost_10_gone_exploded_cam0.svg"}],
                }
            ]
        ),
        encoding="utf-8",
    )

    assert_finding("neither a procedure render nor a hand figure")


def test_manual_reference_to_undeclared_view_is_flagged(world):
    (world.content / "02_x.json").write_text(
        json.dumps(
            [
                {
                    "type": "solo",
                    "page": "example",
                    "figures": [{"src": "frame_10_base_exploded_cam7.svg"}],
                }
            ]
        ),
        encoding="utf-8",
    )

    assert_finding("doesn't declare exploded_cam7 in views")


def test_manual_figure_without_annotation_is_flagged(world):
    (world.content / "02_x.json").write_text(
        json.dumps(
            [
                {
                    "type": "solo",
                    "page": "frame",
                    "figures": [
                        {"src": "frame_10_base_assembled_cam0_annotated_screws.svg"}
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    assert_finding("has no declared annotation")


def test_deleted_annotation_is_reported_without_retargeting_other_figures(world):
    other = Figure(view="frame_10_base_exploded_cam0", name="nut_positions")
    world.figures[other.filename] = other
    path = world.content / "01_frame.json"
    pages = json.loads(path.read_text(encoding="utf-8"))
    pages[0]["figures"].append({"src": other.filename})
    path.write_text(json.dumps(pages), encoding="utf-8")
    assert run_check() == []

    del world.figures["frame_10_base_exploded_cam0_annotated_screws.svg"]
    [finding] = run_check()
    assert "_annotated_screws.svg" in finding
    assert "has no declared annotation" in finding
    assert other.filename not in finding


def test_manual_content_with_invalid_json_is_flagged(world):
    (world.content / "02_x.json").write_text("{nope", encoding="utf-8")

    assert_finding("02_x.json is not valid JSON")


def test_malformed_manual_chapter_reports_a_finding(world):
    (world.content / "02_x.json").write_text("[null]", encoding="utf-8")
    assert_finding("manual chapter must be a JSON array of page objects")


@pytest.mark.parametrize(
    ("page", "reason"),
    [
        (
            {"type": "solo", "page": "example", "figures": [], "figuers": []},
            "figuers: unknown field",
        ),
        (
            {
                "type": "solo",
                "page": "example",
                "figures": [{"src": "part.svg", "alt": False}],
            },
            "figures[0].alt: expected text",
        ),
        ({"type": "solo", "page": "frame", "figures": []}, "duplicate page id"),
        (
            {
                "type": "solo",
                "page": "example",
                "figures": [{"src": "part.svg", "style": "width:80"}],
            },
            "figures[0].style: 'width:80' has a non-zero length without a CSS unit",
        ),
        (
            {
                "type": "toc",
                "page": "toc",
                "rows": [{"page": "ghost", "label": "Missing"}],
            },
            "unknown page id 'ghost'",
        ),
    ],
)
def test_strict_manual_validation_fails_the_static_gate(world, capsys, page, reason):
    (world.content / "02_x.json").write_text(json.dumps([page]), encoding="utf-8")
    assert check.main(["--log-format", "json"]) == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert any(
        event["event"] == "consistency_error"
        and "02_x.json" in event["message"]
        and reason in event["message"]
        for event in events
    )


def test_duplicate_json_keys_fail_the_static_gate(world):
    (world.content / "02_x.json").write_text(
        '[{"type":"solo","page":"example","figures":[],"figures":[]}]',
        encoding="utf-8",
    )
    assert_finding("02_x.json: duplicate JSON field 'figures'")


# ── sourcing ──────────────────────────────────────────────────────────────────


@pytest.fixture(params=["cn.json", "global.json"])
def vendor_filename(request):
    return request.param


def test_invalid_optional_tools_do_not_hide_vendor_errors(world, monkeypatch):
    def invalid_tools():
        raise BuildError("bad optional tool")

    monkeypatch.setattr(check, "load_optional_tools", invalid_tools)
    (world.vendors / "cn.json").unlink()
    findings = run_check()
    assert "sourcing: bad optional tool" in findings
    assert any("cn.json not found" in finding for finding in findings)


def test_bom_row_without_part_id_is_flagged(world):
    write_bom(world.content, world.vendors, [{"part_id": "p1"}, {"spec": "x"}])

    assert_finding("1 BOM row(s) missing a part_id")


def test_duplicate_bom_part_ids_are_flagged(world):
    write_bom(world.content, world.vendors, [{"part_id": "p1"}, {"part_id": "p1"}])

    assert_finding("duplicate BOM part_id(s): p1")


def test_unhashable_bom_part_id_is_flagged_not_crashed(world):
    rows = json.loads(world.bom.read_text(encoding="utf-8"))
    rows.append({"part_id": []})
    world.bom.write_text(json.dumps(rows), encoding="utf-8")
    assert_finding("missing a part_id (non-empty string required)")


def test_malformed_bom_row_is_flagged_not_crashed(world):
    # A non-object row must produce a finding, not an AttributeError that
    # aborts the whole gate and masks every other finding.
    write_bom(world.content, world.vendors, [{"part_id": "p1"}, "stray string"])

    assert_finding("malformed BOM row(s)")


def test_check_validates_the_document_date(world, monkeypatch, tmp_path):
    version = tmp_path / "MANUAL_VERSION"
    version.write_text("2026-02-29", encoding="utf-8")
    monkeypatch.setattr(common, "MANUAL_VERSION_FILE", version)
    assert_finding("MANUAL_VERSION must be a date")


def test_bom_fields_are_checked_even_without_a_manual_bom_page(world):
    (world.content / "11_bom.json").unlink()
    rows = json.loads(world.bom.read_text(encoding="utf-8"))
    del rows[0]["component"]
    world.bom.write_text(json.dumps(rows), encoding="utf-8")
    assert_finding("bom.json[0].component: required field is missing")


def test_missing_shared_bom_is_flagged(world):
    world.bom.unlink()
    assert_finding("Cannot read purchasing BOM")


@pytest.mark.parametrize("contents", ["{broken", "{}"])
def test_unreadable_shared_bom_is_flagged(world, contents):
    world.bom.write_text(contents, encoding="utf-8")
    assert any(finding.startswith("bom:") for finding in run_check())


def test_manual_cannot_override_shared_bom_rows(world):
    (world.content / "11_bom.json").write_text(
        json.dumps(
            [{"type": "bom", "rows_source": "bom", "rows": [{"part_id": "other"}]}]
        ),
        encoding="utf-8",
    )
    assert_finding("use rows_source instead of duplicating BOM rows")


def test_stale_vendor_part_id_is_flagged(world, vendor_filename):
    (world.vendors / vendor_filename).write_text(
        json.dumps([{"part_id": i} for i in ["p1", "p2", *EXTRUSION_IDS, "gone"]]),
        encoding="utf-8",
    )

    assert_finding("stale part_id(s) with no BOM row: gone")


def test_bom_row_missing_from_vendors_is_flagged(world, vendor_filename):
    (world.vendors / vendor_filename).write_text(
        json.dumps([{"part_id": i} for i in ["p1", *EXTRUSION_IDS]]), encoding="utf-8"
    )

    assert_finding(f"missing from {vendor_filename}: p2")


def test_missing_vendor_file_is_flagged(world, vendor_filename):
    (world.vendors / vendor_filename).unlink()

    assert_finding(f"{vendor_filename} not found")


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"suppliers": "Ditto"}, "has no row above"),
        ({"note": {"en": "{inquiry}", "zh": "OK"}}, "no inquiry message"),
        ({"suppliers": [{"url": "https://[bad"}]}, "suppliers[0].url: invalid URL"),
        ({"note": '<a href="https:///shop">Shop</a>'}, "note: invalid URL"),
    ],
)
def test_check_validates_supplier_cells_in_purchasing_order(world, fields, message):
    path = world.vendors / "global.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows[0].update(fields)
    # The first purchasing row is last in the vendor file.
    path.write_text(json.dumps(rows[::-1]), encoding="utf-8")
    assert_finding(message)


def test_check_allows_a_merged_row_that_precedes_its_anchor_in_vendor_json(world):
    path = world.vendors / "global.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows[0]["suppliers"] = [{"name": "Shop"}]
    rows[1]["suppliers"] = "Ditto"
    rows[0], rows[1] = rows[1], rows[0]
    path.write_text(json.dumps(rows), encoding="utf-8")
    assert run_check() == []


def test_check_rejects_a_changed_supplier_slot_after_reordering(world):
    path = world.vendors / "global.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    rows[0]["suppliers"] = [None, {"name": "Original shop"}]
    rows[1]["suppliers"] = [None, {"name": "Different shop"}]
    rows[2]["suppliers"] = [None, "Ditto"]
    rows[0], rows[1] = rows[1], rows[0]
    path.write_text(json.dumps(rows), encoding="utf-8")
    assert_finding(f"suppliers[1]' of entry '{rows[2]['part_id']}' would change value")


def test_vendor_file_with_invalid_json_is_flagged(world, vendor_filename):
    (world.vendors / vendor_filename).write_text("{nope", encoding="utf-8")

    assert_finding(f"{vendor_filename} is not valid JSON")


def test_duplicate_vendor_part_ids_are_flagged(world, vendor_filename):
    (world.vendors / vendor_filename).write_text(
        json.dumps([{"part_id": i} for i in ["p1", "p1", "p2", *EXTRUSION_IDS]]),
        encoding="utf-8",
    )

    assert_finding(f"duplicate part_id(s) in {vendor_filename}: p1")


@pytest.mark.parametrize("entry", [{}, {"part_id": []}, "extra row"])
def test_malformed_vendor_row_is_flagged_even_if_all_parts_are_present(world, entry):
    path = world.vendors / "global.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps([entry, *rows]), encoding="utf-8")
    assert_finding("global.json row 1")


# ── extrusions ────────────────────────────────────────────────────────────────


def test_bom_stating_another_extrusion_length_is_flagged(world):
    rows = [dict(r) for r in EXTRUSION_ROWS]
    rows[0]["spec"] = {"en": "Length 999 mm", "zh": "长度 999 mm"}
    write_bom(world.content, world.vendors, [{"part_id": "p1"}], extrusions=rows)

    assert_finding("extrusions: BOM row 'ext-2040-y' spec [en] does not state")


def test_extrusion_without_a_bom_row_is_flagged(world):
    rows = [r for r in EXTRUSION_ROWS if r["part_id"] != "ext-1020-x-beam"]
    write_bom(world.content, world.vendors, [{"part_id": "p1"}], extrusions=rows)

    assert_finding("extrusions: no BOM row with part_id 'ext-1020-x-beam'")
