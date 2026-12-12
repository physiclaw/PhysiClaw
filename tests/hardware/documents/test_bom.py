import json

import pytest

from hardware.documents import BuildError
from hardware.documents.bom import loader as bom
from hardware.documents.sourcing import build as sourcing


@pytest.fixture
def bom_file(tmp_path, monkeypatch):
    path = tmp_path / "bom.json"
    monkeypatch.setattr(bom, "BOM_FILE", path)
    return path


def test_load_bom_rows_reads_shared_data_in_authored_order(bom_file):
    rows = [{"part_id": "p2", "qty": "4"}, {"part_id": "p1", "qty": "2"}]
    bom_file.write_text(json.dumps(rows), encoding="utf-8")
    assert [dict(row) for row in bom.load_bom_rows()] == rows


def test_sourcing_checks_display_fields_before_touching_files(bom_file, tmp_path):
    bom_file.write_text('[{"part_id":"p1","qty":"4"}]', encoding="utf-8")
    output = tmp_path / "sourcing"
    with pytest.raises(BuildError, match=r"bom\.json\[0\]\.cls: required field"):
        sourcing.build(["en"], output, scaffold=False)
    assert not output.exists()


def test_empty_bom_raises(bom_file):
    bom_file.write_text("[]", encoding="utf-8")
    with pytest.raises(BuildError, match="no purchasing BOM rows"):
        bom.load_bom_rows()


@pytest.mark.parametrize("part_id", [None, "", [], 123])
def test_load_bom_rows_with_invalid_part_id_raises(bom_file, part_id):
    bom_file.write_text(json.dumps([{"part_id": part_id}]), encoding="utf-8")
    with pytest.raises(BuildError, match="missing a part_id"):
        bom.load_bom_rows()


def test_load_bom_rows_with_duplicate_part_ids_raises(bom_file):
    bom_file.write_text('[{"part_id": "p1"}, {"part_id": "p1"}]', encoding="utf-8")
    with pytest.raises(BuildError, match="duplicate BOM part_id"):
        bom.load_bom_rows()


def test_duplicate_bom_fields_cannot_replace_a_quantity_silently(bom_file):
    bom_file.write_text('[{"part_id":"p1","qty":"2","qty":"4"}]', encoding="utf-8")
    with pytest.raises(BuildError, match="bom.json: duplicate JSON field 'qty'"):
        bom.load_bom_rows()


@pytest.mark.parametrize("contents", ["{}", '"bom"', "null"])
def test_bom_requires_an_array(bom_file, contents):
    bom_file.write_text(contents, encoding="utf-8")
    with pytest.raises(BuildError, match="must be a JSON array"):
        bom.load_bom_rows()


def test_missing_bom_reports_a_build_error(bom_file):
    with pytest.raises(BuildError, match="Cannot read purchasing BOM"):
        bom.load_bom_rows()


def test_invalid_json_reports_a_build_error(bom_file):
    bom_file.write_text("{broken", encoding="utf-8")
    with pytest.raises(BuildError, match="Cannot read purchasing BOM"):
        bom.load_bom_rows()


def test_malformed_row_reports_a_build_error(bom_file):
    bom_file.write_text('["stray row"]', encoding="utf-8")
    with pytest.raises(BuildError, match="malformed BOM row"):
        bom.load_bom_rows()
