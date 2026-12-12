import json

import pytest

from hardware import check
from hardware.documents import BuildError
from hardware.documents.bom import loader as bom
from hardware.documents.common import typeset_quantities
from hardware.documents.dimensions import resolve_dimensions
from hardware.documents.sourcing import build as sourcing
from hardware.documents.sourcing import urls


def test_dimension_tokens_resolve_nested_data_without_mutating_templates():
    template = [{"spec": "{X_RAIL_LENGTH} mm", "note": "send {inquiry}"}]
    resolved = resolve_dimensions(template, source="example.json")
    assert resolved[0]["spec"] != template[0]["spec"]
    assert template[0]["spec"] == "{X_RAIL_LENGTH} mm"
    assert resolved[0]["note"] == "send {inquiry}"


def test_unknown_dimension_fails_with_source_and_token():
    with pytest.raises(BuildError, match=r"example.json.*\{X_RAIL_LENGHT\}"):
        resolve_dimensions({"spec": "{X_RAIL_LENGHT} mm"}, source="example.json")


def test_vendor_scaffold_preserves_dimension_tokens(tmp_path, monkeypatch):
    path = tmp_path / "global.json"
    entries = [{"part_id": "rail", "inquiry": "{X_RAIL_LENGTH} mm"}]
    path.write_text(json.dumps(entries), encoding="utf-8")
    monkeypatch.setattr(sourcing, "VENDOR_FILES", {"en": path})
    monkeypatch.setattr(sourcing, "load_purchasing_rows", lambda: [{"part_id": "rail"}])
    monkeypatch.setattr(
        sourcing, "render_document", lambda *args, **kwargs: "<html></html>"
    )
    sourcing.build(["en"], tmp_path / "output", scaffold=True)
    assert json.loads(path.read_text(encoding="utf-8")) == entries


def test_check_scaffold_and_url_review_match_the_same_literal_part_id(
    tmp_path, monkeypatch
):
    part_id = "rail-{X_RAIL_LENGTH}"
    bom_file = tmp_path / "bom.json"
    row = {
        "part_id": part_id,
        "component": {"en": "Rail"},
        "cls": {"en": "Hardware"},
        "spec": "{X_RAIL_LENGTH} mm",
        "qty": "1",
        "desc": "",
    }
    bom_file.write_text(json.dumps([row]), encoding="utf-8")
    monkeypatch.setattr(bom, "BOM_FILE", bom_file)
    path = tmp_path / "global.json"
    entries = [
        {
            "part_id": part_id,
            "suppliers": [
                {
                    "name": "Shop",
                    "url": "https://www.aliexpress.com/item/10000.html",
                    "product": "{X_RAIL_LENGTH} mm rail",
                }
            ],
        }
    ]
    path.write_text(json.dumps(entries), encoding="utf-8")
    for module in (check, sourcing, urls):
        monkeypatch.setattr(module, "VENDOR_FILES", {"en": path})

    rows = bom.load_purchasing_rows()
    assert check.check_sourcing(rows) == []
    candidates = urls.collect_candidates(rows, {"en": entries})
    [usage] = candidates[0].usages
    assert usage.part_id == part_id
    assert usage.product == resolve_dimensions("{X_RAIL_LENGTH} mm rail", source="test")
    [html] = sourcing.build(["en"], tmp_path / "out", scaffold=True)
    page = html.read_text(encoding="utf-8")
    assert f'data-pid="{part_id}"' in page
    assert typeset_quantities(f'<div class="v-prod">{usage.product}</div>') in page
    assert json.loads(path.read_text(encoding="utf-8")) == entries
