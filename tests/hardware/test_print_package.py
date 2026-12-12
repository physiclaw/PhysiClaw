from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

pytest.importorskip("build123d", reason="CAD group not installed")

from build123d import import_step

from hardware.documents.bom.loader import load_purchasing_rows
from hardware.parts import build_custom_parts as printing
from hardware.parts.export_custom import ALL_PARTS
from tests.symlink_helpers import symlink_to


def test_print_kit_matches_export_registry_and_manual_quantity():
    actual = {cls: qty for cls, qty, _, _ in printing.CUSTOM_PARTS}
    assert len(actual) == len(printing.CUSTOM_PARTS), "duplicate print designs"
    assert actual == {type(part): part.qty for part in ALL_PARTS}
    (row,) = [
        row for row in load_purchasing_rows() if row["part_id"] == "printed-parts"
    ]
    assert sum(actual.values()) == int(row["qty"])


@pytest.mark.slow
def test_print_package_has_one_valid_step_and_two_manifest_entries_per_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(printing, "OUT_DIR", tmp_path)
    monkeypatch.setattr(printing, "ZIP_PATH", tmp_path / "parts.zip")
    with zipfile.ZipFile(printing.build()) as archive:
        english = archive.read("3d_printed_parts_guide.txt").decode()
        chinese = archive.read("3d打印零件说明.txt").decode()
        assert len(archive.namelist()) == len(printing.CUSTOM_PARTS) + 2
        for cls, qty, en, zh in printing.CUSTOM_PARTS:
            filename = f"physiclaw_{cls(qty=qty).output_path().name}"
            for manifest, name in ((english, en), (chinese, zh)):
                (row,) = [
                    line for line in manifest.splitlines() if line.startswith(filename)
                ]
                assert row.split(maxsplit=2) == [filename, str(qty), name]
            step = tmp_path / filename
            step.write_bytes(archive.read(filename))
            model = import_step(str(step))
            assert model.is_valid
            assert len(model.solids()) == 1


def test_linked_print_directory_cannot_redirect_export(tmp_path, monkeypatch):
    original = tmp_path / "original"
    original.mkdir()
    directory = tmp_path / "print_3d"
    symlink_to(directory, original, target_is_directory=True)
    monkeypatch.setattr(printing, "OUT_DIR", directory)
    monkeypatch.setattr(printing, "ZIP_PATH", directory / "parts.zip")
    with pytest.raises(OSError, match="linked output directory"):
        printing.build()
    assert not list(original.iterdir())


@pytest.mark.parametrize("failure", ["exception", "partial", "empty"])
def test_failed_part_export_preserves_previous_print_package(
    tmp_path, monkeypatch, failure
):
    tmp_path = tmp_path / "print-output"
    tmp_path.mkdir()
    target = tmp_path / "parts.zip"
    target.write_bytes(b"previous complete package")
    monkeypatch.setattr(printing, "OUT_DIR", tmp_path)
    monkeypatch.setattr(printing, "ZIP_PATH", target)

    def fail(shape, path):
        if failure == "empty":
            Path(path).touch()
            return True
        Path(path).write_bytes(b"partial STEP export")
        if failure == "exception":
            raise RuntimeError("Could not export STEP")
        return False

    monkeypatch.setattr("hardware.parts.base.export_step", fail)
    with pytest.raises(RuntimeError, match="Could not export STEP"):
        printing.build()
    assert target.read_bytes() == b"previous complete package"
    assert list(tmp_path.iterdir()) == [target]
