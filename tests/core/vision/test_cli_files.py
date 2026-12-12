"""Diagnostic entry points keep filesystem I/O independent of OpenCV paths."""

import importlib.util
import json
import runpy
import sys

import cv2
import numpy as np
import pytest

from physiclaw.common import paths
from physiclaw.common.image import read_image, write_image


def _run_vision_cli(tmp_path, monkeypatch, mocker, module, *options):
    from rapidocr.utils.output import RapidOCROutput

    source = tmp_path / "截图.png"
    target = tmp_path / "标注.png"
    write_image(source, np.zeros((32, 32, 3), dtype=np.uint8))
    model = paths.omniparser_onnx()
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"stubbed inference model")
    net = mocker.Mock()
    net.forward.return_value = np.zeros((1, 5, 1), dtype=np.float32)
    mocker.patch.object(cv2.dnn, "readNetFromONNX", return_value=net)
    mocker.patch(
        "rapidocr.RapidOCR", return_value=mocker.Mock(return_value=RapidOCROutput())
    )
    args = [module, str(source), "--output", str(target), *options]
    monkeypatch.setattr(sys, "argv", args)

    spec = importlib.util.find_spec(f"physiclaw.core.vision.{module}")
    assert spec is not None and spec.origin is not None
    runpy.run_path(spec.origin, run_name="__main__")

    return target


@pytest.mark.parametrize("module", ["icon_detect", "ocr", "ui_elements"])
def test_image_cli_reads_and_writes_unicode_paths(
    tmp_path, monkeypatch, mocker, module
):
    target = _run_vision_cli(tmp_path, monkeypatch, mocker, module)
    assert read_image(target) is not None


def test_ui_elements_json_stdout_matches_saved_file(
    tmp_path, monkeypatch, mocker, capsys
):
    target = _run_vision_cli(tmp_path, monkeypatch, mocker, "ui_elements", "--json")
    assert json.loads(capsys.readouterr().out) == json.loads(
        target.with_suffix(".json").read_text(encoding="utf-8")
    )
