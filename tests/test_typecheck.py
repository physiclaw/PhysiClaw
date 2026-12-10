"""Check mypy discovery and public types from a consumer’s perspective."""

import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import TypedDict

import pytest

CONFIG = Path(__file__).resolve().parents[1] / "pyproject.toml"
pytestmark = pytest.mark.slow


class Diagnostic(TypedDict):
    file: str
    code: str
    message: str
    severity: str


def write_source(path: Path, source: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(source), encoding="utf-8")
    return path


def mypy_errors(cwd: Path, *sources: Path) -> list[Diagnostic]:
    check = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--output=json",
            "--config-file",
            CONFIG.name,
            *sources,
        ],
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
    )
    assert check.returncode == 1, check.stdout + check.stderr
    diagnostics: list[Diagnostic] = [
        json.loads(line) for line in check.stdout.splitlines()
    ]
    return [d for d in diagnostics if d["severity"] == "error"]


def test_mypy_checks_sources_and_test_bodies_but_skips_generated_files(
    tmp_path: Path,
) -> None:
    (tmp_path / CONFIG.name).write_bytes(CONFIG.read_bytes())
    write_source(
        tmp_path / "src/example_lib/__init__.py",
        "def twice(value: int) -> int: return 2 * value\n",
    )
    write_source(
        tmp_path / "new_tool/command.py",
        """\
        from example_lib import twice
        from nonexistent_example_dep import Model  # type: ignore[import-not-found]

        def missing_annotation(value):
            return value

        def missing_element_type(values: list) -> int:
            return len(values)

        def use_model(model: Model) -> None:
            pass

        def maybe_defined(flag: bool) -> int:
            if flag:
                result = 1
            return result

        twice("wrong argument type")
        broken: int = "text"  # type: ignore
        fine: int = 1  # type: ignore[assignment]
        """,
    )
    (tmp_path / ".gitignore").write_text("output/\n", encoding="utf-8")
    write_source(tmp_path / "output/ignored.py", "broken: int = 'no'\n")
    write_source(
        tmp_path / "tests/nested/test_example.py",
        """\
        from example_lib import twice

        def test_example(tmp_path):
            twice("wrong argument type")
            broken: int = "text"
        """,
    )

    errors = mypy_errors(tmp_path)
    expected = {
        "no-untyped-def",
        "type-arg",
        "no-any-unimported",
        "possibly-undefined",
        "arg-type",
        "ignore-without-code",
        "unused-ignore",
    }
    by_file: dict[str, set[str]] = {}
    for error in errors:
        by_file.setdefault(Path(error["file"]).name, set()).add(error["code"])
    assert by_file == {
        "command.py": expected,
        "test_example.py": {"arg-type", "assignment"},
    }, errors


def consumer_errors(tmp_path: Path, source: str) -> list[Diagnostic]:
    return mypy_errors(CONFIG.parent, write_source(tmp_path / "consumer.py", source))


def test_lazy_package_exports_reject_misspelled_imports(tmp_path: Path) -> None:
    errors = consumer_errors(
        tmp_path,
        """\
        from physiclaw import PhysiClaw, MisspelledController
        from physiclaw.core import PhysiClaw as Core, MissingController

        def controller() -> type[Core]:
            return PhysiClaw
        """,
    )
    assert len(errors) == 2, errors
    assert all(error["code"] == "attr-defined" for error in errors), errors
    assert any('"MisspelledController"' in error["message"] for error in errors)
    assert any('"MissingController"' in error["message"] for error in errors)


def test_validated_fields_and_setup_results_keep_their_types(tmp_path: Path) -> None:
    errors = consumer_errors(
        tmp_path,
        """\
        from typing import assert_type

        from physiclaw.agent.engine.mcp_tool import McpClient
        from physiclaw.agent.trace.decisions import DecisionReport
        from physiclaw.common.mcp_blocks import McpBlock
        from physiclaw.common.runtime_state import read_live
        from physiclaw.core.bridge.calib import CalibrationState
        from physiclaw.core.orchestration.perception import Perception
        from physiclaw.core.setup.run_log import run_setup_step

        def check(calibration: CalibrationState, perception: Perception) -> None:
            if (state := read_live()) is not None:
                assert_type(state["port"], int)
            if (touch := calibration.wait_touch()) is not None:
                assert_type(touch["x"], float)
            if (dim := calibration.screen_dimension) is not None:
                assert_type(dim.get("width"), float | None)
            decision = perception.watch()
            assert_type(decision["wake"], bool)
            if "banner" in decision:
                assert_type(decision["banner"]["wake"], bool)
            if "dock" in decision:
                assert_type(decision["dock"]["warm_delta"], int)
                assert_type(decision["dock"]["wake"], bool)

        def check_report(report: DecisionReport) -> None:
            latency = report["latency"]["answered"]
            assert_type(latency["samples"], int)
            assert_type(latency["missing"], int)
            assert_type(latency["p50_ms"], float | None)
            elapsed = report["usage"]["groups"][0]["elapsed_ms"]
            assert_type(elapsed["missing"], int)

        class CustomClient(McpClient):
            pass

        async def check_client(client: CustomClient) -> None:
            async with client as connected:
                assert_type(connected, CustomClient)

        def check_block(block: McpBlock) -> None:
            if block["type"] == "image":
                assert_type(block["data"], str)
            else:
                assert_type(block["text"], str)

        def capture() -> bytes:
            return b"frame"

        result = run_setup_step(object(), "capture", capture)
        assert_type(result, bytes)
        invalid: str = result
        """,
    )
    assert len(errors) == 1 and errors[0]["code"] == "assignment", errors


def test_blob_detectors_require_a_pair_of_bounds_or_complete_ranges(
    tmp_path: Path,
) -> None:
    errors = consumer_errors(
        tmp_path,
        """\
        import numpy as np
        from physiclaw.core.vision.blobs import find_all_hsv_blobs, find_largest_hsv_blob

        def check(frame: np.ndarray) -> None:
            low, high = (0, 100, 100), (10, 255, 255)
            ranges = [(low, high)]
            find_all_hsv_blobs(frame, low, high, min_area=10)
            find_largest_hsv_blob(frame, ranges, morph_kernel=(3, 3))
            lo = np.array(low, dtype=np.uint8)
            hi = np.array(high, dtype=np.uint8)
            find_all_hsv_blobs(frame, [(lo, hi)])
            find_largest_hsv_blob(frame, lo, hi)
            find_all_hsv_blobs(frame, low)
            find_largest_hsv_blob(frame, ranges, high)
        """,
    )
    assert len(errors) == 2, errors
    assert any("find_all_hsv_blobs" in error["message"] for error in errors), errors
    assert any("find_largest_hsv_blob" in error["message"] for error in errors), errors
