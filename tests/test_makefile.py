"""Test Make recipes in isolated checkouts with recording runners and local fixtures."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.timing_helpers import PROCESS_TIMEOUT

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow  # Native make/Python startup is not a unit-test budget.

ENCODING_TESTS = [
    "tests/test_text_encoding.py",
    "tests/common/test_text.py",
    "tests/scripts/test_eval_context.py",
    "tests/scripts/test_loc.py",
    "tests/cli/test_session_debug.py",
    "tests/hardware/documents/sourcing/test_urls.py",
]
ENCODING_COMMANDS = [
    [
        "-X",
        f"utf8={mode}",
        "-X",
        "warn_default_encoding",
        "-W",
        "error::EncodingWarning",
        "-m",
        "pytest",
        *ENCODING_TESTS,
    ]
    for mode in (0, 1)
]
CAD = ["--locked", "--group", "cad", "python", "-m", "hardware"]
VIDEO = [*CAD, "blender", "--video"]
VIDEO_HD = [*VIDEO, "--resolution", "1080p"]
DOC = ["--locked", "python", "-m", "hardware"]
PYTEST = ["--locked", "--group", "dev", "--group", "cad", "pytest"]
COVERAGE = ["--cov", "--cov-report=term-missing", "--cov-report=html", "--cov-branch"]
ESP32 = ["--manifest-path", "firmware/esp32/Cargo.toml"]
ROUTES = [
    ("test-bootstrap", [], [[*PYTEST, "--version"]]),
    ("test", [], [PYTEST]),
    ("test-fast", [], [PYTEST]),
    ("test-cov", [], [[*PYTEST, *COVERAGE]]),
    ("test-all-cov", [], [[*PYTEST, "-m", "", *COVERAGE]]),
    ("test-slow", [], [[*PYTEST, "-m", "slow"]]),
    ("test-integration", [], [[*PYTEST, "-m", "integration"]]),
    ("test-all", [], [[*PYTEST, "-m", ""]]),
    ("testall", [], [[*PYTEST, "-m", ""]]),
    ("test-encoding", [], ENCODING_COMMANDS),
    (
        "mutate",
        ["MOD=src/has space.py"],
        [["mutmut", "run", "--paths-to-mutate", "src/has space.py"]],
    ),
    (
        "fmt",
        [],
        [["ruff", "format", "."]],
    ),
    (
        "typecheck",
        [],
        [
            [
                "--locked",
                "--group",
                "typecheck",
                "mypy",
                "--config-file",
                "pyproject.toml",
            ]
        ],
    ),
    ("loc", [], [["scripts/loc.py"]]),
    (
        "esp32-check",
        [],
        [
            ["fmt", *ESP32, "--check"],
            ["clippy", "--locked", *ESP32, "--all-targets", "--", "-D", "warnings"],
            ["test", "--locked", *ESP32],
            ["-m", "pytest", "-q", "firmware/esp32/tests"],
        ],
    ),
    ("firmware", [], [["--script", "firmware/esp32/bundle.py"]]),
    ("pcb-check", [], [[*PYTEST, "-m", "", "tests/pcb"]]),
    ("pcb-bundle", [], [["--locked", "python", "-m", "pcb.bundle"]]),
    ("pcb-build", [], [["pcb/build.py"]]),
    (
        "pcb-build",
        ["ARGS=--board PCW-MC-R5 --check"],
        [["pcb/build.py", "--board", "PCW-MC-R5", "--check"]],
    ),
    ("pcb-build", ["ARGS=--3d --verbose"], [["pcb/build.py", "--3d", "--verbose"]]),
    ("manual", [], [[*CAD, "build"], [*DOC, "manual", "--pdf"], [*DOC, "sourcing"]]),
    ("hw-parts", [], [[*CAD, "parts"]]),
    ("hw-build", ["ARGS=--bom"], [[*CAD, "build", "--bom"]]),
    ("hw-blender", ["ARGS=--pictures"], [[*CAD, "blender", "--pictures"]]),
    ("video", [], [VIDEO]),
    ("video", ["ARGS=24 --quality low"], [[*VIDEO, "24", "--quality", "low"]]),
    ("video", ["hw-video"], [VIDEO]),
    ("video-hd", [], [VIDEO_HD]),
    ("video-hd", ["ARGS=10"], [[*VIDEO_HD, "10"]]),
    ("video-hd", ["ARGS=--join"], [[*VIDEO_HD, "--join"]]),
    ("video-hd", ["ARGS=--quality low"], [[*VIDEO_HD, "--quality", "low"]]),
    ("hw-video", ["ARGS=01"], [[*VIDEO, "01"]]),
    ("hw-video", [], [VIDEO]),
    ("hw-video", ["ARGS=--resolution 1080p"], [VIDEO_HD]),
    ("hw-check", ["ARGS=--help"], [[*DOC, "check", "--help"]]),
    ("hw-step", ["ARGS=procedure_name"], [[*CAD, "step", "procedure_name"]]),
    ("hw-print", [], [[*CAD, "print"]]),
    ("hw-manual", [], [[*DOC, "manual"]]),
    ("hw-manual-pdf", ["ARGS=--lang en"], [[*DOC, "manual", "--pdf", "--lang", "en"]]),
    ("hw-sourcing", [], [[*DOC, "sourcing"]]),
    ("hw-url", [], [[*DOC, "url"]]),
    ("hw-drawing", [], [[*DOC, "drawing", "--pdf"]]),
    ("hw-rebuild", ["ARGS=--bom"], [[*CAD, "build", "--no-cache", "--bom"]]),
    ("hw-preflight", [], [[*DOC, "release", "preflight"]]),
    ("hw-prepare", [], [[*CAD, "release", "prepare"]]),
    ("hw-verify", [], [[*DOC, "release", "verify"]]),
    ("hw-publish", [], [[*DOC, "release", "publish"]]),
    ("hw-release", [], [[*CAD, "release", "deploy"]]),
]
ROUTES.extend(
    (f"test-encoding-{mode}", [], [command])
    for mode, command in enumerate(ENCODING_COMMANDS)
)


@pytest.fixture
def make_project(tmp_path, request):
    project = tmp_path / getattr(request, "param", "make checkout")
    project.mkdir()
    shutil.copyfile(ROOT / "Makefile", project / "Makefile")
    capture = project / "capture runner.py"
    capture.write_text(
        "import json, os, sys\n"
        "keys = ('VERSION', 'VERBOSE', 'HW_VERSION', 'RUN_ID', 'JSON')\n"
        "record = {'argv': sys.argv[1:], 'env': {k: os.environ.get(k) for k in keys}}\n"
        "print('MAKE_CAPTURE=' + json.dumps(record), flush=True)\n"
        "raise SystemExit(int(os.environ.get('MAKE_CAPTURE_EXIT', '0')))\n",
        encoding="utf-8",
    )
    runner = f'"{Path(sys.executable).as_posix()}" "{capture.as_posix()}"'
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "MAKEFLAGS",
            "MFLAGS",
            "MAKELEVEL",
            "MAKEFILES",
            "VERSION",
            "VERBOSE",
            "RUN_ID",
            "JSON",
            "RELEASE_FLOW",
            "HW_VERSION",
            "UV_PUBLISH_TOKEN",
            "DOCS_DEPLOY_SCRIPT",
        }
    }
    env["PYTHONIOENCODING"] = "utf-8"
    env["MAKE_PATH_CANARY"] = "unexpected expansion"

    def invoke(*arguments, exit_code=0, extra_env=None):
        command = [
            "make",
            "--no-print-directory",
            "-j4",
            f"PY={runner}",
            f"PYTHON={runner}",
            f"CARGO={runner}",
            *arguments,
        ]
        if os.name == "nt":
            command.append("SHELL=cmd.exe")
        result = subprocess.run(
            command,
            cwd=project,
            env={**env, "MAKE_CAPTURE_EXIT": str(exit_code), **(extra_env or {})},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PROCESS_TIMEOUT,
        )
        records = [
            json.loads(line.removeprefix("MAKE_CAPTURE="))
            for line in result.stdout.splitlines()
            if line.startswith("MAKE_CAPTURE=")
        ]
        return result, records

    return project, invoke


@pytest.mark.parametrize(
    "target, options, expected", ROUTES, ids=[row[0] for row in ROUTES]
)
def test_make_target_forwards_exact_arguments(make_project, target, options, expected):
    _, invoke = make_project

    result, records = invoke(target, *options)

    assert result.returncode == 0, result.stdout + result.stderr
    assert [record["argv"] for record in records] == expected


@pytest.mark.parametrize("target", ["hw-mark", "hw-replay", "hw-annotate", "hw-camera"])
def test_removed_hardware_targets_are_rejected(make_project, target):
    _, invoke = make_project

    result, records = invoke(target)

    assert result.returncode != 0
    assert "No rule to make target" in result.stderr
    assert target in result.stderr
    assert records == []


@pytest.mark.parametrize(
    "target",
    [
        "bump",
        "build",
        "publish",
        "release",
        "release-check",
        "release-start",
        "release-status",
        "release-approve",
        "release-watch",
    ],
)
def test_make_release_uses_one_guarded_driver_and_environment_data(
    make_project, target
):
    _, invoke = make_project
    version = "1.2.3 & literal-data"

    run_id = "123 & literal-data"
    result, records = invoke(
        target, f"VERSION={version}", "VERBOSE=1", f"RUN_ID={run_id}", "JSON=1"
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert [record["argv"] for record in records] == [
        ["--no-project", "python", "scripts/release.py", target]
    ]
    assert records[0]["env"] == {
        "VERSION": version,
        "VERBOSE": "1",
        "HW_VERSION": "",
        "RUN_ID": run_id,
        "JSON": "1",
    }


def test_make_hardware_release_passes_version_as_environment_data(make_project):
    _, invoke = make_project
    version = "1.2 & literal-data"

    result, records = invoke("hw-publish", f"HW_VERSION={version}")

    assert result.returncode == 0, result.stdout + result.stderr
    assert records[0]["argv"] == [*DOC, "release", "publish"]
    assert records[0]["env"]["HW_VERSION"] == version


@pytest.mark.parametrize(
    "target, expected",
    [("docs-deploy", []), ("check-site-assets", ["--check-only"])],
)
@pytest.mark.parametrize("external_makefile", [False, True])
@pytest.mark.parametrize(
    "make_project",
    ["make checkout", "make checkout %MAKE_PATH_CANARY% $MAKE_PATH_CANARY & literal"],
    indirect=True,
    ids=["spaces", "shell-syntax"],
)
def test_make_docs_commands_use_cwd_or_explicit_driver_path(
    make_project, external_makefile, target, expected
):
    project, invoke = make_project
    (project / "scripts").mkdir()
    shutil.copyfile(
        project / "capture runner.py", project / "scripts" / "docs_deploy.py"
    )
    settings = project.parent / "settings.mk"
    settings.write_text(
        "# An earlier makefile must not become part of the path.\n", encoding="utf-8"
    )
    options = {
        False: (),
        True: (
            "-C",
            str(project.parent),
            "-f",
            str(settings),
            "-f",
            str(project / "Makefile"),
        ),
    }[external_makefile]
    extra_env = (
        {"DOCS_DEPLOY_SCRIPT": str(project / "scripts" / "docs_deploy.py")}
        if external_makefile
        else {}
    )

    result, records = invoke(
        target,
        *options,
        f'PYTHON="{Path(sys.executable).as_posix()}"',
        extra_env=extra_env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert [record["argv"] for record in records] == [expected]


@pytest.mark.parametrize(
    "target, expected",
    [("docs-deploy", []), ("check-site-assets", ["--check-only"])],
)
@pytest.mark.parametrize("source", ["multiple-files", "include"])
def test_make_docs_commands_accept_other_makefiles_from_checkout(
    make_project, source, target, expected
):
    project, invoke = make_project
    (project / "scripts").mkdir()
    shutil.copyfile(
        project / "capture runner.py", project / "scripts" / "docs_deploy.py"
    )
    (project / "settings.mk").write_text("# Local build settings.\n", encoding="utf-8")
    (project / "wrapper.mk").write_text(
        "include settings.mk\ninclude Makefile\n", encoding="utf-8"
    )
    options = {
        "multiple-files": ("-f", "settings.mk", "-f", "Makefile"),
        "include": ("-f", "wrapper.mk"),
    }[source]

    result, records = invoke(
        target, *options, f'PYTHON="{Path(sys.executable).as_posix()}"'
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert [record["argv"] for record in records] == [expected]


@pytest.mark.parametrize("target", ["docs-deploy", "check-site-assets"])
def test_make_docs_commands_missing_driver_fails_without_running_worker(
    make_project, target
):
    _, invoke = make_project

    result, records = invoke(
        target,
        f'PYTHON="{Path(sys.executable).as_posix()}"',
        extra_env={"DOCS_DEPLOY_SCRIPT": "missing_docs.py"},
    )

    assert result.returncode != 0
    assert "missing_docs.py" in result.stderr
    assert records == []


def test_make_lint_checks_and_formats_the_repository_root(make_project):
    _, invoke = make_project

    result, records = invoke("lint")

    assert result.returncode == 0, result.stdout + result.stderr
    assert len(records) == 2
    assert records[0]["argv"] == ["ruff", "check", "."]
    assert records[1]["argv"] == ["ruff", "format", "--check", "."]


@pytest.mark.parametrize("target, variable", [("mutate", "MOD"), ("hw-step", "ARGS")])
@pytest.mark.parametrize("value", ["", "   "])
def test_make_missing_required_argument_fails_before_running_anything(
    make_project, target, variable, value
):
    _, invoke = make_project

    result, records = invoke(target, f"{variable}={value}")

    assert result.returncode != 0
    assert f"usage: make {target} {variable}=" in result.stdout + result.stderr
    assert records == []


@pytest.mark.parametrize(
    "target",
    [
        "test-encoding",
        "manual",
        "lint",
        "release",
        "hw-release",
        "docs-deploy",
        "check-site-assets",
    ],
)
def test_make_failure_stops_recipe_and_propagates_nonzero_result(make_project, target):
    _, invoke = make_project

    result, records = invoke(target, exit_code=7)

    assert result.returncode != 0
    assert len(records) == 1
    assert "Error 7" in result.stderr


@pytest.mark.parametrize("target", [None, "help", "hw-help"])
def test_make_help_and_default_do_not_run_a_worker(make_project, target):
    _, invoke = make_project
    arguments = () if target is None else (target,)

    result, records = invoke(*arguments)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.isascii()
    assert "hw-build" in result.stdout and "hw-release" in result.stdout
    for command in ("hw-video", "video", "video-hd"):
        assert f"make {command} [" in result.stdout
    assert "high quality" in result.stdout and "--quality low" in result.stdout
    assert all(
        target not in result.stdout
        for target in ("hw-mark", "hw-replay", "hw-annotate", "hw-camera")
    )
    assert records == []


def test_make_ui_discovers_only_ui_suites(make_project):
    project, invoke = make_project
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed")
    version = subprocess.check_output([node, "--version"], timeout=PROCESS_TIMEOUT)
    if int(version.removeprefix(b"v").split(b".")[0]) < 22:
        pytest.skip("UI tests require Node.js 22 or later")

    tests = project / "tests"
    nested = tests / "web" / "nested"
    nested.mkdir(parents=True)
    for excluded in (tests / "ui_fixture.cjs", nested / "test_other.cjs"):
        excluded.write_text('throw Error("unexpected file")', encoding="utf-8")
    result, _ = invoke("test-ui")
    assert result.returncode != 0
    assert "No UI test files found" in result.stderr

    suites = [tests / "test_root_ui.cjs", nested / "test_nested_ui.cjs"]
    for suite in suites:
        suite.write_text(f'console.log("{suite.name} ran")', encoding="utf-8")
    result, _ = invoke("test-ui")
    assert result.returncode == 0, result.stdout + result.stderr
    for suite in suites:
        assert f"{suite.name} ran" in result.stdout

    (nested / "test_failure_ui.cjs").write_text(
        'throw Error("failed")', encoding="utf-8"
    )
    result, _ = invoke("test-ui")
    assert result.returncode != 0


def test_every_make_target_has_a_routing_or_help_check():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    declared = {
        name
        for targets in re.findall(r"^([\w-]+(?: [\w-]+)*):", makefile, re.MULTILINE)
        for name in targets.split()
    }

    covered = {row[0] for row in ROUTES} | {
        "bump",
        "build",
        "publish",
        "release",
        "release-check",
        "release-start",
        "release-status",
        "release-approve",
        "release-watch",
        "docs-deploy",
        "check-site-assets",
        "lint",
        "help",
        "hw-help",
        "test-ui",
    }

    assert declared == covered
