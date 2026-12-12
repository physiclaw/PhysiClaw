"""Tests for hardware/assembly/build_procedures.py — dispatcher/worker glue.

The real module drives CAD geometry (build123d / OCCT) in worker
subprocesses; these tests monkeypatch the heavy pieces (``load_class``,
``_run_one``, the ``stepcache`` module) and pin the wiring around them:
BOM failure accounting, the ``_incomplete`` completeness predicate, and
the annotation-generation branch's stale-output clearing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest

from hardware import buildlog
from hardware.assembly import cache as stepcache
from hardware.port.processes import cancel_on_interrupt
from tests.support.assertions import expect_type
from tests.support.buildlog import read_events
from tests.symlink_helpers import symlink_to

# The module under test imports the CAD stack at module level. Make test
# targets and CI install the cad dependency group; direct pytest runs may not.
pytest.importorskip("build123d", reason="CAD group not installed")

from hardware.assembly import build_procedures as bp
from tests.timing_helpers import WAIT_TIMEOUT

STEM = "frame_10_base"


# ── _build_stems: BOM failure accounting (worker mode) ────────────────────────


@pytest.fixture
def worker(monkeypatch):
    """_build_stems with the CAD-heavy pieces stubbed to instant successes."""
    monkeypatch.setattr(bp, "load_class", lambda stem: object)
    monkeypatch.setattr(
        bp,
        "_run_one",
        lambda cls, exploded, *, only_missing=False: (0.0, 0.0, 0.0),
    )


def test_bom_write_failure_is_recorded_so_the_build_returns_nonzero(
    worker, monkeypatch
):
    # A swallowed BOM failure would return 0 and let `make hw-release`
    # package output with BOM pages silently missing.
    def boom(stem, *, cumulative=False, want_delta=False):
        raise RuntimeError("disk full")

    monkeypatch.setattr(bp, "write_bom", boom)

    assert bp._build_stems([STEM], bom=True) == 1


def test_bom_write_success_keeps_the_build_green(worker, monkeypatch, tmp_path, capsys):

    monkeypatch.setattr(
        bp, "write_bom", lambda stem, *, cumulative=False, want_delta=False: None
    )

    with buildlog.session(tmp_path) as log:
        assert bp._build_stems([STEM], bom=True) == 0
    output = capsys.readouterr().out
    assert "Building assembly" not in output
    assert "Done in" not in output
    assert len(output.splitlines()) == 1
    records = read_events(log.path)
    assert next(r for r in records if r["event"] == "step_started")["level"] == "debug"
    finished = next(r for r in records if r["event"] == "step_finished")
    assert finished["status"] == "success"
    assert isinstance(finished["message"], str)
    assert isinstance(finished["duration_s"], (int, float))
    assert abs(float(finished["message"][:-1]) - finished["duration_s"]) < 0.051


def test_variant_exception_fails_worker(worker, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("invalid variant")

    monkeypatch.setattr(bp, "_run_one", fail)
    assert bp._build_stems([STEM]) == 1


def test_first_step_delta_bom_is_written(tmp_path, monkeypatch):
    from hardware.assembly import bom

    monkeypatch.setattr(bom, "BOM_DIR", tmp_path)
    monkeypatch.setattr(bom, "load_step", lambda name: None)
    monkeypatch.setattr(
        bom, "collect", lambda step: [bom.BomEntry("standard", ("Screw", "M3"), 2)]
    )
    monkeypatch.setattr(bom, "predecessor_module", lambda name: None)
    bom.write_bom(STEM, cumulative=False, want_delta=True)
    assert "Screw M3" in (tmp_path / f"{STEM}_delta.md").read_text(encoding="utf-8")


def use_worker_script(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    """Run a short Python script through the real worker process and log collector."""
    popen = subprocess.Popen
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *args, **kwargs: popen([sys.executable, "-u", "-c", script], **kwargs),
    )


def test_worker_timeout_returns_failure(tmp_path, monkeypatch):
    use_worker_script(monkeypatch, "from threading import Event; Event().wait()")
    monkeypatch.setattr(bp, "WORKER_TIMEOUT", 0.05)
    with buildlog.session(tmp_path, log_format="json") as log:
        assert bp._run_subprocess([STEM]) == 124

    records = read_events(log.path)
    timeout = next(r for r in records if r["event"] == "worker_timeout")
    assert timeout["timeout_s"] == 0.05
    assert records[-1]["event"] == "worker_exited"
    assert records[-1]["returncode"] == 124


@pytest.mark.parametrize("returncode", [130, -2, 0xC000013A])
def test_regression_interrupted_worker_finishes_as_cancelled(
    cache_pipeline, tmp_path, mocker, capsys, returncode
):
    from contextlib import nullcontext
    from io import StringIO

    child = SimpleNamespace(
        pid=123,
        stdout=StringIO(),
        returncode=returncode,
        wait=lambda **kwargs: returncode,
    )
    owner = SimpleNamespace(process=child, stop=mocker.Mock())
    mocker.patch.object(bp, "owned_process", return_value=nullcontext(owner))
    mocker.patch.object(bp, "OUTPUT_DIR", tmp_path)
    mocker.patch("hardware.build_lock.OUTPUT_DIR", tmp_path)

    result = bp.main(["--stems", STEM])

    assert result == 130
    assert "CANCELLED" in capsys.readouterr().out
    owner.stop.assert_called_once()


def test_external_output_path_is_safe_to_log(tmp_path, monkeypatch):
    monkeypatch.setattr(bp, "REPO_ROOT", tmp_path / "repo")
    assert bp._shown(tmp_path / "crash.log") == tmp_path / "crash.log"


@pytest.fixture
def stored_sources(cache_pipeline, tmp_path, monkeypatch) -> list[str]:
    """Record the steps the dispatcher accepts when workers produce no real files."""
    stored: list[str] = []
    monkeypatch.setattr(bp, "CRASH_LOG", tmp_path / "crash.log")
    monkeypatch.setattr(bp, "_incomplete", lambda stem, flags: [])
    monkeypatch.setattr(
        stepcache, "store_source", lambda stem, **kwargs: stored.append(stem)
    )
    monkeypatch.setattr(stepcache, "store_annotations", lambda stem, **kwargs: None)
    monkeypatch.setattr(stepcache, "verify_outputs", lambda *args, **kwargs: None)
    return stored


@pytest.mark.parametrize("verification_exit", [0, 1])
def test_crashed_batch_with_complete_files_still_requires_successful_verification(
    tmp_path, monkeypatch, stored_sources, verification_exit
):
    stems = [STEM, "frame_20_next"]
    calls = []

    def run(stems, bom_flags, *, only_missing=False):
        calls.append((stems, only_missing))
        return verification_exit if only_missing else -11

    monkeypatch.setattr(bp, "_batches", lambda size: [stems])
    monkeypatch.setattr(bp, "_run_subprocess", run)

    with buildlog.session(tmp_path, log_format="json") as log:
        assert bp._dispatch(2, use_cache=False) == verification_exit
    records = read_events(log.path)
    assert records[-1]["event"] == "build_summary"
    assert records[-1]["status"] == ("failed" if verification_exit else "success")
    assert records[-1]["failed_batches"] == verification_exit
    assert calls == [(stems, False), (stems, True)]
    assert stored_sources == ([] if verification_exit else stems)


def test_main_logs_failure_and_final_status(tmp_path, monkeypatch):
    def fail(args):
        raise ValueError("invalid input\nsecond line")

    monkeypatch.setattr(bp, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("hardware.build_lock.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(bp, "_execute", fail)
    assert bp.main(["--log-format", "json"]) == 1
    records = read_events(next((tmp_path / "logs").glob("*.jsonl")))
    assert records[-1]["event"] == "build_finished"
    assert records[-1]["status"] == "failed"
    assert records[-1]["exit_code"] == 1
    error = next(r for r in records if r["event"] == "error")
    assert "ValueError: invalid input" in expect_type(error["traceback"], str)


def test_worker_stream_keeps_native_output_out_of_json(tmp_path, monkeypatch, capsys):
    script = (
        "import sys\n"
        "from hardware import buildlog\n"
        "with buildlog.session(None, worker=True):\n"
        " buildlog.event('step_started', 'Building', stem='frame_10_base')\n"
        " print('native diagnostic', file=sys.stderr)\n"
        " buildlog.event('step_finished', 'Done', stem='frame_10_base', status='success')\n"
        " buildlog.event('worker_exited', 'Spurious exit', returncode=7)\n"
    )
    use_worker_script(monkeypatch, script)
    with buildlog.session(tmp_path, log_format="json") as log:
        assert bp._run_subprocess([STEM]) == 0
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["event"] for r in records] == [
        "step_started",
        "worker_output",
        "step_finished",
        "worker_output",
        "worker_exited",
    ]
    assert records[1]["message"] == "native diagnostic"
    assert "Spurious exit" in records[3]["message"]
    assert records[4]["returncode"] == 0
    assert all(r["run_id"] == log.run_id for r in records)
    assert all(r["worker_pid"] != os.getpid() for r in records)


def test_worker_collector_failure_records_exit_before_raising(tmp_path, monkeypatch):
    use_worker_script(
        monkeypatch, "from threading import Event; print('diagnostic'); Event().wait()"
    )

    def fail(*args, **kwargs):
        raise OSError("Cannot collect CAD output")

    monkeypatch.setattr(buildlog, "worker_line", fail)
    with (
        buildlog.session(tmp_path) as log,
        pytest.raises(OSError, match="Cannot collect CAD output"),
    ):
        bp._run_subprocess([STEM])
    events = read_events(log.path)
    assert events[-1]["event"] == "worker_exited"
    assert events[-1]["returncode"] == events[-1]["process_returncode"]
    assert events[-1]["process_returncode"] != 0


def test_worker_warnings_and_native_dumps_are_saved_per_run(
    tmp_path, monkeypatch, capsys
):
    script = (
        "import faulthandler, os, warnings\n"
        "assert faulthandler.is_enabled()\n"
        "warnings.warn('kernel diagnostic', RuntimeWarning)\n"
        "with open(os.environ['PHYSICLAW_HW_CRASH_LOG'], 'a') as dump:\n"
        " faulthandler.dump_traceback(file=dump)\n"
        "raise SystemExit(7)\n"
    )
    use_worker_script(monkeypatch, script)
    paths = []
    for _ in range(2):
        with buildlog.session(tmp_path) as log:
            assert bp._run_subprocess([STEM]) == 7
            assert bp._crash_log() == log.crash_path
        saved = read_events(log.path)
        assert any(
            "RuntimeWarning: kernel diagnostic" in expect_type(r["message"], str)
            for r in saved
        )
        exited = saved[-1]
        assert exited["returncode"] == 7
        assert exited["process_returncode"] == 7
        assert exited["crash_log"] == str(log.crash_path)
        paths.append(log.crash_path)
    assert paths[0] != paths[1]
    assert all('File "<string>"' in path.read_text(encoding="utf-8") for path in paths)
    assert capsys.readouterr().out == ""


def test_parallel_batches_are_bounded_and_awaited(stored_sources, monkeypatch):
    stems = [STEM, "frame_20_next", "frame_30_last", "frame_40_end"]
    barrier = Barrier(2, timeout=WAIT_TIMEOUT)
    lock = Lock()
    active = peak = 0
    completed = []

    def run(batch, flags, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        barrier.wait()
        with lock:
            active -= 1
            completed.extend(batch)
        return 0

    monkeypatch.setattr(bp, "_batches", lambda size: [[s] for s in stems])
    monkeypatch.setattr(bp, "_run_subprocess", run)

    assert bp._dispatch(1, use_cache=False, jobs=2) == 0
    assert sorted(completed) == stems
    assert sorted(stored_sources) == stems
    assert active == 0
    assert peak == 2


def test_cancelled_batch_caches_only_verified_successes_and_resumes_them(
    cache_pipeline, outputs, tmp_path, monkeypatch
):
    stems = [
        STEM,
        "frame_20_failed",
        "frame_30_unreported",
        "frame_40_restarted",
        "frame_50_partial",
    ]
    cache_pipeline.stems[:] = stems

    def interrupted(batch, flags):
        for stem in stems[:-1]:
            write_variants(outputs, stem)
        write_variants(outputs, stems[-1], ("exploded",))
        for stem, status in (
            (STEM, "success"),
            (stems[1], "failed"),
            (stems[3], "success"),
            (stems[4], "success"),
        ):
            buildlog.event("step_finished", "Finished", stem=stem, status=status)
        buildlog.event("step_started", "Restarting", level="debug", stem=stems[3])
        bp._CANCELLED.set()
        raise KeyboardInterrupt

    monkeypatch.setattr(bp, "_run_subprocess", interrupted)
    with buildlog.session(tmp_path) as first:
        with pytest.raises(KeyboardInterrupt), cancel_on_interrupt(bp._CANCELLED):
            bp._dispatch(5, use_cache=False)
    saved = read_events(first.path)
    assert [event["stem"] for event in saved if event["event"] == "cache_saved"] == [
        STEM
    ]
    assert stepcache.source_cached(STEM, want_bom=False)
    assert all(not stepcache.source_cached(stem, want_bom=False) for stem in stems[1:])

    rebuilt = []

    def resume(batch, flags):
        rebuilt.extend(batch)
        for stem in batch:
            write_variants(outputs, stem)
            buildlog.event("step_finished", "Finished", stem=stem, status="success")
        return 0

    monkeypatch.setattr(bp, "_run_subprocess", resume)
    with buildlog.session(tmp_path) as second:
        assert bp._dispatch(5) == 0
    saved = read_events(second.path)
    assert (
        next(event for event in saved if event["event"] == "cache_checked")["cached"]
        == 1
    )
    assert rebuilt == stems[1:]


# ── _incomplete: STEP/SVG variants + requested BOMs ───────────────────────────


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """A fake output tree that _missing_variants / _missing_boms resolve
    against, with the CAD-loading view-index lookup pinned to one camera."""
    dirs = SimpleNamespace(
        step=tmp_path / "step", svg=tmp_path / "svg", bom=tmp_path / "bom"
    )
    for d in vars(dirs).values():
        d.mkdir()
    monkeypatch.setattr(bp, "BOM_DIR", dirs.bom)
    monkeypatch.setattr(
        bp,
        "step_path_for",
        lambda stem, exploded: dirs.step / f"{stem}{suffix(exploded)}.step",
    )
    monkeypatch.setattr(
        bp,
        "svg_path_for",
        lambda stem, exploded, index=0: (
            dirs.svg / f"{stem}{suffix(exploded)}_cam{index}.svg"
        ),
    )
    monkeypatch.setattr(bp, "_view_indices", lambda stem, exploded: (0,))
    return dirs


@pytest.fixture
def cache_pipeline(outputs, tmp_path, monkeypatch):
    """Real cache store/restore and completeness checks with small generated files."""
    stems = [STEM]
    source_versions: dict[str, int] = {}
    annotation_versions: dict[str, int] = {}
    monkeypatch.setattr(bp, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("hardware.build_lock.OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(stepcache, "CACHE_DIR", tmp_path / "cache")
    for module in (bp, stepcache):
        monkeypatch.setattr(module, "STEP_DIR", outputs.step)
        monkeypatch.setattr(module, "SVG_DIR", outputs.svg)
        monkeypatch.setattr(module, "BOM_DIR", outputs.bom)
        monkeypatch.setattr(module, "ANNOTATION_DIR", tmp_path / "annotations")
        monkeypatch.setattr(module, "RENDER_WORK_DIR", tmp_path / "render")
        monkeypatch.setattr(module, "figure_names", lambda stem: set())
    monkeypatch.setattr(
        stepcache,
        "_source_inputs",
        lambda stem: {
            "hardware/parts/helper.py": f"{stem}:{source_versions.get(stem, 1)}"
        },
    )
    monkeypatch.setattr(
        stepcache,
        "_annotation_inputs",
        lambda: {"annotations": str(annotation_versions)},
    )
    monkeypatch.setattr(bp, "_batches", lambda size: [stems.copy()])

    def write(stem, flags=()):
        write_variants(outputs, stem)
        for flag, suffix in (("--bom", ""), ("--bom-delta", "_delta")):
            if flag in flags:
                (outputs.bom / f"{stem}{suffix}.md").write_text(
                    "fresh BOM", encoding="utf-8"
                )
        buildlog.event("step_finished", "Finished", stem=stem, status="success")

    return SimpleNamespace(
        stems=stems,
        sources=source_versions,
        annotations=annotation_versions,
        write=write,
    )


@pytest.fixture
def built_batches(cache_pipeline, monkeypatch):
    builds = []

    def run(batch, flags):
        builds.append(list(batch))
        for stem in batch:
            cache_pipeline.write(stem, flags)
        return 0

    monkeypatch.setattr(bp, "_run_subprocess", run)
    return builds


@pytest.mark.parametrize("use_cache", [True, False])
def test_empty_discovery_preserves_existing_build(
    cache_pipeline, outputs, tmp_path, monkeypatch, use_cache
):
    from hardware.assembly import discovery

    monkeypatch.setattr(bp, "_batches", discovery._batches)
    monkeypatch.setattr(discovery, "PROCEDURES_DIR", tmp_path / "procedures")
    write_variants(outputs)
    stepcache.store_source(STEM)

    with pytest.raises(RuntimeError, match="No assembly procedures"):
        bp._dispatch(1, use_cache=use_cache)

    assert stepcache.source_cached(STEM, want_bom=False)
    assert (outputs.step / f"{STEM}_assembled.step").read_bytes() == b"step"


@pytest.mark.parametrize(
    "flags", [(), ("--bom",), ("--bom-delta",), ("--bom", "--bom-delta")]
)
def test_forced_build_does_not_cache_unrequested_stale_boms(
    built_batches, outputs, tmp_path, flags
):
    for suffix in ("", "_delta"):
        (outputs.bom / f"{STEM}{suffix}.md").write_text("stale BOM", encoding="utf-8")
    with buildlog.session(tmp_path):
        assert bp._dispatch(1, flags, use_cache=False) == 0
    manifest = json.loads(
        (stepcache.CACHE_DIR / STEM / "source.key").read_text(encoding="utf-8")
    )["files"]
    assert (f"{STEM}.md" in manifest) == ("--bom" in flags)
    assert (f"{STEM}_delta.md" in manifest) == ("--bom-delta" in flags)
    for name in manifest:
        if name.endswith(".md"):
            assert (stepcache.CACHE_DIR / STEM / name).read_text(
                encoding="utf-8"
            ) == "fresh BOM"
    # A later request for both BOM kinds must rebuild if either was omitted.
    with buildlog.session(tmp_path):
        assert bp._dispatch(1, ("--bom", "--bom-delta")) == 0
    assert len(built_batches) == (1 if len(flags) == 2 else 2)


@pytest.mark.parametrize("flags", [(), ("--bom",), ("--bom-delta",)])
def test_cache_hit_restores_only_requested_boms(
    built_batches, outputs, tmp_path, flags
):
    with buildlog.session(tmp_path):
        assert bp._dispatch(1, ("--bom", "--bom-delta")) == 0
    with buildlog.session(tmp_path):
        assert bp._dispatch(1, flags) == 0
    assert len(built_batches) == 1
    assert (outputs.bom / f"{STEM}.md").exists() == ("--bom" in flags)
    assert (outputs.bom / f"{STEM}_delta.md").exists() == ("--bom-delta" in flags)


def test_rebuild_bypasses_existing_cache_and_next_build_restores_fresh_outputs(
    cache_pipeline, outputs, tmp_path, monkeypatch
):
    builds = []

    def run(batch, flags):
        builds.append(batch)
        for stem in batch:
            cache_pipeline.write(stem, flags)
            (outputs.step / f"{stem}_assembled.step").write_text(
                f"build {len(builds)}", encoding="utf-8"
            )
        return 0

    monkeypatch.setattr(bp, "_run_subprocess", run)
    with buildlog.session(tmp_path):
        assert bp._dispatch(5) == 0
    assert len(builds) == 1

    with monkeypatch.context() as forced:
        forced.setattr(
            stepcache,
            "source_cached",
            lambda *args, **kwargs: pytest.fail("rebuild must not read the CAD cache"),
        )
        with buildlog.session(tmp_path):
            assert bp._dispatch(5, use_cache=False) == 0
    assert len(builds) == 2

    target = outputs.step / f"{STEM}_assembled.step"
    target.unlink()
    with buildlog.session(tmp_path):
        assert bp._dispatch(5) == 0
    assert len(builds) == 2  # A normal build always reuses the valid entry.
    assert target.read_text(encoding="utf-8") == "build 2"


def test_cache_miss_reasons_are_only_in_saved_events(
    cache_pipeline, built_batches, tmp_path, capsys
):
    with buildlog.session(tmp_path):
        assert bp._dispatch(5) == 0
    capsys.readouterr()
    cache_pipeline.sources[STEM] = 2
    with buildlog.session(tmp_path) as log:
        assert bp._dispatch(5) == 0
    output = capsys.readouterr().out
    assert "Geometry cache miss" not in output
    assert "hardware/parts/helper.py" not in output
    records = read_events(log.path)
    miss = next(record for record in records if record["event"] == "cache_miss")
    assert miss["stem"] == STEM
    assert miss["layer"] == "geometry"
    assert miss["reasons"] == ["input changed: hardware/parts/helper.py"]

    with buildlog.session(tmp_path) as warm:
        assert bp._dispatch(5) == 0
    assert len(built_batches) == 2
    assert not any(event["event"] == "cache_miss" for event in read_events(warm.path))


@pytest.mark.parametrize("edited", ["sources", "annotations"])
@pytest.mark.parametrize("cancelled", [False, True])
def test_inputs_edited_during_build_are_not_cached_as_current(
    cache_pipeline, tmp_path, monkeypatch, edited, cancelled
):

    def run(batch, flags):
        cache_pipeline.write(STEM, flags)
        getattr(cache_pipeline, edited)[STEM] = 2
        if cancelled:
            bp._CANCELLED.set()
            raise KeyboardInterrupt
        return 0

    monkeypatch.setattr(bp, "_run_subprocess", run)
    with buildlog.session(tmp_path) as log:
        with (
            pytest.raises(KeyboardInterrupt if cancelled else RuntimeError),
            cancel_on_interrupt(bp._CANCELLED),
        ):
            bp._dispatch(1, use_cache=False)
    assert not stepcache.annotations_cached(STEM)
    assert stepcache.source_cached(STEM, want_bom=False) == (edited == "annotations")
    if cancelled:
        events = read_events(log.path)
        assert not any(event["event"] == "cache_saved" for event in events)
        assert any(
            event["event"] == "cache_store_failed"
            and "inputs changed" in expect_type(event["message"], str)
            for event in events
        )


@pytest.mark.parametrize("edited", ["sources", "annotations"])
def test_edit_to_restored_step_prevents_success_of_mixed_build(
    cache_pipeline, built_batches, tmp_path, monkeypatch, edited
):
    cache_pipeline.write(STEM)
    stepcache.store_source(STEM)
    stepcache.store_annotations(STEM)
    pending = "frame_20_pending"
    cache_pipeline.stems.append(pending)

    store = stepcache.store_annotations

    def edit_after_store(stem, **kwargs):
        store(stem, **kwargs)
        getattr(cache_pipeline, edited)[STEM] = 2

    monkeypatch.setattr(stepcache, "store_annotations", edit_after_store)
    with (
        buildlog.session(tmp_path),
        pytest.raises(RuntimeError, match="inputs changed during the run"),
    ):
        bp._dispatch(1)
    assert built_batches == [[pending]]


def test_full_build_detects_a_procedure_added_during_the_run(
    cache_pipeline, monkeypatch
):
    def run(batch, flags):
        cache_pipeline.write(STEM, flags)
        cache_pipeline.stems.append("frame_20_new")
        return 0

    monkeypatch.setattr(bp, "_run_subprocess", run)
    with pytest.raises(RuntimeError, match="Procedures changed"):
        bp._dispatch(1)


def test_mixed_build_detects_damage_to_a_restored_file(
    cache_pipeline, outputs, monkeypatch
):
    cache_pipeline.write(STEM)
    stepcache.store_source(STEM)
    stepcache.store_annotations(STEM)
    cache_pipeline.stems.append("frame_20_new")

    def run(batch, flags):
        cache_pipeline.write("frame_20_new", flags)
        (outputs.step / f"{STEM}_assembled.step").write_bytes(b"bad!")
        return 0

    monkeypatch.setattr(bp, "_run_subprocess", run)
    with pytest.raises(RuntimeError, match="invalid restored output"):
        bp._dispatch(1)


def suffix(exploded: bool) -> str:
    return "_exploded" if exploded else "_assembled"


def write_variants(outputs, stem=STEM, variants=("exploded", "assembled")) -> None:
    """Write the selected files without emitting a worker success event."""
    for variant in variants:
        (outputs.step / f"{stem}_{variant}.step").write_bytes(b"step")
        (outputs.svg / f"{stem}_{variant}_cam0.svg").write_bytes(b"svg")


def test_incomplete_flags_a_missing_requested_bom(outputs):
    # STEP + SVG landed but the BOM never did (a write_bom-phase SIGSEGV):
    # the stem still owes its BOM, so the retry machinery must see it.
    write_variants(outputs)

    assert bp._incomplete(STEM, ("--bom",)) == ["bom"]


def test_incomplete_without_a_bom_request_ignores_the_absent_bom(outputs):
    write_variants(outputs)

    assert bp._incomplete(STEM, ()) == []


def test_incomplete_with_every_output_present_is_empty(outputs):
    write_variants(outputs)
    (outputs.bom / f"{STEM}.md").write_text("| bom |", encoding="utf-8")

    assert bp._incomplete(STEM, ("--bom",)) == []


def test_incomplete_flags_a_missing_delta_bom(outputs):
    write_variants(outputs)
    (outputs.bom / f"{STEM}.md").write_text("| bom |", encoding="utf-8")

    assert bp._incomplete(STEM, ("--bom", "--bom-delta")) == ["bom"]


def test_incomplete_still_reports_a_missing_variant(outputs):
    write_variants(outputs)
    (outputs.bom / f"{STEM}.md").write_text("| bom |", encoding="utf-8")
    (outputs.step / f"{STEM}_exploded.step").unlink()

    assert bp._incomplete(STEM, ("--bom",)) == ["exploded"]


@pytest.mark.parametrize("damage", ["empty", "directory", "symlink"])
def test_recovery_requires_nonempty_regular_files(
    cache_pipeline, outputs, tmp_path, monkeypatch, damage
):
    write_variants(outputs)
    name = f"{STEM}_assembled_cam0_annotated_mount.svg"
    monkeypatch.setattr(bp, "figure_names", lambda stem: {name})
    stepcache.ANNOTATION_DIR.mkdir()
    external = tmp_path / "external"
    external.write_bytes(b"elsewhere")
    for path in (
        outputs.step / f"{STEM}_assembled.step",
        outputs.svg / f"{STEM}_exploded_cam0.svg",
        outputs.bom / f"{STEM}_delta.md",
        stepcache.ANNOTATION_DIR / name.replace(".svg", ".paths.svg"),
    ):
        path.unlink(missing_ok=True)
        if damage == "empty":
            path.touch()
        elif damage == "directory":
            path.mkdir()
        else:
            symlink_to(path, external)
    (outputs.svg / name).write_bytes(b"figure")

    assert bp._incomplete(STEM, ("--bom-delta",)) == [
        "exploded",
        "assembled",
        "bom",
        f"{name} annotations",
    ]


@pytest.mark.parametrize("empty_step", [True, False])
def test_recovery_rebuilds_only_damaged_sources(outputs, mocker, empty_step):
    write_variants(outputs)
    step = outputs.step / f"{STEM}_assembled.step"
    svg = outputs.svg / f"{STEM}_assembled_cam0.svg"
    (step if empty_step else svg).write_bytes(b"")
    model = mocker.Mock(view_indices=[0])
    model.output_path.return_value = step
    model.svg_path.return_value = svg
    mocker.patch("hardware.assembly.annotation.generator.generate")

    bp._run_one(mocker.Mock(return_value=model), False, only_missing=True)

    assert model.export.called == empty_step
    if empty_step:
        model.render.assert_not_called()
    else:
        model.render.assert_called_once_with(only_missing=True)


def test_interrupted_repair_invalidates_only_figures_of_missing_views(
    cache_pipeline, outputs, mocker
):
    from hardware.assembly.annotation.specs import Figure

    write_variants(outputs)
    intact = Figure(view=f"{STEM}_assembled_cam0", name="intact")
    missing = Figure(view=f"{STEM}_assembled_cam1", name="repair")
    figures = {f.filename: f for f in (intact, missing)}
    for name in figures:
        (outputs.svg / name).write_bytes(b"previous")
    mocker.patch.object(bp, "figures_for", return_value=figures)
    model = mocker.Mock(view_indices=[0, 1])
    model._module_stem.return_value = STEM
    model.output_path.return_value = outputs.step / f"{STEM}_assembled.step"
    model.svg_path.side_effect = [
        outputs.svg / f"{f.view}.svg" for f in (intact, missing)
    ]
    model.render.side_effect = KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        bp._run_one(mocker.Mock(return_value=model), False, only_missing=True)

    assert (outputs.svg / intact.filename).read_bytes() == b"previous"
    assert not (outputs.svg / missing.filename).exists()


@pytest.mark.parametrize(
    ("worker_exit", "has_delta", "expected"),
    [(0, False, 1), (0, True, 0), (7, False, 7)],
)
def test_explicit_recovery_verifies_requested_outputs_after_worker_exit(
    cache_pipeline, outputs, monkeypatch, worker_exit, has_delta, expected
):
    write_variants(outputs)
    if has_delta:
        (outputs.bom / f"{STEM}_delta.md").write_bytes(b"delta")

    def run(batch, flags, *, only_missing):
        assert only_missing and batch == [STEM] and "--bom-delta" in flags
        return worker_exit

    monkeypatch.setattr(bp, "_run_subprocess", run)
    assert bp.main(["--stems", STEM, "--only-missing", "--bom-delta"]) == expected


@pytest.mark.parametrize(
    "directory", ["STEP_DIR", "SVG_DIR", "BOM_DIR", "ANNOTATION_DIR"]
)
@pytest.mark.parametrize("args", [["--no-cache"], ["--only-missing", "--stems", STEM]])
def test_linked_output_is_rejected_before_cleanup_or_recovery(
    cache_pipeline, tmp_path, monkeypatch, directory, args
):
    monkeypatch.setattr(
        bp, "_run_subprocess", lambda *a, **kw: pytest.fail("worker started")
    )
    external = tmp_path / "external"
    external.mkdir()
    linked = getattr(bp, directory)
    if linked.exists():
        linked.rmdir()
    symlink_to(linked, external, target_is_directory=True)
    marker = external / "previous.tmp"
    marker.write_bytes(b"external")
    stepcache.RENDER_WORK_DIR.mkdir()
    checkpoint = stepcache.RENDER_WORK_DIR / "previous"
    checkpoint.write_bytes(b"checkpoint")

    assert bp.main(args) == 1
    assert marker.read_bytes() == b"external"
    assert checkpoint.read_bytes() == b"checkpoint"


# ── _dispatch: the cached-geometry annotation-generation branch ────────────────────────


def test_annotation_branch_clears_stale_outputs_before_regenerating(
    tmp_path, monkeypatch
):
    # A removed figure declaration leaves its old SVG on disk; clear_outputs
    # must remove it before restoring source and regenerating annotations.
    events: list[tuple[str, str]] = []

    def record(name):
        return lambda stem, **kwargs: events.append((name, stem))

    fake_cache = SimpleNamespace(
        CACHE_DIR=tmp_path / "hardware" / "output" / ".cache",
        prune=lambda stems: 0,
        source_key=lambda stem: f"source:{stem}",
        annotation_key=lambda: "annotations",
        source_cached=lambda stem, **kwargs: True,
        annotations_cached=lambda stem, **kwargs: False,
        restore_source=record("restore_source"),
        restore_annotations=record("restore_annotations"),
        store_annotations=record("store_annotations"),
        clear_outputs=record("clear_outputs"),
        store_source=record("store_source"),
        verify_outputs=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(bp, "stepcache", fake_cache)
    monkeypatch.setattr(bp, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(bp, "CRASH_LOG", tmp_path / "crash.log")
    monkeypatch.setattr(bp, "STEP_DIR", tmp_path / "step")
    monkeypatch.setattr(bp, "SVG_DIR", tmp_path / "svg")
    monkeypatch.setattr(bp, "_batches", lambda batch_size: [[STEM]])
    monkeypatch.setattr(bp, "_incomplete", lambda stem, bom_flags: [])
    monkeypatch.setattr(bp, "_view_indices", lambda stem, exploded: (0,))
    monkeypatch.setattr(
        bp,
        "_generate_annotations_for",
        lambda stem, exploded: events.append(("annotate", stem)),
    )

    rc = bp._dispatch(1, (), use_cache=True)

    assert rc == 0
    assert [name for name, _ in events] == [
        "clear_outputs",  # stale annotation outputs removed before generation
        "restore_source",
        "annotate",  # … which regenerates both variants …
        "annotate",
        "store_annotations",  # … and only then is the fresh layer stored.
    ]


@pytest.mark.parametrize("force", [False, True])
def test_selected_build_reuses_cache_and_preserves_other_stems(
    cache_pipeline, outputs, tmp_path, built_batches, force
):
    other = "frame_20_other"
    cache_pipeline.stems.append(other)
    with buildlog.session(tmp_path):
        assert bp._dispatch(5) == 0
    other_key = stepcache.CACHE_DIR / other / "source.key"
    saved = other_key.read_bytes()
    target = outputs.step / f"{STEM}_assembled.step"
    target.unlink()
    with buildlog.session(tmp_path):
        assert bp._dispatch(5, selected_stems=[STEM, STEM], use_cache=not force) == 0
    assert built_batches == ([[STEM, other], [STEM]] if force else [[STEM, other]])
    assert target.is_file()
    assert (outputs.step / f"{other}_assembled.step").is_file()
    assert other_key.read_bytes() == saved


def test_full_rebuild_recovers_owned_directories_without_deleting_other_directories(
    built_batches, outputs, tmp_path
):
    target = outputs.step / f"{STEM}_assembled.step"
    unrelated = outputs.svg / "unrelated.svg"
    target.mkdir()
    unrelated.mkdir()

    with buildlog.session(tmp_path):
        assert bp._dispatch(5, use_cache=False) == 0
    assert target.is_file()
    assert unrelated.is_dir()


def test_selected_rebuild_removes_obsolete_views_boms_and_checkpoints(
    cache_pipeline, outputs, tmp_path, monkeypatch
):
    obsolete = outputs.svg / f"{STEM}_assembled_cam99.svg"
    old_bom = outputs.bom / f"{STEM}.md"
    checkpoint = tmp_path / "render" / f"{STEM}_assembled"
    obsolete.write_text("old view", encoding="utf-8")
    old_bom.write_text("old parts", encoding="utf-8")
    checkpoint.mkdir(parents=True)

    def run(batch, flags):
        assert not obsolete.exists()
        assert not old_bom.exists()
        assert not checkpoint.exists()
        cache_pipeline.write(STEM, flags)
        return 0

    monkeypatch.setattr(bp, "_run_subprocess", run)
    with buildlog.session(tmp_path):
        assert bp._dispatch(5, selected_stems=[STEM]) == 0
    assert not obsolete.exists()
    assert stepcache.source_cached(STEM, want_bom=False)


def test_unknown_selected_stem_fails_before_removing_outputs(
    cache_pipeline, outputs, tmp_path
):
    cache_pipeline.write(STEM)
    target = outputs.step / f"{STEM}_assembled.step"
    with (
        buildlog.session(tmp_path),
        pytest.raises(ValueError, match="Unknown procedure"),
    ):
        bp._dispatch(5, selected_stems=["typo"], use_cache=False)
    assert target.is_file()


def test_single_step_cli_uses_cache_and_force_refreshes_it(built_batches):
    assert bp.main(["--stems", STEM]) == 0
    assert bp.main(["--stems", STEM]) == 0
    assert built_batches == [[STEM]]
    assert bp.main(["--stems", STEM, "--no-cache"]) == 0
    assert built_batches == [[STEM], [STEM]]
