"""Tests for `physiclaw.core.hardware.frame_reader` — the frame pump +
self-healing supervisor, exercised with scripted callables (no threads
except where the thread itself is under test, no cv2)."""

from __future__ import annotations

import _thread
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from physiclaw.core.hardware import frame_reader as fr_mod
from physiclaw.core.hardware.frame_reader import FrameReader
from tests.support.assertions import present
from tests.timing_helpers import WAIT_TIMEOUT

FRAME_TIME = 100.0


@pytest.fixture(autouse=True)
def fixed_frame_clock(monkeypatch):
    monkeypatch.setattr(
        fr_mod,
        "time",
        SimpleNamespace(monotonic=lambda: FRAME_TIME, time=lambda: 1100.0),
    )


def _frame(h: int = 4, w: int = 4) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _reader(reads=None, reopen=None, raise_on_read: bool = False) -> FrameReader:
    """A FrameReader over a scripted read_frame; exhausted → (False, None)."""
    queue = list(reads or [])

    def read_frame():
        if raise_on_read:
            raise RuntimeError("hardware error")
        return queue.pop(0) if queue else (False, None)

    def _reopen():
        if reopen is not None:
            reopen()

    r = FrameReader(read_frame, _reopen, label="test-cam")
    return r


def _run_one_tick(r: FrameReader, mocker) -> None:
    """Drive one loop iteration: the backoff wait stops the loop."""
    r._stopped.clear()
    mocker.patch.object(r._stopped, "wait", side_effect=lambda t: r._stopped.set())
    r._loop()


def test_read_failure_burst_warns_once_and_reports_recovery(mocker, caplog):
    clock = {"now": 100.0}
    mocker.patch.object(
        fr_mod,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock["now"], time=lambda: clock["now"] + 1000
        ),
    )
    r = _reader(raise_on_read=True)
    r._frame_time = clock["now"]

    with caplog.at_level(logging.INFO, logger=fr_mod.__name__):
        for _ in range(4):
            _run_one_tick(r, mocker)
            clock["now"] += 1
        clock["now"] += 6
        r.publish(_frame())
        r.publish(_frame())
        # A later outage is a new event and must still be reported.
        _run_one_tick(r, mocker)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    recoveries = [r for r in caplog.records if "frames restored" in r.getMessage()]
    assert len(warnings) == 2
    assert all("hardware error" in r.getMessage() for r in warnings)
    assert len(recoveries) == 1
    assert "10.0s" in recoveries[0].getMessage()


def test_changed_read_error_is_reported_during_an_existing_empty_frame_outage(
    mocker, caplog
):
    mocker.patch.object(
        fr_mod,
        "time",
        SimpleNamespace(monotonic=lambda: FRAME_TIME, time=lambda: 1100.0),
    )
    reader = FrameReader(
        mocker.Mock(
            side_effect=[
                (False, None),
                RuntimeError("read timeout"),
                RuntimeError("read timeout"),
                OSError("device removed"),
                OSError("device removed"),
            ]
        ),
        mocker.Mock(),
    )
    reader._frame_time = 100.0
    with caplog.at_level(logging.DEBUG, logger=fr_mod.__name__):
        for _ in range(5):
            _run_one_tick(reader, mocker)
    records = [
        r for r in caplog.records if getattr(r, "event", "") == "camera.read_failed"
    ]
    assert [r.levelno for r in records] == [
        logging.WARNING,
        logging.DEBUG,
        logging.WARNING,
        logging.DEBUG,
    ]
    assert "read timeout" in records[0].getMessage()
    assert "device removed" in records[2].getMessage()
    assert all(r.exc_info for r in records)


def test_brief_read_error_reports_recovery_without_claiming_a_reconnect(mocker, caplog):
    r = _reader(raise_on_read=True)
    r._frame_time = FRAME_TIME

    with caplog.at_level(logging.INFO, logger=fr_mod.__name__):
        _run_one_tick(r, mocker)
        r.publish(_frame())

    assert len(caplog.records) == 2
    assert "read raised" in caplog.records[0].getMessage()
    assert "frames restored" in caplog.records[1].getMessage()
    assert "reconnect" not in caplog.records[1].getMessage()


# ---------- publish / consume ----------


def test_publish_and_fresh_frame_roundtrip() -> None:
    r = _reader()
    f = _frame()

    r.publish(f)

    assert present(r.fresh_frame()).frame is f


def test_fresh_frame_returns_none_when_nothing_published(mocker) -> None:
    r = _reader()
    mocker.patch.object(FrameReader, "FRAME_WAIT_SECONDS", 0.01)

    assert r.fresh_frame() is None


def test_returned_frame_keeps_its_time_after_another_publish(mocker) -> None:
    reader = _reader()
    wall = mocker.patch(
        "physiclaw.core.hardware.frame_reader.time.time", return_value=1000.0
    )
    first, second = _frame(), _frame()
    reader.publish(first)
    sample = reader.fresh_frame()
    wall.return_value = 1001.0
    reader.publish(second)

    assert sample is not None
    assert sample.frame is first
    assert sample.published_at == 1000.0
    latest = reader.fresh_frame()
    assert latest is not None
    assert latest.frame is second
    assert latest.published_at == 1001.0


def test_fresh_frame_rejects_stale_capture_and_recovers(mocker) -> None:
    clock = {"now": 100.0}
    mocker.patch.object(
        fr_mod,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock["now"], time=lambda: clock["now"] + 1000
        ),
    )
    reader = _reader()
    reader.FRAME_WAIT_SECONDS = 0
    reader.publish(_frame())

    clock["now"] += reader.FRESH_MAX_AGE_SECONDS
    assert reader.fresh_frame() is None

    recovered = _frame()
    reader.publish(recovered)
    assert present(reader.fresh_frame()).frame is recovered


def test_reopen_cannot_make_cached_capture_fresh_or_healthy(mocker) -> None:
    reader = _reader()
    reader.FRAME_WAIT_SECONDS = 0
    mocker.patch.object(reader._thread, "is_alive", return_value=True)
    reader.publish(_frame())
    assert reader.healthy()

    reader.note_reopened()

    assert reader.fresh_frame() is None
    assert not reader.healthy()

    recovered = _frame()
    reader.publish(recovered)
    assert present(reader.fresh_frame()).frame is recovered
    assert reader.healthy()


def test_wait_frames_counts_new_publishes(mocker) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tests.timing_helpers import WAIT_TIMEOUT

    r = _reader()
    waiting = threading.Event()
    original_wait = r._cond.wait

    def wait(timeout):
        # Condition.wait releases the lock after the target sequence is set.
        waiting.set()
        return original_wait(timeout)

    mocker.patch.object(r._cond, "wait", side_effect=wait)

    def publish(n: int) -> None:
        assert waiting.wait(WAIT_TIMEOUT)
        for _ in range(n):
            r.publish(_frame())

    with ThreadPoolExecutor(max_workers=1) as pool:
        publisher = pool.submit(publish, 3)
        try:
            assert r.wait_frames(3, timeout=WAIT_TIMEOUT) is True
        finally:
            waiting.set()
        publisher.result(timeout=WAIT_TIMEOUT)


def test_wait_frames_times_out_without_publisher() -> None:
    r = _reader()

    assert r.wait_frames(1, timeout=0.05) is False


def test_stop_wakes_waiters_and_disallows_cached_frames(mocker):
    from concurrent.futures import ThreadPoolExecutor

    reader = _reader()
    reader.publish(_frame())
    assert reader.fresh_frame() is not None
    waiting = threading.Event()
    original_wait = reader._cond.wait

    def wait(timeout):
        waiting.set()
        return original_wait(timeout)

    mocker.patch.object(reader._cond, "wait", side_effect=wait)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(reader.wait_frames, 1, WAIT_TIMEOUT * 2)
        assert waiting.wait(WAIT_TIMEOUT)
        reader.stop()
        assert not waiter.result(timeout=WAIT_TIMEOUT)
    assert reader.fresh_frame() is None


# ---------- the loop ----------


def test_loop_publishes_good_frame(mocker) -> None:
    f = _frame()
    r = _reader(reads=[(True, f)])
    # Second tick has no frame → backoff wait stops the loop.
    _run_one_tick(r, mocker)

    assert r._frame is f
    assert r._frame_seq == 1


def test_loop_survives_read_exception(mocker) -> None:
    r = _reader(raise_on_read=True)

    _run_one_tick(r, mocker)  # must exit cleanly, not raise

    assert r._stopped.is_set()


def test_loop_reopens_after_stale(mocker) -> None:
    reopen = mocker.Mock()
    r = _reader(reopen=reopen)  # every read fails
    r._frame_time = 0.0  # very old → stale branch fires

    _run_one_tick(r, mocker)

    reopen.assert_called_once_with()


def test_loop_fatal_after_long_drought(mocker) -> None:
    r = _reader()
    r._first_fail_time = FRAME_TIME - FrameReader.FATAL_AFTER_SECONDS - 1
    interrupt_spy = mocker.patch.object(_thread, "interrupt_main")
    r._stopped.clear()

    r._loop()

    interrupt_spy.assert_called_once_with()


def test_loop_good_frame_resets_fail_clock() -> None:
    calls = {"n": 0}

    def read_frame():
        calls["n"] += 1
        if calls["n"] >= 2:
            r._stopped.set()
        return (True, _frame())

    r = FrameReader(read_frame, lambda: None, label="test-cam")
    r._first_fail_time = FRAME_TIME - 30
    r._stopped.clear()

    r._loop()

    assert r._first_fail_time is None


# ---------- lifecycle / health ----------


def _endless_reader() -> FrameReader:
    """A reader whose pump always has a good frame (no exhaustion race)."""
    return FrameReader(lambda: (True, _frame()), lambda: None, label="test-cam")


def test_start_stop_lifecycle() -> None:
    r = _endless_reader()

    r.start()
    try:
        assert r.wait_frames(1, timeout=WAIT_TIMEOUT)
        assert r.alive
    finally:
        r.stop()

    assert not r.alive


def test_healthy_requires_running_thread_and_recent_frame() -> None:
    r = _endless_reader()
    assert not r.healthy()  # not started

    r.start()
    try:
        assert r.wait_frames(1, timeout=WAIT_TIMEOUT)
        assert r.healthy()
    finally:
        r.stop()
    assert not r.healthy()


def test_note_reopened_resets_stale_clock() -> None:
    r = _reader()
    r._frame_time = 0.0

    r.note_reopened()

    assert r._frame_time == 100.0


@pytest.mark.parametrize("raise_on_read", [False, True], ids=["empty", "exception"])
def test_loop_backs_off_on_fail_path(mocker, raise_on_read) -> None:
    # Check the requested backoff without depending on the OS timer resolution.
    r = _reader(raise_on_read=raise_on_read)
    r.READER_BACKOFF_SECONDS = 0.05
    r._frame_time = FRAME_TIME  # not stale → no reopen

    reads = 0
    original_read = r._read_frame

    def read_frame():
        nonlocal reads
        reads += 1
        # Stop independently of wait(), so missing backoff fails without hanging.
        if reads == 3:
            r._stopped.set()
        return original_read()

    r._read_frame = read_frame
    wait = mocker.patch.object(r._stopped, "wait", return_value=False)
    r._loop()

    assert wait.call_args_list == [mocker.call(r.READER_BACKOFF_SECONDS)] * 2


@pytest.mark.parametrize("outcome", ["frame", "failure", "exception"])
@pytest.mark.parametrize("elapsed", [10.0, 70.0])
def test_regression_stop_discards_inflight_read(mocker, outcome, elapsed) -> None:
    from tests.timing_helpers import WAIT_TIMEOUT

    blocked, release = threading.Event(), threading.Event()
    clock = {"now": 100.0}
    mocker.patch.object(
        fr_mod,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock["now"], time=lambda: clock["now"] + 1000
        ),
    )
    reopen = mocker.Mock()
    interrupt = mocker.patch.object(_thread, "interrupt_main")
    calls = 0
    seed, late = _frame(), _frame()

    def read():
        nonlocal calls
        calls += 1
        if calls == 1:
            return False, None  # Start a drought before the blocking read.
        blocked.set()
        assert release.wait(WAIT_TIMEOUT)
        if outcome == "exception":
            raise OSError("disconnected")
        return (True, late) if outcome == "frame" else (False, None)

    reader = FrameReader(read, reopen)
    reader.READER_BACKOFF_SECONDS = 0
    reader.JOIN_TIMEOUT_SECONDS = 0
    reader.publish(seed)
    reader.start()
    try:
        assert blocked.wait(WAIT_TIMEOUT)
        reader.stop()
        clock["now"] += elapsed
    finally:
        release.set()
        reader.JOIN_TIMEOUT_SECONDS = WAIT_TIMEOUT
        reader.stop()

    assert not reader._thread.is_alive()
    reader.FRAME_WAIT_SECONDS = 0
    assert reader._frame is seed
    assert reader.fresh_frame() is None
    reopen.assert_not_called()
    interrupt.assert_not_called()
