"""Publish the latest camera frame from a background thread.

Repeated failed reads trigger a reconnect. If reads keep failing past the
deadline, the reader interrupts the main thread. A blocked camera read
must return before the reader can check that deadline.
"""

from __future__ import annotations

import _thread
import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import numpy as np


class PublishedFrame(NamedTuple):
    """Pixels and their host publication time, bound under the reader lock.

    This Unix timestamp is not the camera sensor's exposure timestamp.
    """

    frame: np.ndarray
    published_at: float


log = logging.getLogger(__name__)


class FrameReader:
    """Publish frames from one capture stream and attempt recovery when reads stall."""

    # If the reader gets no frame for this long, ask the owner to
    # close+reopen the stream. Recovers from real disconnects.
    STALE_RECONNECT_SECONDS = 5.0

    # Interrupt the main thread after a prolonged loss of frames so shutdown handlers can run.
    FATAL_AFTER_SECONDS = 60.0

    # Default wait when the latest frame is missing or stale.
    FRAME_WAIT_SECONDS = 2.0

    # A frame older than this is treated as "not yet fresh" by
    # fresh_frame() — it'll wait for the loop to publish a newer one.
    FRESH_MAX_AGE_SECONDS = 1.0

    # Backoff after a failed read or reconnect, so a permanently broken
    # stream doesn't spin-loop the reader thread.
    READER_BACKOFF_SECONDS = 0.5

    # stop(): how long to wait for the thread. A reader wedged inside a
    # blocking native read can't be joined; the owner handles the
    # consequences (see Camera.close's lock-timeout leak).
    JOIN_TIMEOUT_SECONDS = 3.0

    def __init__(
        self,
        read_frame: Callable[[], tuple[bool, np.ndarray | None]],
        reopen: Callable[[], object],
        *,
        label: str = "camera",
    ) -> None:
        """Supply a reader returning (ok, frame) and a callback that reopens the stream."""
        self._read_frame = read_frame
        self._reopen = reopen
        self._label = label
        self._frame: np.ndarray | None = None
        self._frame_time = 0.0
        self._published_at = 0.0
        # Count publications so exposure tuning can wait for new frames at any frame rate.
        self._frame_seq = 0
        # Separate from _frame_time because a reopen resets _frame_time —
        # which would otherwise postpone the FATAL_AFTER_SECONDS check
        # indefinitely. _first_fail_time resets only on a real good frame.
        self._first_fail_time: float | None = None
        self._reconnect_attempts = 0
        self._read_failure: str | None = None
        self._cond = threading.Condition()
        self._stopped = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name=f"{label}-reader", daemon=True
        )

    # ─── Lifecycle ──────────────────────────────────────────────

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopped.set()
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=self.JOIN_TIMEOUT_SECONDS)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def healthy(self) -> bool:
        """Return whether the reader is running with a recent frame and no current read failure."""
        with self._cond:
            age = time.monotonic() - self._frame_time
            return (
                self._thread.is_alive()
                and not self._stopped.is_set()
                and self._first_fail_time is None
                and self._frame is not None
                and age < self.STALE_RECONNECT_SECONDS
            )

    # ─── Publish / consume ──────────────────────────────────────

    def publish(self, frame: np.ndarray) -> None:
        """Publish a frame — the loop's good path, and the owner's warmup
        seed before the thread starts."""
        with self._cond:
            failed_at = self._first_fail_time
            self._frame = frame
            self._first_fail_time = None
            self._frame_time = time.monotonic()
            self._published_at = time.time()
            self._frame_seq += 1
            self._cond.notify_all()
            attempts, self._reconnect_attempts = self._reconnect_attempts, 0
            warned = self._read_failure is not None
            self._read_failure = None
        if failed_at is not None:
            elapsed = time.monotonic() - failed_at
            if warned or attempts or elapsed >= self.STALE_RECONNECT_SECONDS:
                log.info(
                    "%s: frames restored after %.1fs%s",
                    self._label,
                    elapsed,
                    f" (reconnects={attempts})" if attempts else "",
                    extra={
                        "event": "camera.frames_restored",
                        "console": True,
                        "console_message": "Camera connection restored",
                        "device_id": self._label,
                        "duration_ms": round(elapsed * 1000),
                        "attempt": attempts,
                    },
                )

    def note_reopened(self) -> None:
        """Discard the old frame and restart the reconnect timer after reopening the stream."""
        with self._cond:
            self._frame = None
            self._frame_time = time.monotonic()

    def wait_frames(self, n: int, timeout: float = 5.0) -> bool:
        """Wait for ``n`` frames published after this call. Return False on timeout or shutdown.

        Exposure tuning uses this to let new camera settings take effect.
        """
        with self._cond:
            target = self._frame_seq + n
            reached = self._cond.wait_for(
                lambda: self._stopped.is_set() or self._frame_seq >= target,
                timeout=timeout,
            )
            return reached and not self._stopped.is_set()

    def fresh_frame(
        self, *, next_timeout: float | None = None, previous_at: float | None = None
    ) -> PublishedFrame | None:
        """Return a fresh frame or None on timeout or shutdown.

        ``previous_at`` excludes one publication by timestamp. ``next_timeout``
        requires a frame published after this call and limits the wait in seconds.
        """
        timeout = self.FRAME_WAIT_SECONDS if next_timeout is None else next_timeout
        with self._cond:
            target = self._frame_seq + (1 if next_timeout is not None else 0)

            def ready() -> bool:
                return self._stopped.is_set() or (
                    self._frame_seq >= target
                    and self._frame is not None
                    and self._published_at != previous_at
                    and time.monotonic() - self._frame_time < self.FRESH_MAX_AGE_SECONDS
                )

            if (
                not self._cond.wait_for(ready, timeout=timeout)
                or self._stopped.is_set()
            ):
                return None
            assert self._frame is not None  # ready() holds under the same lock.
            return PublishedFrame(self._frame, self._published_at)

    # ─── The loop ───────────────────────────────────────────────

    def _loop(self) -> None:
        """Read and publish frames until stopped, retrying when the stream stops delivering images."""
        while not self._stopped.is_set():
            try:
                ok, frame = self._read_frame()
            except Exception as e:
                signature = f"{type(e).__name__}: {e}"
                if not self._stopped.is_set():
                    level = (
                        logging.WARNING
                        if signature != self._read_failure
                        else logging.DEBUG
                    )
                    self._read_failure = signature
                    log.log(
                        level,
                        "%s: read raised %r — retrying automatically; check camera USB and power",
                        self._label,
                        e,
                        exc_info=True,
                        extra={
                            "console_traceback": False,
                            "event": "camera.read_failed",
                            "console_message": "Camera read failed — retrying; check camera USB and power",
                            "device_id": self._label,
                        },
                    )
                ok, frame = False, None

            # stop() can time out while the native read remains blocked.
            # Its eventual result must not publish, reconnect, or interrupt
            # the process after the owner has already begun closing.
            if self._stopped.is_set():
                return

            now = time.monotonic()

            if ok and frame is not None:
                self.publish(frame)
                continue

            if self._first_fail_time is None:
                self._first_fail_time = now
            fail_duration = now - self._first_fail_time
            if fail_duration >= self.FATAL_AFTER_SECONDS:
                log.error(
                    f"{self._label}: no frames for {fail_duration:.0f}s "
                    "— giving up and exiting process "
                    "(display sleep / bus suspend / hardware gone). "
                    "Wake the computer, check camera USB and power, then restart PhysiClaw.",
                    extra={
                        "event": "camera.unavailable",
                        "console_message": f"Camera unavailable for {fail_duration:.0f}s — stopping. Wake the computer, check USB and power, then restart PhysiClaw.",
                        "device_id": self._label,
                        "duration_ms": round(fail_duration * 1000),
                    },
                )
                _thread.interrupt_main()
                return

            with self._cond:
                stale = now - self._frame_time
            if stale > self.STALE_RECONNECT_SECONDS:
                self._reconnect_attempts += 1
                if self._reconnect_attempts == 1:
                    log.warning(
                        "%s: no fresh frames for %.1fs — reconnecting camera",
                        self._label,
                        stale,
                        extra={
                            "event": "camera.reconnecting",
                            "device_id": self._label,
                        },
                    )
                self._reopen()
            # Unconditional on the fail path: caps iteration rate if
            # read_frame raises or returns empty every tick (e.g. display
            # asleep), otherwise the loop would spin at full CPU.
            self._stopped.wait(self.READER_BACKOFF_SECONDS)
