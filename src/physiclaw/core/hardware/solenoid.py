"""Control stylus contact through the GRBL spindle PWM output.

A brief high-current strike pulls the tip down. Sustained contact uses a
lower holding current to limit coil heating. Cutting power releases the
tip, and the spring needs time to lift it before the next lateral move.

Use ``held()`` for a sustained gesture. A direct call to ``press()`` leaves
the coil energized and the caller is responsible for releasing it.
"""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from physiclaw.core.hardware._validation import validate_dwell

log = logging.getLogger(__name__)

DwellFn = Callable[[float], None]
SendFn = Callable[..., None]


class Solenoid:
    """Drive the stylus coil with separate strike and hold settings."""

    # Electrical / mechanical parameters (PWM duty on a 0..PWM_MAX scale).
    HIT_S = 1000  # peak strike duty — pulls the iron core in (brief only!)
    # Keep hold duty below HIT_S to prevent overheating. S500 maintained contact
    # during swipes but released stationary touches after the strike. S750
    # sustained both on the reference rig.
    HOLD_S = 750
    SETTLE_MS = 80  # dwell after the strike before dropping to the hold level
    # Allow the spring to clear the glass before moving sideways.
    RELEASE_MS = 200
    # Break contact without waiting for full spring clearance. No XY move
    # intervenes, and two full taps took about 280 ms, too close to the iOS
    # double-tap limit of roughly 300 ms.
    DOUBLE_TAP_GAP_MS = 100
    # The longest strike-only contact used by calibration/AssistiveTouch.
    # Longer contacts must use hit-and-keep rather than sustain peak current.
    MAX_TAP_SECONDS = 0.15
    SPINDLE_MODE = 0  # $32=0 — spindle mode; laser mode emits PWM only while moving
    PWM_MAX = 1000  # $30 — S-value range ceiling

    GCODE_ON = "M3 S{s}"  # energize at PWM duty S
    GCODE_OFF = "M5"  # release (coil off)

    def __init__(self, send: SendFn, dwell: DwellFn) -> None:
        # The hold current is sustained, so it must stay below the strike
        # current — a hold at/above HIT_S would cook the coil.
        if not 0 < self.HOLD_S < self.HIT_S:
            raise ValueError(
                f"unsafe solenoid hold current: HOLD_S={self.HOLD_S} must be >0 "
                f"and < HIT_S={self.HIT_S} — a sustained hold at/above the "
                f"strike current burns out the coil"
            )
        self._send = send
        self._dwell = dwell

    def configure(self) -> None:
        """Request spindle mode and the PWM range, then switch the coil off.

        Some controllers configure these settings in firmware and reject writes
        at runtime. The two configuration writes are optional.
        """
        self._send(f"$32={self.SPINDLE_MODE}", optional=True)  # spindle, not laser
        self._send(f"$30={self.PWM_MAX}", optional=True)  # S-range ceiling
        self._send(self.GCODE_OFF)  # failsafe — start with the coil off

    def _force_off(self) -> None:
        """Attempt to release the tip and allow spring recovery. Log driver errors during cleanup."""
        try:
            self._send(self.GCODE_OFF)
            self._dwell(self.RELEASE_MS / 1000.0)
        except Exception:
            log.exception("solenoid: emergency release (M5) failed")

    @contextmanager
    def _energized(self) -> Iterator[None]:
        """Attempt to switch the coil off if a command sequence fails or is interrupted."""
        done = False
        try:
            yield
            done = True
        finally:
            if not done:
                self._force_off()

    # ─── Press / release ─────────────────────────────────────

    def press(self) -> None:
        """Strike briefly, then keep the tip down at the lower holding current.

        The caller must release the coil. Use ``held()`` to pair contact and
        release around a swipe or other sustained gesture.
        """
        with self._energized():
            self._send(self.GCODE_ON.format(s=self.HIT_S))
            self._dwell(self.SETTLE_MS / 1000.0)
            self._send(self.GCODE_ON.format(s=self.HOLD_S))

    def release(self) -> None:
        """Switch the coil off and dwell so the spring can lift the tip before the next move."""
        self._send(self.GCODE_OFF)
        self._dwell(self.RELEASE_MS / 1000.0)

    @contextmanager
    def held(self) -> Iterator[None]:
        """Keep the tip down for the block and attempt release even if the block raises."""
        self.press()
        with self._energized():
            yield
            self.release()

    # ─── Taps ────────────────────────────────────────────────

    def _validate_tap_duration(self, duration: float) -> None:
        validate_dwell(duration)
        if duration > self.MAX_TAP_SECONDS:
            raise ValueError(
                f"tap duration must not exceed {self.MAX_TAP_SECONDS}s at strike "
                "current; use press_and_hold for longer contact"
            )

    def tap(self, duration: float) -> None:
        """Strike for the requested duration in seconds, then release.

        Durations above ``MAX_TAP_SECONDS`` are rejected to limit time at peak current.
        """
        self._validate_tap_duration(duration)
        with self._energized():
            self._send(self.GCODE_ON.format(s=self.HIT_S))
            self._dwell(duration)
            self.release()

    def double_tap(self, duration: float) -> None:
        """Tap twice at the same position, with each strike lasting ``duration`` seconds.

        The short gap breaks contact between taps. The full spring recovery delay
        follows the second tap, before the next lateral move.
        """
        self._validate_tap_duration(duration)
        with self._energized():
            self._send(self.GCODE_ON.format(s=self.HIT_S))
            self._dwell(duration)
            self._send(self.GCODE_OFF)
            self._dwell(self.DOUBLE_TAP_GAP_MS / 1000.0)
            self._send(self.GCODE_ON.format(s=self.HIT_S))
            self._dwell(duration)
            self.release()

    def press_and_hold(self, duration: float) -> None:
        """Hold the tip at reduced current for the requested seconds after the initial strike."""
        validate_dwell(duration)
        with self.held():
            self._dwell(duration)
