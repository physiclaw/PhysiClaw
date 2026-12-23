"""Move the stylus on the X/Y gantry and use the solenoid to touch the phone.

GRBL work coordinates are in millimeters. Hardware setup measures how those
coordinates correspond to the phone screen. The solenoid controls contact
duration at a fixed mechanical height.
"""

import logging
import math
import re
import time
from typing import ClassVar

import serial

from physiclaw.core.hardware._validation import (
    require_finite,
    validate_dwell,
    validate_move,
)
from physiclaw.core.hardware.device import (
    DeviceNotFound,
    DeviceTimeout,
    ProtocolError,
)
from physiclaw.core.hardware.grbl import (
    GCODE_UNLOCK,
    GRBL_BAUDRATE,
    NATIVE_SERIAL,
    SerialBackend,
    candidate_ports,
    detect_grbl_port,
    prepare_controller,
    usb_port_info,
)
from physiclaw.core.hardware.solenoid import Solenoid
from physiclaw.core.hardware.transport import SerialTransport, is_idle

log = logging.getLogger(__name__)


# Total usable axis spans, not work-coordinate limits: calibration places
# the origin on the phone. A test checks these against the CAD build's copy.
X_TRAVEL = 110  # mm — toolhead carriage travel along the X crossbeam
Y_TRAVEL = 200  # mm — gantry travel along the long extrusions


# ─── G-code templates ────────────────────────────────────────
# Transport + XY motion only. Solenoid (M3/M5) G-code lives in solenoid.py.

GCODE_SET_ORIGIN = "G92 X0.0 Y0.0 Z0"
GCODE_SET_WORK_POS = "G92 X{x:.3f} Y{y:.3f} Z0"  # declare current pos = (x, y)
GCODE_MM_UNITS = "G21"
GCODE_ABSOLUTE = "G90"
GCODE_DEFAULT_F = "G94 F8000"
# Absolute moves carry their own G90 (symmetric with the G91 relative
# templates below): the modal invariant lives in the G-code line itself,
# so a lost ack that leaves the board latched in G91 can't turn a later
# absolute move into a ~30mm relative one. GRBL accepts combined modal
# words on one line.
GCODE_FAST_MOVE = "G90G0 X{x:.3f}Y{y:.3f}"  # rapid XY at firmware limits
GCODE_LINEAR_MOVE = "G90G1 X{x:.3f}Y{y:.3f}F{f}"  # controlled XY (G1)
GCODE_REL_FAST = "G91G0 X{x:.3f}Y{y:.3f}"  # relative rapid
GCODE_REL_LINEAR = "G91G1 X{x:.3f}Y{y:.3f}F{f}"  # relative linear
GCODE_DWELL = "G4 P{s}"  # dwell for s seconds (planner-side)

# The controller reads motor idle time and spindle PWM settings from config.yaml.
MOTION_SETUP = (
    GCODE_MM_UNITS,
    GCODE_ABSOLUTE,
    GCODE_DEFAULT_F,
    GCODE_SET_ORIGIN,
    "$13=0",  # G21 sets input units. $13 sets reported units.
    "$10=0",  # report work coordinates
    Solenoid.GCODE_OFF,
)


def _decimal(value: float) -> str:
    """Format a GRBL numeric word without exponent notation or trailing zeros."""
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def _position_field(status: str, field: str) -> tuple[float, float] | None:
    """Read a complete XY[Z] status field, never a numeric prefix of junk."""
    match = re.search(rf"\|{field}:([^|>]*)", status)
    if match is None:
        return None
    try:
        coordinates = [float(value) for value in match[1].split(",")]
        if len(coordinates) not in (2, 3) or not all(map(math.isfinite, coordinates)):
            raise ValueError("invalid coordinates")
    except ValueError as exc:
        raise ProtocolError(f"Cannot parse {field} position from: {status}") from exc
    return coordinates[0], coordinates[1]


# ─── Main class ──────────────────────────────────────────────


class StylusArm:
    # Gesture timing (seconds) — how long the solenoid stays on the glass for
    # each gesture. The solenoid's own electrical/mechanical constants (strike
    # duty, hold duty, rebound) live in solenoid.Solenoid.
    TAP_DURATION = 0.08  # phone threshold ~50ms, 80ms has margin
    LONG_PRESS_DURATION = 1.2  # iOS/Android threshold ~500ms, 800~1000ms is safe
    SWIPE_DISTANCE = 15  # mm, default swipe length
    # Per-arm mapping from phone directions to calibrated gantry vectors.
    MOVE_DIRECTIONS: dict[str, tuple[float, float]] | None = None
    MOVE_DISTANCES: ClassVar[dict[str, int]] = {
        "large": 20,  # half the screen away
        "medium": 8,  # a few icons away
        "small": 3,  # one icon away
        "nudge": 1,  # fine-tune
    }
    SWIPE_SPEEDS: ClassVar[dict[str, int]] = {
        "slow": 3000,  # scroll, careful drag
        "medium": 6000,  # normal swipe (~100 mm/s)
        "fast": 10000,  # fling, page switch
    }

    def __init__(
        self,
        port: str | None = None,
        baudrate: int = GRBL_BAUDRATE,
        *,
        backend: SerialBackend = NATIVE_SERIAL,
    ) -> None:
        try:
            selected = (
                usb_port_info(port, backend=backend)
                if port is not None
                else detect_grbl_port(backend=backend, raise_on_unsupported=True)
            )
        except OSError as exc:
            raise DeviceNotFound(f"Cannot list serial ports: {exc}") from exc
        if selected is None:
            if not candidate_ports(backend=backend):
                raise DeviceNotFound(
                    "No serial ports detected. Check that the control board is "
                    "plugged into USB and its 12 V power is on."
                )
            raise DeviceNotFound(
                "No Paw controller responded. Specify the serial port manually."
            )

        port = selected.device
        self._expected_board = selected.board
        try:
            self.ser = backend.open(port, baudrate, timeout=3, write_timeout=3)
        except (serial.SerialException, OSError) as exc:
            raise DeviceNotFound(f"Cannot open GRBL port {port}: {exc}") from exc
        try:
            self.transport = SerialTransport(self.ser)
            self.port = port
            # The Z executor: a solenoid driven over this arm's GRBL channel.
            self.solenoid = Solenoid(send=self._send, dwell=self._dwell)
            time.sleep(2)
            self.transport.reset_input_buffer()
        except BaseException:
            # Same rule Camera.__init__ follows: a failure after the open
            # (cable yanked during the settle) must not leave the port
            # handle claimed until GC — an immediate reconnect would find
            # it still held (exclusive on Windows COM).
            self.ser.close()
            raise
        log.info(f"Arm connected: {port}")

    # ─── Low-level communication ─────────────────────────────
    # Wire mechanics (send/ok handshake, status query, the port lock)
    # live in SerialTransport; these thin delegates keep the arm's
    # internal call sites and the solenoid binding unchanged.

    def _send(self, cmd: str, wait_ok: bool = True) -> None:
        self.transport.send(cmd, wait_ok=wait_ok)

    def _query_status(self) -> str:
        return self.transport.query_status()

    def health(self) -> bool:
        """Return whether the controller answers a live status query."""
        try:
            return self._query_status() != ""
        except Exception:
            return False

    def wait_idle(self, timeout: float = 10) -> None:
        """Poll until GRBL reports Idle status."""
        time.sleep(0.01)  # let GRBL transition from Idle→Run after buffering
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if is_idle(self._query_status()):
                return
            time.sleep(0.1)
        raise DeviceTimeout(f"Arm not idle after {timeout}s")

    def position(self) -> tuple[float, float]:
        """Return the reported (x, y) position in millimeters.

        Prefer work coordinates. If only machine coordinates are available and
        the controller omits the work offset, log a warning and return the machine
        coordinates unchanged.
        """
        status = self._query_status()

        # Try WPos first (GRBL $10=0)
        work = _position_field(status, "WPos")
        if work is not None:
            return work

        # Fall back to MPos - WCO
        machine = _position_field(status, "MPos")
        offset = _position_field(status, "WCO")
        if machine is not None and offset is not None:
            x, y = machine[0] - offset[0], machine[1] - offset[1]
            if not math.isfinite(x) or not math.isfinite(y):
                raise ProtocolError(f"Nonfinite work position from: {status}")
            return x, y

        if machine is not None:
            # No WCO available — configure GRBL to report WPos with $10=0
            log.warning(
                "[GRBL] board not reporting WPos or WCO — position may be "
                "wrong; set $10=0 for WPos reporting"
            )
            return machine

        raise ProtocolError(f"Cannot parse position from: {status}")

    # ─── Initialization ──────────────────────────────────────

    def setup(self) -> str:
        """Verify readiness, set the work origin and return the firmware identity."""
        time.sleep(0.5)
        startup = self.transport.read_startup().strip()
        if startup:
            log.debug("[GRBL] startup banner: %s", startup)

        firmware = prepare_controller(
            self.transport.query,
            lambda: self.transport.query_status(startup=True),
            expected_board=self._expected_board,
        )
        for command in MOTION_SETUP:
            self._send(command)

        log.info("Arm setup complete")
        return firmware

    def set_direction_mapping(
        self, right_vec: tuple[float, float], down_vec: tuple[float, float]
    ) -> None:
        """Build MOVE_DIRECTIONS from calibrated right/down vectors."""
        rx, ry = right_vec
        dx, dy = down_vec
        self.MOVE_DIRECTIONS = {
            "right": (rx, ry),
            "left": (-rx, -ry),
            "bottom": (dx, dy),
            "top": (-dx, -dy),
            "top-left": (-rx - dx, -ry - dy),
            "top-right": (rx - dx, ry - dy),
            "bottom-left": (-rx + dx, -ry + dy),
            "bottom-right": (rx + dx, ry + dy),
        }

    def unlock(self) -> None:
        """Clear the alarm with $X. The gantry has no limit switches for a homing cycle."""
        self._send(GCODE_UNLOCK)

    def set_origin(self) -> None:
        """Set current position as coordinate origin (move stylus to target first)."""
        self._send(GCODE_SET_ORIGIN)
        log.debug("Origin set to current position")

    def set_work_position(self, x: float, y: float) -> None:
        """Assign work coordinates to the current position without moving the arm."""
        require_finite(x=x, y=y)
        self._send(GCODE_SET_WORK_POS.format(x=x, y=y))
        log.debug("Work position set to (%.3f, %.3f)", x, y)

    def return_to_origin(self) -> None:
        """Fast-move back to (0, 0) and wait for motion to settle."""
        self.rapid_to(0, 0)
        self.wait_idle()

    # ─── Basic motions ──

    def _dwell(self, seconds: float) -> None:
        """Hold position for the requested number of seconds.
        G4 is a sync barrier: drains the planner first, then dwells.
        _send() blocks until the dwell completes.
        """
        validate_dwell(seconds)
        self._send(GCODE_DWELL.format(s=_decimal(seconds)))

    def rapid_to(self, x: float, y: float, speed: int | None = None) -> None:
        """Move the raised tip to work coordinates in mm, optionally at a specified mm/min.

        G0 uses firmware rapid limits and ignores F. Use G1 for a requested feed.
        """
        if speed is not None:
            self._linear_move(x, y, speed)
            return
        require_finite(x=x, y=y)
        self._send(GCODE_FAST_MOVE.format(x=x, y=y))

    def _linear_move(self, x: float, y: float, speed: int = 8000) -> None:
        """Move at the requested feed for a swipe or a speed-limited traverse."""
        validate_move(x, y, speed)
        self._send(GCODE_LINEAR_MOVE.format(x=x, y=y, f=_decimal(speed)))

    def _send_relative(self, command: str) -> None:
        """Restore absolute mode without hiding the original alarm or lost reply."""
        try:
            self._send(command)
        except BaseException:
            try:
                self._send(GCODE_ABSOLUTE)
            except Exception:
                log.warning("Could not restore absolute positioning after failed move")
            raise
        self._send(GCODE_ABSOLUTE)

    def jog(self, dx: float, dy: float) -> None:
        """Move by (dx, dy) millimeters along the arm axes and wait for motion to finish."""
        require_finite(dx=dx, dy=dy)
        self._send_relative(GCODE_REL_FAST.format(x=dx, y=dy))
        self.wait_idle()

    # ─── Public API (for AI agent) ─────────────────────────

    def move(self, direction: str, distance: str = "medium") -> None:
        """Move stylus relative to current position.
        direction: 'top', 'bottom', 'left', 'right',
                   'top-left', 'top-right', 'bottom-left', 'bottom-right'
        distance: 'large', 'medium', 'small', 'nudge'
        """
        if self.MOVE_DIRECTIONS is None:
            raise RuntimeError("MOVE_DIRECTIONS not set — run calibration first")
        mx, my = self.MOVE_DIRECTIONS[direction]
        d = self.MOVE_DISTANCES[distance]
        # Normalize diagonal vectors so actual distance matches intended distance
        mag = (mx**2 + my**2) ** 0.5 or 1
        self.jog(mx / mag * d, my / mag * d)

    def tap(self, duration: float | None = None) -> None:
        """Single tap at current position, optionally overriding the press time."""
        self.solenoid.tap(self.TAP_DURATION if duration is None else duration)
        self.wait_idle()

    def double_tap(self) -> None:
        """Tap twice at the current position using the short inter-tap release."""
        self.solenoid.double_tap(self.TAP_DURATION)
        self.wait_idle()

    def long_press(self) -> None:
        """Long press at current position."""
        self.solenoid.press_and_hold(self.LONG_PRESS_DURATION)
        self.wait_idle()

    def swipe(self, direction: str, speed: str = "medium") -> None:
        """Swipe from current position in a cardinal direction.
        direction: 'top', 'bottom', 'left', 'right'
        speed: 'slow', 'medium', 'fast'
        """
        if self.MOVE_DIRECTIONS is None:
            raise RuntimeError("MOVE_DIRECTIONS not set — run calibration first")
        mx, my = self.MOVE_DIRECTIONS[direction]
        d = self.SWIPE_DISTANCE
        mag = (mx**2 + my**2) ** 0.5 or 1
        dx = mx / mag * d
        dy = my / mag * d
        f = self.SWIPE_SPEEDS[speed]
        validate_move(dx, dy, f)
        # The hold context attempts to release the tip even if the slide fails.
        with self.solenoid.held():
            self._send_relative(GCODE_REL_LINEAR.format(x=dx, y=dy, f=_decimal(f)))

    def swipe_to(
        self,
        x: float,
        y: float,
        speed: str = "medium",
        start_dwell: float = 0.0,
        end_dwell: float = 0.0,
    ) -> None:
        """Press, slide to the absolute work coordinates (x, y) in millimeters, then release.

        Both dwell times are in seconds. A pause at the start lets iOS recognize
        an edge touch before the slide. A pause at the endpoint keeps the finger
        down for gestures such as opening the app switcher.
        """
        feed = self.SWIPE_SPEEDS[speed]
        validate_move(x, y, feed)
        validate_dwell(start_dwell)
        validate_dwell(end_dwell)
        with self.solenoid.held():
            if start_dwell:
                self._dwell(start_dwell)
            self._linear_move(x, y, speed=feed)
            if end_dwell:
                self._dwell(end_dwell)
        self.wait_idle()

    def lift_stylus(self) -> None:
        """Release the solenoid and allow the tip to lift clear of the screen."""
        self.solenoid.release()

    # Bounded backstop-release wait at close — never deadlock a teardown
    # behind an abandoned wire-lock holder (Camera.close precedent).
    CLOSE_LOCK_TIMEOUT_SECONDS = 2.0

    def close(self) -> None:
        """Attempt to release the coil and close the serial port.

        The release has a bounded wait for the wire lock so a stalled reader
        cannot prevent the port from closing. No lateral move follows.
        """
        try:
            self.transport.send_bounded(
                self.solenoid.GCODE_OFF,
                lock_timeout=self.CLOSE_LOCK_TIMEOUT_SECONDS,
            )
        except Exception:
            pass
        finally:
            self.transport.close()
