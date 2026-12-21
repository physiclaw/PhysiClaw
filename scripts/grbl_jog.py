"""Jog GRBL through four phases — confirms X/Y wiring on a fresh board.

Phases run in order:

    1. X-only         X+ then X-
    2. Y-only         Y+ then Y-
    3. diagonal       (X+,Y+) then (X-,Y-)
    4. anti-diagonal  (X+,Y-) then (X-,Y+)

Each phase loops --loops times. Forward + back leaves the machine back
at origin before the next phase, so the run ends at WPos 0,0,0.

Only external dependency: pyserial. Uses the repository logging contract.

Usage:
    .venv/bin/python scripts/grbl_jog.py
    .venv/bin/python scripts/grbl_jog.py --dist 15 --loops 2
    .venv/bin/python scripts/grbl_jog.py --port /dev/tty.usbserial-XXXX
"""

import argparse
import logging
import math
import sys
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

# Run directly from a checkout without requiring the full application install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physiclaw.common.log_style import (
    add_log_arguments,
    configure_console,
    run_diagnostic,
)

if TYPE_CHECKING:
    import serial

# Support both direct script execution and package imports.
if TYPE_CHECKING or __package__:
    from scripts import grbl_protocol
else:
    import grbl_protocol

from physiclaw.core.hardware.arm import GCODE_ABSOLUTE, GCODE_REL_LINEAR, MOTION_SETUP

log = logging.getLogger("physiclaw.scripts.grbl_jog")
send = partial(grbl_protocol.send, log=log)


# ─── Script-specific helpers ─────────────────────────────────────────


def wait_idle(ser: "serial.Serial", timeout: float = 10.0) -> None:
    """Poll '?' until status reports 'Idle', or raise."""
    time.sleep(0.05)  # let GRBL transition Idle→Run after buffering
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        status = grbl_protocol.query_status(ser, timeout=min(3.0, remaining))
        if grbl_protocol.is_idle(status):
            return
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
    raise RuntimeError(f"not idle after {timeout}s")


# Phase table: (name, (x_sign, y_sign)). Forward jog = signs × dist,
# back jog = -forward. Signs are -1 / 0 / +1.
PHASES: tuple[tuple[str, tuple[int, int]], ...] = (
    ("X-only", (+1, 0)),
    ("Y-only", (0, +1)),
    ("diagonal", (+1, +1)),
    ("anti-diagonal", (+1, -1)),
)


# ─── Main ────────────────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Jog GRBL through X, Y, and diagonal phases."
    )
    ap.add_argument("--port", help="serial device (default: auto-detect)")
    ap.add_argument(
        "--dist", type=float, default=15.0, help="distance in mm (default: 15)"
    )
    ap.add_argument(
        "--feed", type=int, default=1000, help="feed rate mm/min (default: 1000)"
    )
    ap.add_argument(
        "--loops",
        type=int,
        default=2,
        help="forward/back cycles per phase (default: 2)",
    )
    add_log_arguments(ap)
    args = ap.parse_args()
    if not math.isfinite(args.dist) or args.dist <= 0:
        ap.error("--dist must be finite and positive")
    if args.feed <= 0:
        ap.error("--feed must be positive")
    if args.loops <= 0:
        ap.error("--loops must be positive")
    configure_console("diagnostic", verbose=args.verbose, log_format=args.log_format)

    with grbl_protocol.connect(args.port, log) as ser:
        grbl_protocol.prepare_controller(ser, log)
        for command in MOTION_SETUP:
            send(ser, command)

        def jog(dx: float, dy: float) -> None:
            send(ser, GCODE_REL_LINEAR.format(x=dx, y=dy, f=args.feed))
            send(ser, GCODE_ABSOLUTE)
            travel_seconds = math.hypot(dx, dy) * 60 / args.feed
            wait_idle(ser, timeout=max(15.0, travel_seconds + 5.0))

        for name, (sx, sy) in PHASES:
            log.info("Phase: %s", name)
            for i in range(args.loops):
                log.info("Cycle %d/%d (%s)", i + 1, args.loops, name)
                jog(sx * args.dist, sy * args.dist)
                jog(-sx * args.dist, -sy * args.dist)

        log.info("Final status: %s", grbl_protocol.query_status(ser))
    log.info("Diagnostic completed", extra={"event": "diagnostic.completed"})
    return 0


if __name__ == "__main__":
    sys.exit(run_diagnostic(main))
