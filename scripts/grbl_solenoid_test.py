"""Smoke-test a GRBL-driven solenoid using the hit-and-keep pattern.

Only external dependency: pyserial. Uses the repository logging contract.

Solenoids need brief peak current (~500 mA) to pull the iron core in,
then a much smaller hold current (~100 mA) to keep it seated.
Continuous peak current burns the coil out in 30-60 s.

Usage:
    .venv/bin/python scripts/grbl_solenoid_test.py             # 3 taps + 2s hold
    .venv/bin/python scripts/grbl_solenoid_test.py --keep-on 5 # diagnostic: 5s on, no timing
    .venv/bin/python scripts/grbl_solenoid_test.py --hold 10 --s-hold 150

Empirical baseline (MKS DLC32, 2026-05-06):
    Hit S1000, 80 ms settle, hold S150 — coil stays cool 10 s+, drops out at S100.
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

# Support both direct script execution and package imports.
if TYPE_CHECKING or __package__:
    from scripts import grbl_protocol
else:
    import grbl_protocol

from physiclaw.core.hardware.solenoid import Solenoid

log = logging.getLogger("physiclaw.scripts.grbl_solenoid_test")
send = partial(grbl_protocol.send, log=log)
RESPONSE_TIMEOUT_SECONDS = grbl_protocol.RESPONSE_TIMEOUT_SECONDS


# ─── Main ────────────────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(description="Hit-and-keep solenoid test via M3/M5.")
    ap.add_argument("--port", help="serial device (default: auto-detect)")
    ap.add_argument("--taps", type=int, default=3, help="short taps (default: 3)")
    ap.add_argument(
        "--tap-ms", type=int, default=80, help="tap contact ms (default: 80)"
    )
    ap.add_argument(
        "--gap", type=float, default=0.5, help="seconds between taps (default: 0.5)"
    )
    ap.add_argument(
        "--hold",
        type=float,
        default=2.0,
        help="long-hold seconds, 0 to skip (default: 2.0)",
    )
    ap.add_argument(
        "--s-hit",
        type=int,
        default=Solenoid.HIT_S,
        help="peak S-value (default: %(default)s)",
    )
    ap.add_argument(
        "--s-hold",
        type=int,
        default=150,
        help="hold S-value (default: 150 = 15%% duty)",
    )
    ap.add_argument(
        "--settle-ms",
        type=int,
        default=Solenoid.SETTLE_MS,
        help="settle dwell after hit (default: %(default)s)",
    )
    ap.add_argument(
        "--keep-on",
        type=float,
        default=0.0,
        help="diagnostic: hold M3 on for N seconds, skip taps + hold",
    )
    add_log_arguments(ap)
    args = ap.parse_args()
    if not 0 < args.s_hit <= Solenoid.PWM_MAX:
        ap.error(f"--s-hit must be between 1 and {Solenoid.PWM_MAX}")
    if not math.isfinite(args.keep_on) or args.keep_on < 0:
        ap.error("--keep-on must be finite and non-negative")
    if not args.keep_on:
        if args.taps < 0 or not math.isfinite(args.gap) or args.gap < 0:
            ap.error("--taps and --gap must be finite and non-negative")
        if not math.isfinite(args.hold) or args.hold < 0:
            ap.error("--hold must be finite and non-negative")
        if args.hold and not 0 < args.s_hold < args.s_hit:
            ap.error("--s-hold must be positive and below --s-hit")
        max_ms = int(Solenoid.MAX_TAP_SECONDS * 1000)
        if args.taps and not 0 < args.tap_ms <= max_ms:
            ap.error(f"--tap-ms must be between 1 and {max_ms}")
        if args.hold and not 0 < args.settle_ms <= max_ms:
            ap.error(f"--settle-ms must be between 1 and {max_ms}")
    configure_console("diagnostic", verbose=args.verbose, log_format=args.log_format)

    with grbl_protocol.connect(args.port, log) as ser:
        grbl_protocol.prepare_controller(ser, log)
        send(ser, "M5")  # failsafe — start with coil off

        try:
            if args.keep_on > 0:
                log.info(
                    "Keep on for %.1fs at S%d (FluidNC PWM)",
                    args.keep_on,
                    args.s_hit,
                )
                send(ser, f"M3 S{args.s_hit}")
                time.sleep(args.keep_on)
                send(ser, "M5")
                return 0

            # Production sequence: short taps + optional long hit-and-keep hold.
            tap_s = args.tap_ms / 1000.0
            for i in range(args.taps):
                log.info("Tap %d/%d (%d ms)", i + 1, args.taps, args.tap_ms)
                send(ser, f"M3 S{args.s_hit}")
                send(ser, f"G4 P{tap_s:.3f}", timeout=RESPONSE_TIMEOUT_SECONDS + tap_s)
                send(ser, "M5")
                time.sleep(args.gap)

            if args.hold > 0:
                settle_s = args.settle_ms / 1000.0
                log.info(
                    "Hold %.2fs at S%d (hit S%d, settle %d ms)",
                    args.hold,
                    args.s_hold,
                    args.s_hit,
                    args.settle_ms,
                )
                send(ser, f"M3 S{args.s_hit}")
                send(
                    ser,
                    f"G4 P{settle_s:.3f}",
                    timeout=RESPONSE_TIMEOUT_SECONDS + settle_s,
                )
                send(ser, f"M3 S{args.s_hold}")
                send(
                    ser,
                    f"G4 P{args.hold:.3f}",
                    timeout=RESPONSE_TIMEOUT_SECONDS + args.hold,
                )
                send(ser, "M5")
        finally:
            # Belt-and-braces — never exit with the coil energized.
            try:
                send(ser, "M5")
            except Exception:
                pass

    log.info("Diagnostic completed", extra={"event": "diagnostic.completed"})
    return 0


if __name__ == "__main__":
    sys.exit(run_diagnostic(main))
