"""Enter the test phone's repeated-digit passcode using the stylus.

Locate the digit with OCR on the first attempt and reuse its screen
coordinates on later attempts. This assumes the keypad layout stays fixed.
"""

import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from physiclaw.core.orchestration import gestures

if TYPE_CHECKING:
    from physiclaw.core.orchestration.perception import Perception

# Runs one already-validated gesture (``PhysiClaw._execute``).
Execute = Callable[[gestures.Gesture], str]
# Moves the stylus off-screen (``PhysiClaw.rig.park``); caller holds the lock.
Park = Callable[[], None]

# --- Keypad timing (seconds, measured since the unlock swipe) ---------
# Allow time for the passcode keypad to appear after Face ID.
NUMPAD_APPEAR_SECONDS = 3.0
# After a slow OCR read, reopen the keypad before using the detected position.
STALE_SECONDS = 8.0
# Wait for the old keypad to close. Swiping up while it is open can dismiss it.
NUMPAD_RESET_SECONDS = 12.0


class PhoneUnlock:
    """Remember the keypad digit location across unlock attempts."""

    def __init__(self) -> None:
        self._digit_bbox: list[float] | None = None

    def unlock_phone(
        self, execute: Execute, perception: "Perception", park: Park
    ) -> str:
        """Wake the phone and enter the passcode under the caller's rig lock."""
        if self._digit_bbox is not None:
            self._open_keypad(execute, park)
            self._tap_passcode(execute, self._digit_bbox)
            return "Passcode entered"
        return self._locate_and_tap(execute, perception, park)

    def _locate_and_tap(
        self, execute: Execute, perception: "Perception", park: Park
    ) -> str:
        """Locate the digit with OCR and reopen the keypad if the first read took too long."""
        # Warm the OCR model before the wake — a cold RapidOCR load would
        # outlast the keypad.
        perception.ocr_reader()
        swipe_at = self._open_keypad(execute, park)
        bbox = perception.wait_for_numpad_digit(gestures.UNLOCK_PASSCODE[0])
        if bbox is None:
            return "Failed to find passcode keypad"
        self._digit_bbox = bbox

        # A slow first read can outlast the keypad. Reuse the digit location once it reopens.
        if time.monotonic() - swipe_at >= STALE_SECONDS:
            reset_in = NUMPAD_RESET_SECONDS - (time.monotonic() - swipe_at)
            if reset_in > 0:
                time.sleep(reset_in)
            self._swipe_up(execute, park)

        self._tap_passcode(execute, bbox)
        return "Passcode entered"

    def _open_keypad(self, execute: Execute, park: Park) -> float:
        """Wake the screen, then swipe up to raise the passcode keypad."""
        execute(gestures.WAKE_SCREEN)
        time.sleep(0.5)  # let the woken screen settle before the swipe
        return self._swipe_up(execute, park)

    def _swipe_up(self, execute: Execute, park: Park) -> float:
        """Open the keypad and return the monotonic time just after the swipe."""
        execute(gestures.UNLOCK_SWIPE)
        swipe_at = time.monotonic()
        park()  # stylus off the screen while the keypad appears
        time.sleep(NUMPAD_APPEAR_SECONDS)
        return swipe_at

    def _tap_passcode(self, execute: Execute, bbox: list[float]) -> None:
        """Tap the cached key once for each digit in the passcode."""
        for _ in range(len(gestures.UNLOCK_PASSCODE)):
            execute(gestures.Tap(bbox))
