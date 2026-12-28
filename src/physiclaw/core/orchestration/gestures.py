"""Gesture types, iOS macros, and input validation."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

from physiclaw.common import gesture_vocab
from physiclaw.common.bbox import validate_bbox

if TYPE_CHECKING:
    from physiclaw.core.calibration import ScreenTransforms
    from physiclaw.core.hardware.iphone import AssistiveTouch

Direction = Literal["up", "down", "left", "right"]
Size = Literal["s", "m", "l", "xl", "xxl"]
Speed = Literal["slow", "medium", "fast"]

SWIPE_DISTANCES: dict[str, float] = gesture_vocab.SWIPE_DISTANCES
SWIPE_DIRS: tuple[Direction, ...] = get_args(Direction)
SWIPE_SPEEDS: tuple[Speed, ...] = get_args(Speed)


@dataclass(frozen=True)
class Tap:
    bbox: Sequence[float]


@dataclass(frozen=True)
class DoubleTap:
    bbox: Sequence[float]


@dataclass(frozen=True)
class LongPress:
    bbox: Sequence[float]


@dataclass(frozen=True)
class Swipe:
    bbox: Sequence[float]
    direction: Direction
    size: Size = "m"
    speed: Speed = "medium"
    # Seconds held before sliding and before lifting.
    start_dwell: float = 0.0
    end_dwell: float = 0.0


@dataclass(frozen=True)
class SendToClipboard:
    text: str


Gesture = Tap | DoubleTap | LongPress | Swipe | SendToClipboard


# Let iOS register the edge touch before sliding.
BACK_EDGE_DWELL_SECONDS = 0.15

BOTTOM_EDGE = [0.4, 0.96, 0.6, 0.98]
# Stay in the edge gesture zone while clearing the bezel.
LEFT_EDGE = [0.015, 0.4, 0.025, 0.6]

HOME_SCREEN: tuple[Gesture, ...] = (Swipe(BOTTOM_EDGE, "up", "xl", "fast"),)

GO_BACK: tuple[Gesture, ...] = (
    Swipe(LEFT_EDGE, "right", "xxl", "slow", BACK_EDGE_DWELL_SECONDS),
)

# Hold at the end of the swipe to open the app switcher.
SWITCHER_HOLD_SECONDS = 0.6

# The current app appears at the right edge of the switcher.
RIGHT_CENTER = [0.8, 0.4, 0.9, 0.6]

FORCE_QUIT: tuple[Gesture, ...] = (
    Swipe(BOTTOM_EDGE, "up", "s", "slow", end_dwell=SWITCHER_HOLD_SECONDS),
    # Center the current app before dismissing it.
    Swipe(RIGHT_CENTER, "left", "l", "medium"),
    Swipe([0.4, 0.7, 0.6, 0.8], "up", "xl", "fast"),
    # Tap the wallpaper to close the switcher.
    Tap([0.4, 0.92, 0.6, 0.96]),
)

# Avoid both lock-screen controls and keypad digits on retries.
WAKE_SCREEN: Gesture = Tap([0.4, 0.28, 0.6, 0.32])
# A full swipe opens the keypad from the lock screen and cancels an open keypad.
UNLOCK_SWIPE: Gesture = Swipe(BOTTOM_EDGE, "up", "xl", "fast")

# The test phone uses a disposable code with one repeated digit.
UNLOCK_PASSCODE = "111111"
if len(set(UNLOCK_PASSCODE)) != 1:
    raise ValueError(
        "UNLOCK_PASSCODE must be a repdigit — the unlock tap loop enters one "
        "key repeatedly, so mixed digits can't be typed"
    )


class AssistiveTouchConflict(ValueError):
    """A target or swipe path would hit the AssistiveTouch button."""


class GestureValidator:
    """Read the current calibration for each gesture check."""

    def __init__(
        self,
        assistive_touch: Callable[[], "AssistiveTouch"],
        transforms: Callable[[], "ScreenTransforms"],
    ) -> None:
        self._assistive_touch = assistive_touch
        self._transforms = transforms

    def require_no_at_overlap(self, bbox: Sequence[float], gesture: str) -> None:
        """Raise if the bbox center would hit the AssistiveTouch button."""
        cx, cy = self._transforms().bbox_center_pct(bbox)
        if self._assistive_touch().overlaps_at(cx, cy):
            raise AssistiveTouchConflict(
                f"{gesture} target {bbox} overlaps AssistiveTouch button — aim aside"
            )

    def require_no_at_crossing(
        self, bbox: Sequence[float], direction: str, size: Size
    ) -> None:
        """Reject swipes whose screen-clamped path crosses AssistiveTouch."""
        t = self._transforms()
        cx, cy = t.bbox_center_pct(bbox)
        ex, ey = t.swipe_end_pct(bbox, direction, SWIPE_DISTANCES[size])
        if self._assistive_touch().swipe_crosses_at(cx, cy, ex, ey):
            raise AssistiveTouchConflict(
                f"swipe {direction} at {bbox} crosses AssistiveTouch button — aim aside"
            )

    def validate_swipe(
        self, bbox: object, direction: str, size: str, speed: str
    ) -> None:
        """Raises ValueError if any swipe arg is out of range."""
        validate_bbox(bbox)
        if direction not in SWIPE_DIRS:
            raise ValueError(
                f"direction must be one of {SWIPE_DIRS}, got {direction!r}"
            )
        if size not in SWIPE_DISTANCES:
            raise ValueError(
                f"size must be one of {list(SWIPE_DISTANCES)}, got {size!r}"
            )
        if speed not in SWIPE_SPEEDS:
            raise ValueError(f"speed must be one of {SWIPE_SPEEDS}, got {speed!r}")

    def parse_step(self, tool: object, arg: object) -> Gesture:
        """Validate and convert a sequence step to a gesture."""
        # Raw arguments in errors could mimic a screen-change verdict.
        if tool == "tap":
            return Tap(validate_bbox(arg))
        if tool == "double_tap":
            return DoubleTap(validate_bbox(arg))
        if tool == "long_press":
            return LongPress(validate_bbox(arg))
        if tool == "swipe":
            if not isinstance(arg, dict) or "bbox" not in arg or "direction" not in arg:
                raise ValueError(
                    f"swipe arg needs a dict with bbox + direction, got "
                    f"{type(arg).__name__}"
                )
            bbox, direction = arg["bbox"], arg["direction"]
            size, speed = arg.get("size", "m"), arg.get("speed", "medium")
            self.validate_swipe(bbox, direction, size, speed)
            return Swipe(bbox, direction, size, speed)
        if tool == "send_to_clipboard":
            if not isinstance(arg, str):
                raise ValueError(
                    f"send_to_clipboard arg must be a string, got {type(arg).__name__}"
                )
            return SendToClipboard(arg)
        raise ValueError(f"tool {tool!r} not allowed in sequence")
