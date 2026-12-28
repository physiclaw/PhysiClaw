"""Define the tool names, gesture groups, and sequence fields shared by the server and
its callers.
"""

# Repeated presses on the same target count together across press types.
PRESS_TOOLS = frozenset({"tap", "double_tap", "long_press"})

# Navigation gestures take no target box.
GO_BACK = "go_back"
HOME_SCREEN = "home_screen"
FORCE_QUIT = "force_quit"
NAV_TOOLS = frozenset({GO_BACK, HOME_SCREEN, FORCE_QUIT})

SWIPE = "swipe"
SWIPE_FIELDS = ("bbox", "direction", "size", "speed")
SWIPE_DIRECTIONS = ("up", "down", "left", "right")
SEQUENCE = "sequence"

PEEK = "peek"
SCREENSHOT = "screenshot"
FRAME = "frame"
STREAM = "stream"
SEND_TO_CLIPBOARD = "send_to_clipboard"
CLIPBOARD_MAX_CHARS = 10_000

# Fraction of screen width for horizontal swipes or height for vertical swipes.
SWIPE_DISTANCES: dict[str, float] = {
    "s": 0.1,
    "m": 0.3,
    "l": 0.5,
    "xl": 0.75,
    "xxl": 0.90,
}
SWIPE_SPEEDS = ("slow", "medium", "fast")

# The conductor can request an unlock directly. Macro steps exclude it.
UNLOCK_PHONE = "unlock_phone"

# Gestures default to a camera view and accept an explicit observation mode.
GESTURE_TOOLS = PRESS_TOOLS | NAV_TOOLS | {SWIPE, SEQUENCE, UNLOCK_PHONE}
CAMERA_VIEW_TOOLS = GESTURE_TOOLS | {PEEK}

# The agent runs macros locally.
RUN_MACRO = "run_macro"

# These calls invalidate the previous listing even when they return no image.
SCREEN_VIEW_TOOLS = CAMERA_VIEW_TOOLS | {FRAME, RUN_MACRO, SCREENSHOT}

# `sequence` argument shape: {"actions": [{"tool_name": ..., "arg": ...}]}.
STEP_ACTIONS = "actions"
STEP_TOOL = "tool_name"
STEP_ARG = "arg"
