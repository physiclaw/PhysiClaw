"""Define the tool names, gesture groups, and sequence fields shared by the server and
its callers.
"""

# Press-family gestures — one target bbox each. Switching press type on
# a dead element is not "changing method" (stuck-guard doctrine).
PRESS_TOOLS = frozenset({"tap", "double_tap", "long_press"})

# Whole-screen navigation gestures — no target argument; each provably
# dismisses the keyboard (keyboard-tracker doctrine). GO_BACK is named
# because the conductor's rescue ladder synthesizes it directly (the
# UNLOCK_PHONE precedent); the others stay set-only until someone does.
GO_BACK = "go_back"
FORCE_QUIT = "force_quit"
NAV_TOOLS = frozenset({GO_BACK, "home_screen", FORCE_QUIT})

SWIPE = "swipe"
SWIPE_DIRECTIONS = ("up", "down", "left", "right")
SEQUENCE = "sequence"

# Non-gesture tools named beyond the server — the perception peek
# (macro recovery views), the phone's own screenshot (the studio's
# published surface), and the clipboard bridge (macro steps). Owned
# here so macros' whitelist and the registration ⊇ vocabulary pin cover
# them like any gesture name.
PEEK = "peek"
SCREENSHOT = "screenshot"
SEND_TO_CLIPBOARD = "send_to_clipboard"

# The swipe ladder: stroke length per `size` as a fraction of the screen,
# and the speed names. Dependency-free here so the studio page can be
# served the same ladder the orchestrator drives (`gestures.py` types
# them and consumes them).
SWIPE_DISTANCES: dict[str, float] = {
    "s": 0.1,
    "m": 0.3,
    "l": 0.5,
    "xl": 0.75,
    "xxl": 0.90,
}
SWIPE_SPEEDS = ("slow", "medium", "fast")
# Security-sensitive and deliberately NOT macro-able (see
# `macros.model.ALLOWED_STEP_TOOLS`), but the agent layer names it in
# two places — the engine's screen-tool classifier and the conductor's boot,
# which synthesizes the call directly. Here so a rename fails the
# registration pin instead of silently unclassifying it.
UNLOCK_PHONE = "unlock_phone"

# These MCP tools attach a camera view.
CAMERA_VIEW_TOOLS = PRESS_TOOLS | NAV_TOOLS | {PEEK, SWIPE, SEQUENCE, UNLOCK_PHONE}

# Gesture classifiers must recognize local macro replays even though
# MCP never registers them. Keep macro waits separate from the
# engine's unrelated wait tool.
RUN_MACRO = "run_macro"

# A local macro can return its last camera view. A screenshot comes from the phone.
SCREEN_VIEW_TOOLS = CAMERA_VIEW_TOOLS | {RUN_MACRO, SCREENSHOT}

# `sequence` argument shape: {"actions": [{"tool_name": ..., "arg": ...}]}.
STEP_ACTIONS = "actions"
STEP_TOOL = "tool_name"
STEP_ARG = "arg"
