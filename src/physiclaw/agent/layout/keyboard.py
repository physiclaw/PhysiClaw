"""Cross-call belief about the on-screen keyboard, fed by gesture results."""

from collections.abc import Mapping
from dataclasses import dataclass

from physiclaw.agent.layout import store
from physiclaw.agent.layout.store import inside_learned
from physiclaw.common.bbox import center_of
from physiclaw.common.gesture_vocab import (
    NAV_TOOLS,
    PRESS_TOOLS,
    RUN_MACRO,
    SEQUENCE,
    STEP_ACTIONS,
    STEP_TOOL,
    SWIPE,
    UNLOCK_PHONE,
)

# Calls whose effect on the keyboard cannot be attributed: a swipe may or
# may not dismiss it, `run_macro` hides a whole rehearsed sequence, and
# unlocking may resume an app or land elsewhere. Their final keyboard
# state is unproven, so discard the previous belief.
KEYBOARD_OPAQUE = frozenset({SWIPE, RUN_MACRO, UNLOCK_PHONE})

# Boxes that are only ever pressed while typing/pasting — a press there
# neither raises nor dismisses the keyboard.
_KEYBOARD_REGION_FIELDS = (
    "chat_input_kb_visible",
    "send",
    "chat_paste",
    "backspace",
    "return",
    "space",
    "spotlight_input",
    "spotlight_paste",
)


@dataclass
class KeyboardTracker:
    """Infer keyboard visibility from gesture results across calls.

    A screen change after pressing the learned chat input can mark the keyboard up.
    This is an inference from the gesture and its location. An unattributable press
    or swipe can clear it, and only the up state can block a later long press.
    """

    state: str = "unknown"  # "up" | "down" | "unknown"

    def observe(
        self, name: str, arguments: Mapping[str, object], changed: bool | None
    ) -> None:
        if name in NAV_TOOLS:
            if changed is not False:
                self.state = "down"
            return
        if name in KEYBOARD_OPAQUE:
            # A macro can open or dismiss the keyboard without
            # reporting which gestures ran.
            self.state = "unknown"
            return
        if name == SEQUENCE:
            actions = arguments.get(STEP_ACTIONS)
            steps = actions if isinstance(actions, list) else []
            if any(
                isinstance(x, dict) and x.get(STEP_TOOL) in (*PRESS_TOOLS, SWIPE)
                for x in steps
            ):
                # A batch verdict can't be attributed per step — any press
                # or swipe inside may have moved the keyboard.
                self.state = "unknown"
            return
        if name not in PRESS_TOOLS:
            return  # views / local tools / clipboard — screen untouched
        c = center_of(arguments.get("bbox"))
        if c is None:
            self.state = "unknown"
            return
        d = store._load()
        hidden = d.get("chat_input_kb_hidden")
        if isinstance(hidden, list) and inside_learned(c, hidden):
            # A press without a visible change gives no evidence that typing can start.
            self.state = "up" if changed is True else "unknown"
            return
        for f in _KEYBOARD_REGION_FIELDS:
            box = d.get(f)
            if isinstance(box, list) and inside_learned(c, box):
                return  # typing/pasting — keyboard state preserved
        self.state = "unknown"  # a press elsewhere may have dismissed it
