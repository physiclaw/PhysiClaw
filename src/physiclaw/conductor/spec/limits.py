"""Define the limits on playbook size, execution, recovery, and model calls."""

# ---- the route (spec/model.py, route/) ----

# Counts MOVES (compiled nodes) — waypoints ride free, bounded by the
# pack's own MAX_PAGES. (Inputs are capped by the macro grammar's
# MAX_INPUTS — the same `inputs:` section.)
MAX_NODES = 20
# A `run` with `each:` walks one round per item of its list; the cap is
# the run's own (`limit: {rounds}`), bounded like every other count.
DEFAULT_RUN_ROUNDS = 6
MAX_RUN_ROUNDS = 12
# How many times an ask's uncovered reply may re-plan the walk
# (`revise:`) before it hands over like any other reply the words miss.
DEFAULT_REVISIONS = 2
MAX_REVISIONS = 5

# Recovery: the walk-wide ceiling on recovery actions (what stops a
# splash ad on every cold launch from relaunching forever), and a
# page's own default `tries:` under it.
MAX_RECOVER_ACTIONS = 6
DEFAULT_RECOVER_LIMIT = 2

# An ask's patience (`wait:`): the in-session reply poll cadence (the
# engine's `wait` tool caps a single sleep at 60 s) and how many silent
# rounds before the session suspends for the next wake.
DEFAULT_ASK_WAIT_SECONDS = 45
DEFAULT_ASK_ROUNDS = 3
MIN_ASK_WAIT_SECONDS = 5
MAX_ASK_WAIT_SECONDS = 60
MAX_ASK_ROUNDS = 10

# An agent step: `limit.calls` bounds the LLM calls an episode may spend
# (each action is one call), `limit.scrolls` the scrolling subset — the
# classic degenerate loop gets its own tighter cap.
MAX_AGENT_CALLS = 30
DEFAULT_AGENT_CALLS = 12
DEFAULT_AGENT_SCROLLS = 6
# The prompt is the author's whole brief; the cap only guards against a
# pasted document (a real brief runs a few thousand characters).
MAX_PROMPT_LEN = 8000
MAX_RETURNS = 6
# Everything one agent step reads beside its brief: `context.given`
# (values and landmarks) and `context.memory` together, since they are
# the names a reader has to hold in their head to read the prompt.
MAX_CONTEXT = 12
MAX_MEMORY_LOG = 50  # daily-log entries one step's `memory: {log: n}` may pull
MAX_NEVER_TAP = 8  # `never_tap:` targets on one agent step
# A message to the user may hold lines (an itemised confirmation, one
# item per line), each bounded like any prose; this bounds the count.
MAX_MESSAGE_LINES = 8

# ---- the pack (spec/pages.py) ----

MAX_PAGES = 30
MAX_ANCHORS = 12
MAX_FORBID = 8
MAX_ANCHOR_LEN = 80
MAX_LANDMARKS = 12

# ---- model calls (micro/) ----

# Sanity ceiling on the rows an episode turn shows, not a budget:
# rows ride in screen order, so a cut removes the bottom of the
# screen — the listings a pick weighs — and keeps the header chrome. A
# dense phone screen reads under a hundred rows; this only stops a
# runaway listing from growing a prompt without limit.
MAX_SCREEN_ROWS = 200

# ---- the boot (channel/boot/PLAYBOOK.yml, steps/select.py) ----

# How many times the boot's `select` step may take parse_task's
# `scroll_up` escape — scrolling the thread for an older request —
# before the cautious read (no full request in view → no activation)
# stands. The boot's OTHER bounds (unlocks, opens) are its own route's
# `tries:`, under the walk-wide ceiling above.
DEFAULT_BOOT_SCROLLS = 2

# ---- the drivers (drive/rehearsal.py, bench/replay.py) ----

# A rehearsal is a person watching, so the bound is "long enough for a
# real walk" rather than the engine's session budget. A gate polling
# for a reply is the long pole.
REHEARSE_MAX_TURNS = 60
# A replay's hard stop, whatever the screens say: a walk that keeps
# recovering must not spin past what a person would read.
MAX_REPLAY_TURNS = 200

# ---- what any record keeps of free text ----
# How much of a model's free-text reason any record keeps — a handover
# brief, a runs row, a day line.
REASON_CLIP = 200
# How much of a tool error a synthesized note carries.
MAX_ERROR_CHARS = 200
