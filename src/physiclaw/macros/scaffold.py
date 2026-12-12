"""Render the starter macro and format reference used by the authoring commands."""

from physiclaw.common import gesture_vocab
from physiclaw.common.bbox import BANDS
from physiclaw.common.pack_format import PACK_SCHEMA
from physiclaw.macros.model import (
    ALLOWED_STEP_TOOLS,
    ARGLESS_TOOLS,
    HANDLE_OBJECT_CHARS,
    MAX_CLAUSE_DEPTH,
    MAX_INPUTS,
    MAX_LABEL_READINGS,
    MAX_PROSE_LEN,
    MAX_RUN_SECONDS,
    MAX_STEPS,
    MAX_WAIT_SECONDS,
)


def init_commands(ref: str) -> tuple[str, str]:
    """Return the check and rehearsal commands shown by the CLI and in the file."""
    group = "playbooks" if "/" in ref else "macros"
    return f"physiclaw {group} check", f"physiclaw macros run {ref} -i message=hi"


def render_init(name: str, *, run_name: str | None = None) -> str:
    """Render a disabled macro. Only the instructions use its qualified run name."""
    check, rehearse = init_commands(run_name or name)
    return INIT_TEMPLATE.format(
        name=name,
        check=check,
        rehearse=rehearse,
        schema=PACK_SCHEMA,
        tools="verbs: " + "  ".join(sorted(ALLOWED_STEP_TOOLS)),
    )


INIT_TEMPLATE = """\
kind: macro
schema: {schema}
name: {name}  # Must match the filename without .yml.
description: Open WeChat, paste a message into your user's chat, stop before Send

# Keep this macro disabled until rehearsal succeeds. Then set enabled to true.
enabled: false

# The caller supplies "{{message}}" when the macro runs.
# An input is required unless it has a default.
inputs:
  message:
    description: The message text to paste into the chat
    example: "Task done, total 30"

# Replace every occurrence of "your-user-name" with the chat title.
# Adjust the `at` and `within` boxes to your screen. Then check and rehearse.
#     {check}
#     {rehearse}
#
# {tools}
# For presses and swipes, `at` gives [left, top, right, bottom].
# Coordinates run from 0 to 1, starting at the top left of the screen.
# Use the visible text as a press label, or describe the icon if it has no text.
# Quote text that YAML could interpret as a number or a boolean.
# `when` and `skip_when` decide whether to skip a step. For each remaining step,
# the macro stops before the action if `require` fails or `forbid` matches.
steps:
  - home_screen

  - tap: "WeChat dock icon"
    at: [0.317, 0.893, 0.488, 0.98]

  # After the delay, accept either the chat list or the intended chat.
  - wait: 2
    expect: {{text: ["WeChat", "Weixin", "your-user-name"], within: top}}
    hint: "WeChat did not open — check the dock position, or log in first"

  # Skip the tap if the chat is already open. A new message can reorder
  # the list, so check the top row before tapping its fixed position.
  - tap: "your-user-name"
    at: [0.066, 0.086, 0.249, 0.186]
    skip_when: {{text: "your-user-name", within: [0.15, 0.02, 0.85, 0.1]}}
    require: {{text: "your-user-name", within: [0.05, 0.08, 0.95, 0.19]}}
    # forbid: "Account protection"
    hint: "that chat is not the top row — open it by hand"

  - send_to_clipboard: "{{message}}"

  # When the space bar is visible, this box would hit the keyboard.
  - tap: "message input box"
    at: [0.1, 0.915, 0.69, 0.955]
    skip_when: {{text: ["space", "空格"], within: [0.25, 0.85, 0.80, 0.95]}}

  # The keyboard shifts the input box up. Verify the chat title before pasting.
  - long_press: "message input box (keyboard up)"
    at: [0.118, 0.578, 0.893, 0.637]
    require: {{text: "your-user-name", within: [0.15, 0.02, 0.85, 0.1]}}
    hint: "not in the right chat — paste by hand"

  # Limit the search for "Paste" to the menu area to avoid matching chat text.
  # With the menu open, rehearse this step using `--start-at idx8-tap-paste`.
  - tap: "Paste"
    at: [0.099, 0.544, 0.197, 0.564]
    require: {{text: "Paste", within: [0.03, 0.5, 0.35, 0.62]}}
    hint: "Paste menu did not appear — long-press the input box again"

# This macro has NO send step. Verify the recipient and the pasted text
# before sending the message.
"""

# Format reference kept at ~/.physiclaw/macros/README.md via ensure_readme —
# rewritten whenever this constant changes, so installs never document a
# retired format.
README_CONTENT = f"""\
# Macros

One file per macro: `~/.physiclaw/macros/<name>.yml`.
Scaffold one with `physiclaw macros init <name>`, edit it, then:

    physiclaw macros list           # every macro: enabled / disabled / invalid
    physiclaw macros check          # lint every macro file
    physiclaw mcp                   # the server `run` drives — NOT `server`,
                                    # which also wakes the agent and would
                                    # move the phone mid-rehearsal
    physiclaw macros run <name> -i key=value   # rehearse on the live rig
    # then flip the scaffold's `enabled: false` to true (or delete the line)
    physiclaw macros stats          # success/abort counters per macro
    physiclaw macros runs [<hex6>]  # per-step logs; every run has an id
                                    # `macro-run-<hex6>` (printed after
                                    # rehearsals, stamped in results/stats)
                                    # and its own log/macros/<id>/ dir with
                                    # events.jsonl + per-step screenshots.
                                    # Each step prints the arguments it
                                    # fired with — the bbox you edit when a
                                    # tap lands wrong

## Format

- `kind` (required) — `macro`: what this file is, checked against where it
  sits. A file carrying another kind is told which folder it belongs in.
- `schema` (required) — which pack grammar this file is written in; `1`
  today. It moves only when a change makes an existing file invalid, so a
  macro written for another physiclaw is named as older or newer, never
  refused for a key its author never typed.
- `name` (required) — must equal the file name; lowercase/digits/hyphens.
- `description` (required) — tells the agent when to use it. It, and each
  input's `description` / `example`, must be ONE line of at most
  {MAX_PROSE_LEN} characters: they render verbatim into the cached system
  prompt on every wake.
- `enabled` — absent defaults to true; set `enabled: false` to hide a macro
  from the agent (the `init` scaffold starts false until you rehearse).
- `inputs.<name>` — `description` required; `default` makes it optional;
  `example` helps the agent fill it. String values only; max {MAX_INPUTS}.
  `{{input}}` placeholders fill strings in the steps (`{{{{`/`}}}}` for a
  literal brace); `<<UPPERCASE>>` is reserved for install-time pack
  placeholders (filled from playbooks/placeholders.yml at load, never
  typed literally).
- `steps` — a list, max {MAX_STEPS}; each step is ONE verb with its object,
  plus the qualifiers it needs beside it:

      - tap: "Paste"                     what is pressed — the element's own
        at: [left, top, right, bottom]   on-screen text or a description; the
                                         box as 0–1 screen fractions
      - swipe: up                        up / down / left / right, with `at`;
        at: [0.1, 0.2, 0.9, 0.8]         optional `size` ({"/".join(gesture_vocab.SWIPE_DISTANCES)})
                                         and `speed` ({"/".join(gesture_vocab.SWIPE_SPEEDS)})
      - send_to_clipboard: "{{message}}"   the text
      - wait: 2                          seconds (0–{MAX_WAIT_SECONDS}); `expect` lives here
      - home_screen                      bare words: {", ".join(sorted(ARGLESS_TOOLS))}

  The verbs: {", ".join(sorted(ALLOWED_STEP_TOOLS))}. A press
  ({" / ".join(sorted(gesture_vocab.PRESS_TOOLS))}) fires at `at` exactly
  as written — nothing moves the tap under the hood, so a miss is visible
  and fixable (presence checks are `require`'s job). The object may list
  up to {MAX_LABEL_READINGS} alternate readings of ONE target
  (`tap: ["Pay now", "Pay Now"]`), for the reader and for `require`.
- Step handles are derived, never written: `idx<N>-<verb>-<object>`
  (`idx1-home_screen`, `idx3-wait-2`, `idx8-tap-paste`; a long object is
  cut to {HANDLE_OBJECT_CHARS} characters at a word boundary, a readings
  list takes its first reading). The step log, the run log, the agent's
  `steps:` list and `--start-at` / `--stop-after` all use them.
- `when` / `skip_when` — idempotence, not branching: ONE check describing the
  step's POSTCONDITION. `skip_when: X` skips the step while X shows; `when: X`
  runs it only while X shows. Use ONLY when skipping leaves the same screen
  state as executing (don't tap the input box when the keyboard is already
  up; tap Skip only when the ad is up). Checked before `require`; free when
  the screen text is already held, otherwise one peek; never polls. A
  screen that cannot be read satisfies neither: a `skip_when` step then
  RUNS (skipping is an optimisation), a `when` step is SKIPPED (running
  is what it withholds — and those steps aim at pay buttons).
- `if_page: <name>` / `goto: <mark>` … `mark: <mark>` — a forward jump:
  while the pack's page already reads (as the conductor reads it, never
  an abort), the steps up to the mark are skipped, since they exist to
  REACH that page; walked to, the mark requires the page. Condition first;
  nothing else on either line; spans one after another, never nested,
  though several jumps may land on one mark when they name its page
  (exits along one road). A user macro has no pages and cannot jump.
- `run: <name>` — a macro of the same folder as one step, its inputs
  under `with: {{input: text}}` (`{{placeholder}}`s of this macro's own
  inputs allowed). Its steps run inside this run — one budget, one
  gesture count, and the view its last step leaves is what the next
  check here reads — and its abort is this step's abort, the run log
  numbering its steps `3.1`, `3.2` under it. One level: a macro that is
  run may not run one. `when` / `skip_when` may ride beside it; the
  macro is live only while every macro it runs is enabled.
- `require` / `forbid` — checked BEFORE the step fires, so they describe
  the screen the step NEEDS, never the screen the step produces (to wait
  on an app you just launched, use a `wait` carrying an `expect`).
  `require` must hold; `forbid` must not (`forbid: X` is
  `require: {{not: X}}`, kept because the popup-tripwire reading earns a
  name). A check runs ONCE: it is a predicate, not a wait. It reads the
  screen text already held, free, and peeks when none is held (step 1, or
  after a step that returned no view; `send_to_clipboard` keeps the held
  screen). An unreadable screen is never a satisfied check: a failed peek
  is retried once, then aborts with `could not read the screen` — retry
  the read, don't go fixing the screen.
- `wait: N` sleeps exactly N seconds and calls nothing (0 only with an
  `expect`, to check immediately). The arm's own gesture latency (several
  seconds per tap) already absorbs most cold starts — rehearse before
  reaching for a long wait. A whole run is capped at {MAX_RUN_SECONDS}s,
  checked between steps, and aborts with `timeout`.
- `expect` — ONE check, run after a `wait` sleeps. `wait` + `expect` is
  THE settle idiom: pause, then confirm the screen you waited for arrived,
  for exactly one camera read. It is valid ONLY on a `wait`: a gesture's
  own view is captured ~2s after the touch and is the same frame the next
  step's checks read for free, so an `expect` there would assert nothing
  new. To confirm what a gesture produced, add a `wait` after it.
- `hint` — rides into the abort report when this step's checks fail, to
  steer the agent's recovery.
- EVERY check — `require`, `forbid`, `expect`, `when`, `skip_when` — is ONE
  clause, in one of these forms:
      "WeChat"                                substring of the whole screen
      ["WeChat", "Weixin"]                    any of them
      {{text: "WeChat", within: top}}           element-granular, in a band
                                              ({" / ".join(BANDS)})
                                              or a [l,t,r,b] box; `text`
                                              may list alternates
      {{or: [c, c]}}   {{and: [c, c]}}           any-of / all-of
      {{not: c}}                               absent
  They nest up to {MAX_CLAUSE_DEPTH} levels — the cap is on NESTING, not
  breadth, so flattening siblings into one operator is the fix when you hit
  it. Any of them may carry `within`, which scopes the whole subtree; an
  inner `within` overrides the one it sits in. Single-character texts match
  a WHOLE element label (keyboard keys OCR as standalone letters) and are
  only allowed with `within` — `macros check` rejects them elsewhere.

## YAML gotcha — quote your text

Checks and inputs match LITERAL screen text. YAML silently turns unquoted
`true`/`false` into booleans and bare numbers (`007`) into numbers;
`macros check` rejects those with the quoted fix, and unquoted
`{{placeholder}}` parses as a mapping (also caught). Anchors and aliases
(`&name` / `*name`) are rejected outright — write the value out in full.
Habit: quote every text value.

## Best practices

- Rehearse before enabling; bboxes are only trustworthy because you tested
  them on this rig.
- Put `require` on the step that NEEDS the state, not on the step that
  creates it. A launch or navigation step is followed by a `wait` carrying
  an `expect`, so a slow start costs a little time instead of aborting a
  good run — and the abort, if it comes, names the launch rather than
  whatever step tripped three lines later.
- Check the steps where drift would hurt: taps at a FIXED position in a
  list that can reorder, and anything just short of a commit.
- Give text targets their REAL on-screen text as the object so the file
  and run log identify the intended target. Taps use the fixed `at` box;
  they do not follow a moved button. Use a region-scoped `require` to
  check the target before tapping, and re-rehearse when the layout changes.
- Point a check's `within` at the SAME region the step is about to tap.
  Checking that the text is somewhere in a wider band, then tapping a
  fixed box elsewhere, passes the check and still hits the wrong row.
- Reach for `skip_when` whenever a step's effect may already be in place —
  the app reopening inside the last screen, the keyboard already up. It is
  what makes one macro survive several starting states.
- `home_screen` opens the App SWITCHER when you are already on the home
  screen, so a macro starting there wants a `skip_when` anchored on
  something only the home screen shows.
- Keep macros short and single-purpose. Anything needing a decision mid-way
  belongs to the agent, not a macro.
- A rising `consecutive_aborts` streak in stats means the app layout
  changed; re-rehearse.

`stats.json` here is machine-written; delete a macro's file and its
stats go on the next run. When sharing a macro, share the one file.

Fleet-wide switch: `[macros] enabled = false` in `~/.physiclaw/config.toml`
hides ALL macros from the agent; these CLI commands keep working so you can
still author and rehearse.
"""
