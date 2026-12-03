"""Macro shapes — the constants, the clause algebra, and the screen it is
evaluated against.

Leaf of the package's internal split (only `template` sits below):
`parse` (a macro file → Macro), `steps` (the executable step hierarchy),
`inputs`, `store`, `runner` and `stats` all depend on this module, never
on each other through it.

Behaviour lives here only where it is PURE. A clause deciding whether it
holds against a screen is computation, so `Clause.holds` belongs on the
clause; issuing a camera read to obtain that screen is I/O, so it lives
in `steps`/`runner`. That line is what keeps this module importable from
anywhere — nothing here reads files, YAML, or the rig.
"""

import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar

from physiclaw.common import gesture_vocab
from physiclaw.common.bbox import Bbox, center_of, inside
from physiclaw.common.filenames import is_portable_name

# Screen/BLANK_SCREEN moved to common.listing (they are a listing codec,
# not macro behavior); re-exported here so macro-side imports read
# unchanged. `label_hit` is the shared base text-match rule.
from physiclaw.common.listing import (
    BLANK_SCREEN as BLANK_SCREEN,
)
from physiclaw.common.listing import (
    Screen as Screen,
)
from physiclaw.common.listing import (
    label_hit,
)
from physiclaw.macros.template import TemplateError, fill

MAX_STEPS = 50
MAX_INPUTS = 8
MAX_NAME_LEN = 64
# `description` / input `description` / `example` are rendered verbatim into
# the cached SYSTEM prefix, so they are bounded like any other prompt input.
MAX_PROSE_LEN = 200
# One `wait` step's ceiling. A settle is a pause between rehearsed
# gestures, not a way to sit on the rig: anything longer than this is the
# agent's problem, not a macro's.
MAX_WAIT_SECONDS = 30
# Whole-run wall-clock ceiling, and the only bound that actually holds.
# Declared waits are exact now, but they are not the whole cost: every
# gesture step spends real arm-and-camera time (measured 5-8s per tap on the
# reference rig), which no per-step cap covers. Nothing else in the stack
# catches a long run either — the MCP client's read timeout is per request,
# and the session deadline is only checked between turns, so a macro this
# long blocks the engine task and an incoming IM cannot land a turn. One
# macro must never own half a session.
MAX_RUN_SECONDS = 300
# How deep the combinators may nest inside ONE check. Two, because that is
# where real macros already sit: the shipped `init` scaffold and the docs
# example both top out at ONE level, and `{not: {or: ["Upgrade", "Update"]}}`
# — no language variant of the popup — is the deepest idiom worth writing.
# Three means tracing brackets, and an unreadable check is one nobody
# verifies against the screen; the failure mode is a guard that silently
# always passes, which reads exactly like a guard that passed.
#
# The cap costs authors nothing because the format flattens for them: a
# guard conjoins `require` and `forbid` for free, `forbid: X` IS
# `require: {not: X}`, and `within` scopes a whole subtree so alternatives
# need no wrapper each. What is left over belongs in two steps.
#
# `not` counts like the binary operators: exempting it would leave
# `{not: {not: ...}}` as an unbounded escape hatch around the cap. The cap
# is on NESTING only — an `or` may list as many alternatives as it likes.
MAX_CLAUSE_DEPTH = 2

# A macro is one file, `macros/<name>.yml`: the stem is its identity and
# the `name:` inside must agree. Nothing else in a macros dir is read, so
# a README.md or the machine-written stats.json can never parse as one.
MACRO_SUFFIX = ".yml"

# Abort reasons. They live in the leaf module rather than in `runner`
# because `stats` needs to tell them apart (a `bad_input` run never reached
# the screen, so it must not move the re-rehearse streak) and `runner`
# already imports `stats`. `runner` re-exports these under the same names.
REASON_TOOL_ERROR = "tool_error"
REASON_GUARD_FAILED = "guard_failed"
# A step's `expect` postcondition did not hold. Distinct from
# `guard_failed` because the two say different things to whoever reads the
# stats: a guard means the macro was not safe to CONTINUE, an expect means
# the step did not DO what it was written to do.
REASON_EXPECT_FAILED = "expect_failed"
REASON_BAD_INPUT = "bad_input"
REASON_TIMEOUT = "timeout"

# The gesture target's two halves: a `bbox` never travels alone — the
# REQUIRED `label` beside it says what the coordinates ARE, for the
# reader of the file and of the run log. Full rules live in
# the format README (`scaffold.README_CONTENT`). The cap is the ONE
# alts-per-target number — page anchors read it through `checked_readings`
# (the `_spec` doctrine: the macro layer is the rules' true home).
TARGET_LABEL = "label"
TARGET_BBOX = "bbox"
MAX_LABEL_READINGS = 4


def label_readings(args: dict, key: str = TARGET_LABEL) -> "tuple[str, ...]":
    """A target's `label` (or another readings-shaped `key`) as the tuple
    of its readings — the ONE reader of the string-or-list shape, so
    parse and display can never disagree on what counts as a reading.
    () when the step carries no label."""
    raw = args.get(key)
    if raw is None:
        return ()
    return tuple(raw) if isinstance(raw, list) else (raw,)


def checked_readings(
    args: dict,
    where: str,
    require_str: "Callable[[object, str], str]",
    err: type[Exception],
    key: str = TARGET_LABEL,
) -> "tuple[str, ...]":
    """`label_readings` plus the grammar over them — the ONE validator
    of a readings list (non-empty, ≤ MAX_LABEL_READINGS, each a string
    via the caller's own scalar terminal, no duplicates), raising the
    caller's error class. Macro targets, pack landmarks, and an ask's
    `total_label:` must never disagree on what a legal readings list is."""
    readings = label_readings(args, key)
    if not readings or len(readings) > MAX_LABEL_READINGS:
        raise err(
            f"{where}: `{key}` takes one string or up to "
            f"{MAX_LABEL_READINGS} alternate readings of ONE target"
        )
    seen: list[str] = []
    for r in readings:
        text = require_str(r, f"{where}: `{key}`")
        if text in seen:
            raise err(f"{where}: duplicate `{key}` reading {text!r}")
        seen.append(text)
    return tuple(seen)


# The macro-local settle step. NOT an MCP tool — the runner sleeps
# in-process rather than paying a round trip to block the arm server — and
# NOT in the shared gesture vocabulary: no classifier outside this package
# names it, and the engine has an unrelated LOCAL tool that also answers to
# "wait", so a vocab constant would be ambiguous in the very module that
# exists to disambiguate names. It exists because a guard should be a pure
# predicate: waiting is a separate concern from checking, and fusing them
# into `wait_seconds` made a duration that was really a poll count.
WAIT = "wait"
# The `wait` argument shape: {"seconds": N}. `expect`/`hint` are step-level
# keys, not arguments — see `parse`.
WAIT_SECONDS_ARG = "seconds"

# A macro's jumps: `- if_page: <name>` / `goto: <mark>` skips forward
# to `- mark: <mark>` while the pack's page already reads, so the span
# between them — the steps that REACH that page — is not replayed onto
# it. Spans come one after another, never one inside another; several
# jumps may land on one mark when they name its page. Neither
# line is an MCP tool; both are step kinds of their own
# (`steps.GotoStep` / `steps.MarkStep`), named here so the parser, the
# runner's log and the CLI's step listing spell them once.
IF_PAGE = "if_page"
GOTO = "goto"
MARK = "mark"
JUMP_KEYS = frozenset({IF_PAGE, GOTO, MARK})

# A macro's one reuse: `- run: <name>` runs a macro of the same folder
# as one step, its inputs under `with:` (the rules: `parse`'s module
# docstring; the walk: `runner._run_callee`). Neither key is an MCP
# tool; the step is a kind of its own (`steps.RunStep`).
RUN = "run"
WITH = "with"

# Abort-header marker for a run that stopped before ANY gesture actuated
# (a first-guard miss, a wait that timed out): the phone did not move, so
# a retry replays nothing. One spelling, three consumers: the runner
# composes it, the engine's burn rule reads the structural field beside
# it (`MacroRunResult.gestures`), and the conductor's move-retry reads
# THIS marker off the transcript text (its only channel).
NO_GESTURES_NOTE = "stopped before any gesture ran"

# The gesture/perception surface a step may call — rehearsable physical
# actions only, composed from the shared tool-name vocabulary (no private
# name copies). Session control, memory, jobs (local tools) and
# `unlock_phone` / `sequence` / `screenshot` stay with the agent: unlock is
# security-sensitive, `sequence` is the anonymous server-side batch this
# layer replaces, and `screenshot` rides the slow AssistiveTouch upload
# path.
ALLOWED_STEP_TOOLS = frozenset(
    gesture_vocab.PRESS_TOOLS
    | gesture_vocab.NAV_TOOLS
    | {
        gesture_vocab.SWIPE,
        gesture_vocab.SEND_TO_CLIPBOARD,
        gesture_vocab.PEEK,
        WAIT,
    }
)

# `wait` never reaches the MCP server — the runner sleeps in-process. Every
# other allowed step is a real server tool, which `tests/macros/
# test_parse.py` pins against the live registration.
LOCAL_STEP_TOOLS = frozenset({WAIT})

# The step grammar is `verb: object` — the ONE table of what each verb's
# object IS on the wire: a press names its target's label (the box rides
# beside it as `at:`), a swipe its direction (with `at:` the box to
# stroke across), `wait` its seconds, `send_to_clipboard` its text. A
# verb absent here takes no object and is a bare word in the step list
# (the whole-screen navigations and the perception peek).
OBJECT_ARG: dict[str, str] = {
    **dict.fromkeys(gesture_vocab.PRESS_TOOLS, TARGET_LABEL),
    gesture_vocab.SWIPE: "direction",
    gesture_vocab.SEND_TO_CLIPBOARD: "text",
    WAIT: WAIT_SECONDS_ARG,
}
ARGLESS_TOOLS = ALLOWED_STEP_TOOLS - OBJECT_ARG.keys()
BOXED_TOOLS = frozenset(gesture_vocab.PRESS_TOOLS | {gesture_vocab.SWIPE})

# A step's handle is derived at parse, never written: `idx<N>-<verb>` plus
# the object's slug (`idx8-tap-paste`, `idx3-wait-2`, `idx1-home_screen`).
# Unique by construction (the position), readable by construction (the
# verb line), and the one string the step log, the run log, the agent's
# `steps:` list and `start_at` share. The object part is capped so a
# descriptive label ("close (X) on the coupon overlay") does not make an
# unwieldy handle; the cut falls on a word boundary.
HANDLE_OBJECT_CHARS = 24


def step_handle(index: int, tool: str, args: dict) -> str:
    """The handle of step `index` (1-based) — see `HANDLE_OBJECT_CHARS`."""
    key = OBJECT_ARG.get(tool)
    readings = label_readings(args, key) if key else ()
    return handle(index, tool, str(readings[0]) if readings else "")


def handle(index: int, verb: str, obj: str) -> str:
    """The ONE spelling of a step handle: `idx<N>-<verb>[-<object slug>]`
    — a gesture's verb and object (`step_handle`), or a jump line's
    verb and mark name."""
    head = f"idx{index}-{verb}"
    slug = _slug(obj) if obj else ""
    return f"{head}-{slug}" if slug else head


def _slug(text: str) -> str:
    """Lowercase words joined by `-`, whole words up to the cap; a lone
    word longer than the cap is cut hard. Letters of any script count
    (a Chinese label keeps its characters); braces, quotes and spaces
    are separators, so `{message}` reads `message`."""
    words = "".join(ch.lower() if ch.isalnum() else " " for ch in text).split()
    out = ""
    for word in words:
        cand = word if not out else f"{out}-{word}"
        if len(cand) > HANDLE_OBJECT_CHARS:
            break
        out = cand
    if not out and words:
        out = words[0][:HANDLE_OBJECT_CHARS]
    return out


# Macro names follow the skill-folder convention (lowercase/digits/hyphens,
# no leading/trailing/consecutive hyphens); input names double as `{name}`
# placeholders, so they follow identifier rules instead.
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
INPUT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class MacroError(TemplateError):
    """A macro definition or invocation is invalid. Subclasses
    `TemplateError` so a malformed `{name}` reports as one of these. Message is user-facing:
    `physiclaw macros check` prints it verbatim, and the engine returns it
    as the tool error on a bad `run_macro` call."""


@dataclass(frozen=True)
class MacroInput:
    name: str
    description: str
    default: str | None = None  # present → the input is optional
    example: str | None = None

    @property
    def required(self) -> bool:
        return self.default is None


if TYPE_CHECKING:  # `Macro` names its steps; `steps` imports this module.
    from physiclaw.macros.steps import Step


# The YAML keys for the three combinators. They name the GRAMMAR; the
# classes below carry the behaviour, so there is no runtime tag to switch
# on. `COMBINATORS` (defined under the classes) is the one map from key to
# constructor, so a new operator is a class plus one entry — never a
# dispatch edited in several places, and never an error message listing
# operators by hand.
AND, OR, NOT = "and", "or", "not"


class Clause(ABC):
    """A boolean expression over the screen — the one shape `require`,
    `forbid`, `expect`, `when` and `skip_when` all take.

    The three combinators are spelled out rather than implied by nesting
    depth. An earlier grammar made a bare list mean "any of these", so
    ``[["a","b"]]`` was OR while ``["a","b"]`` was AND — one bracket apart,
    opposite meanings, and no way to say `not` at all.

    Subclasses answer three questions and nothing else: does it hold, how
    does it read in an abort report, and what does it look like with inputs
    filled in. Adding an operator means adding a class, not editing a
    dispatch in four places."""

    @abstractmethod
    def holds(self, screen: Screen) -> bool:
        """Whether this clause is satisfied by `screen`."""

    @abstractmethod
    def display(self) -> str:
        """How the clause reads in a step log or abort detail."""

    @abstractmethod
    def substituted(self, values: dict[str, str]) -> "Clause":
        """A copy with `{name}` placeholders resolved in every text leaf."""

    def walk(self) -> "list[Clause]":
        """This clause and every descendant — for validation passes that
        must reach leaves wherever they are nested."""
        return [self]


@dataclass(frozen=True)
class TextClause(Clause):
    """A leaf: `text` must appear on screen. With `within`, the match is
    element-granular — a listing row whose label matches AND whose CENTER
    falls inside the region (how taps target elements, and tolerant of OCR
    box jitter)."""

    text: str
    within: Bbox | None = None

    def holds(self, screen: Screen) -> bool:
        if self.within is None:
            return self.text in screen.content
        for row in screen.rows:
            if not self._label_matches(row.label):
                continue
            c = center_of(row.bbox)
            # margin=0.0: a rehearsed region clause is exact — the lint's
            # re-transcription slack has no business here.
            if c is not None and inside(c, list(self.within), margin=0.0):
                return True
        return False

    def _label_matches(self, label: str) -> bool:
        """The shared base rule (`common.listing.label_hit`): substring for
        normal texts, whole-label equality for single characters — parse
        rejects single chars outside the region form for the same
        reason."""
        return label_hit(self.text, label)

    def display(self) -> str:
        if self.within is None:
            return repr(self.text)
        coords = ",".join(f"{v:g}" for v in self.within)
        return f"{self.text!r} within [{coords}]"

    def substituted(self, values: dict[str, str]) -> "Clause":
        text = fill(self.text, values).strip()
        if not text:
            raise MacroError(f"condition {self.text!r} resolved to empty text")
        if self.within is None and len(text) == 1:
            raise MacroError(f"single-character condition {self.text!r} needs a region")
        return replace(self, text=text)


@dataclass(frozen=True)
class _Combinator(Clause):
    """Shared plumbing for `and`/`or` — two or more children, joined by a
    word. One child would just be the child, which parse rejects."""

    children: tuple[Clause, ...]
    JOINER: ClassVar[str]  # set by each concrete operator

    def walk(self) -> list[Clause]:
        out: list[Clause] = [self]
        for c in self.children:
            out.extend(c.walk())
        return out

    def display(self) -> str:
        return "(" + self.JOINER.join(c.display() for c in self.children) + ")"

    def substituted(self, values: dict[str, str]) -> "Clause":
        return replace(
            self, children=tuple(c.substituted(values) for c in self.children)
        )


@dataclass(frozen=True)
class AndClause(_Combinator):
    JOINER = " and "

    def holds(self, screen: Screen) -> bool:
        return all(c.holds(screen) for c in self.children)


@dataclass(frozen=True)
class OrClause(_Combinator):
    JOINER = " or "

    def holds(self, screen: Screen) -> bool:
        return any(c.holds(screen) for c in self.children)


@dataclass(frozen=True)
class NotClause(Clause):
    """The one operator an EMPTY haystack satisfies — which is why every
    consumer decides what an unreadable screen means before evaluating:
    guards and `expect` fail closed, `when`/`skip_when` decline to skip."""

    child: Clause

    def holds(self, screen: Screen) -> bool:
        return not self.child.holds(screen)

    def walk(self) -> list[Clause]:
        return [self, *self.child.walk()]

    def display(self) -> str:
        return f"not {self.child.display()}"

    def substituted(self, values: dict[str, str]) -> "Clause":
        return replace(self, child=self.child.substituted(values))


# key → (constructor over the parsed children, minimum children). `NOT`
# takes exactly one child; the binary operators need two, since one child
# would just be the child. One uniform signature — children in, clause
# out — so `parse` builds every operator the same way and a new one is
# still a class plus one entry.
COMBINATORS: dict[str, tuple[Callable[[tuple[Clause, ...]], Clause], int]] = {
    AND: (lambda kids: AndClause(children=kids), 2),
    OR: (lambda kids: OrClause(children=kids), 2),
    NOT: (lambda kids: NotClause(child=kids[0]), 1),
}


# The two shapes carrying `{name}` placeholders through `sub`.
def sub[S: ("Clause", "MacroGuard")](
    value: S | None, values: dict[str, str]
) -> S | None:
    """`value.substituted(values)`, passing None through. Every optional
    check field needs it, so the ternary is written once."""
    return None if value is None else value.substituted(values)


@dataclass(frozen=True)
class MacroGuard:
    """Pre-step gate: `require` must hold AND `forbid` must not, else abort.
    `hint` rides into the abort report to steer the agent's recovery.

    Both are ONE `Clause`, the shape every check in the format takes — no
    per-field shape to remember. They were lists once (implicitly AND-ed),
    and `forbid` was a flat list of bare strings; that made bracket shape
    carry meaning, which is the trap the explicit combinators exist to
    kill. Two conditions are now spelled `{and: [...]}`, and `forbid: X`
    stays exactly `require: {not: X}` — kept because the popup-tripwire
    reading earns a name, not because it needs a different shape.

    A guard is a pure predicate: it checks once and either passes or
    aborts. Waiting is a separate step (`WaitStep`)."""

    require: Clause | None = None
    forbid: Clause | None = None
    hint: str = ""

    def check(self, screen: Screen) -> str:
        """ "" when the gate opens, else why it did not — the detail that
        rides into the step log, the abort report, and stats."""
        parts = []
        if self.require is not None and not self.require.holds(screen):
            parts.append(f"require {self.require.display()} not on screen")
        if self.forbid is not None and self.forbid.holds(screen):
            parts.append(f"forbid {self.forbid.display()} on screen")
        detail = "; ".join(parts)
        if detail and self.hint:
            detail = f"{detail} (hint: {self.hint})"
        return detail

    def substituted(self, values: dict[str, str]) -> "MacroGuard":
        return replace(
            self,
            require=sub(self.require, values),
            forbid=sub(self.forbid, values),
            hint=fill(self.hint, values),
        )


@dataclass(frozen=True)
class MacroTap:
    """One tap a macro records — the author's readings for the target
    and its box — for a guard that judges the macro by its targets."""

    label: tuple[str, ...]
    bbox: Bbox


@dataclass(frozen=True)
class Macro:
    """One validated macro. `parse.parse_macro` is the only producer, so a
    Macro is correct by construction: the runner never meets an unknown
    tool, a bad clause shape, or a dangling placeholder mid-replay."""

    name: str
    description: str
    enabled: bool
    inputs: tuple[MacroInput, ...]
    steps: tuple["Step", ...]

    def taps(self) -> tuple[MacroTap, ...]:
        """Every tap the macro records, the macros it runs included —
        the ONE reader of which steps tap something, shared by the
        guards that judge a macro by its targets: their labels at
        parse, their boxes on a live screen."""
        out: list[MacroTap] = []
        for step in self.steps:
            if step.runs is not None:
                out.extend(step.runs.taps())
            elif step.tool in gesture_vocab.PRESS_TOOLS and hasattr(step, "args"):
                out.append(
                    MacroTap(
                        label=label_readings(step.args),
                        bbox=tuple(step.args[TARGET_BBOX]),
                    )
                )
        return tuple(out)

    def callees(self) -> tuple["Macro", ...]:
        """The macros this one runs (`- run: <name>`), in step order."""
        return tuple(step.runs for step in self.steps if step.runs is not None)

    @property
    def live_gap(self) -> str | None:
        """What keeps a wake from running this macro, in a few words —
        None when nothing does. The ONE liveness rule (the playbook's
        `spec.live.live_gap` is its twin): the agent's discovery, the
        channel's send/open, the pack's readiness lint and `macros
        check` all read it, so a macro that runs a disabled macro is
        disabled everywhere at once. Rehearsal (`macros run`)
        deliberately ignores it."""
        if not self.enabled:
            return "disabled"
        for c in self.callees():
            if c.live_gap is not None:
                return f"runs disabled macro {c.name!r}"
        return None

    @property
    def live(self) -> bool:
        return self.live_gap is None


# A reference inside a pack, `[app.]<kind>.<name>`: `macros.<n>` or
# `prompts.<n>` beside the referring file, or `app.<kind>.<n>` for what
# the pack declares or ships — `app.macros.launch`, `app.prompts.pick`,
# `app.landmarks.close`, `app.pages.home` (APP.yml and the folders
# beside it). A bare name (one part) is a sibling by name. The one parse
# every reader shares — the route compiler, the pack loader, a macro
# file's `run:` and `if_page:` — so the shape has one spelling.
APP_ROOT = "app"
MACROS_KIND = "macros"
PROMPTS_KIND = "prompts"
LANDMARKS_KIND = "landmarks"
PAGES_KIND = "pages"
REF_KINDS = frozenset({MACROS_KIND, PROMPTS_KIND, LANDMARKS_KIND, PAGES_KIND})


@dataclass(frozen=True)
class Ref:
    shared: bool  # `app.<kind>.<name>` — the pack's own
    kind: str | None  # a REF_KINDS word; None for a bare name
    name: str

    def is_app(self, kind: str) -> bool:
        """`app.<kind>.<name>` of exactly this kind."""
        return self.shared and self.kind == kind


def parse_ref(value: str) -> "Ref | None":
    """`value` as a reference, or None when it is not that shape (a
    prompt may be prose; a root other than `app` or a kind nobody
    declares is no reference either)."""
    parts = value.split(".")
    if not all(parts):
        return None
    if len(parts) == 1:
        return Ref(False, None, parts[0])
    if len(parts) == 2 and parts[0] in REF_KINDS:
        return Ref(False, parts[0], parts[1])
    if len(parts) == 3 and parts[0] == APP_ROOT and parts[1] in REF_KINDS:
        return Ref(True, parts[1], parts[2])
    return None


def app_ref(kind: str, name: str) -> str:
    """The pack's spelling of one of its own things: `app.<kind>.<name>`."""
    return f"{APP_ROOT}.{kind}.{name}"


def app_refs(kind: str, names: "Iterable[str]") -> str:
    """The pack's things of one kind, listed for a message — "(none)"
    when there are none."""
    return ", ".join(app_ref(kind, n) for n in sorted(names)) or "(none)"


def check_name(name: str, where: str = "name", extra: str = "") -> None:
    """Enforce the identifier rule (the skill-folder convention). Shared by
    `parse.parse_macro` and `macros init`, so a name that scaffolds also
    parses and the two can never drift. Raises MacroError."""
    if len(name) > MAX_NAME_LEN or not NAME_RE.fullmatch(name):
        raise MacroError(
            f"{where} {name!r} must be lowercase letters/digits/hyphens, "
            f"≤{MAX_NAME_LEN} chars, no leading/trailing/consecutive "
            f"hyphens{extra}"
        )
    if not is_portable_name(name):
        raise MacroError(f"{where} {name!r} is a reserved filesystem name{extra}")
