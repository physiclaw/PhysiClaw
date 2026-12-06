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

# Re-export the shared screen types for existing macro imports.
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
# Descriptions and examples go directly into the cached system prompt.
MAX_PROSE_LEN = 200
MAX_WAIT_SECONDS = 30
# Per-request timeouts miss cumulative gesture time (5–8 seconds per tap on the
# reference rig). Session deadlines apply only between turns.
MAX_RUN_SECONDS = 300
# Two levels allow a negated disjunction while keeping guards readable.
# Count `not` to prevent unlimited nesting. Alternatives at the same
# depth are unrestricted.
MAX_CLAUSE_DEPTH = 2

# The declared name must match the filename stem.
MACRO_SUFFIX = ".yml"

# Define reasons here to avoid a runner/stats import cycle. Bad input leaves the
# rehearsal streak unchanged.
REASON_TOOL_ERROR = "tool_error"
REASON_GUARD_FAILED = "guard_failed"
# Guards check whether to proceed. Expectations check whether the
# step succeeded.
REASON_EXPECT_FAILED = "expect_failed"
REASON_BAD_INPUT = "bad_input"
REASON_TIMEOUT = "timeout"

# Page anchors and macro targets share the reading limit through
# checked_readings.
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


# Wait locally to avoid blocking the arm server. The engine has
# its own wait tool.
WAIT = "wait"
WAIT_SECONDS_ARG = "seconds"

# Skip steps that lead to an already visible page. Forward jumps may share a
# destination but cannot nest.
IF_PAGE = "if_page"
GOTO = "goto"
MARK = "mark"
JUMP_KEYS = frozenset({IF_PAGE, GOTO, MARK})

RUN = "run"
WITH = "with"

# The conductor reads this retry marker from the transcript. Keep it consistent
# with the engine's zero-gesture check.
NO_GESTURES_NOTE = "stopped before any gesture ran"

# Reserve unlock for the agent, avoid nested server batches, and keep slow
# AssistiveTouch uploads out of rehearsals.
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

LOCAL_STEP_TOOLS = frozenset({WAIT})

# Unlisted verbs take no object. Pass target coordinates separately in `at`.
OBJECT_ARG: dict[str, str] = {
    **dict.fromkeys(gesture_vocab.PRESS_TOOLS, TARGET_LABEL),
    gesture_vocab.SWIPE: "direction",
    gesture_vocab.SEND_TO_CLIPBOARD: "text",
    WAIT: WAIT_SECONDS_ARG,
}
ARGLESS_TOOLS = ALLOWED_STEP_TOOLS - OBJECT_ARG.keys()
BOXED_TOOLS = frozenset(gesture_vocab.PRESS_TOOLS | {gesture_vocab.SWIPE})

# Keep long target labels from dominating step handles in logs.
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


# COMBINATORS maps YAML keys to constructors for both parsing and diagnostics.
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
            # Rehearsed regions require exact bounds.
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


# Each entry pairs a constructor with its minimum arity. Only negation takes
# exactly one child.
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
    """A validated macro parsed from a file or an inline playbook step."""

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


# Bare names and kind.name resolve beside the referring file. The app.kind.name
# form resolves from the pack root.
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
