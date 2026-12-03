"""Playbook and macro stepping for the CLI and Studio.

`step` rebuilds a Program from its saved position, runs a node through
the rehearsal loop, and saves the resulting cursor. Page checks and
recovery remain active. A handover keeps the cursor for an edited retry;
completion clears it. `debug/walk.json` is debugger state, separate from
the runtime's cross-wake suspension file.

The user channel is virtual while stepping: sends still reach the phone,
but FakeChannel supplies observations from `debug/thread.json`. Staged
replies let an author exercise asks without another person answering.

`run_macro` executes a gesture range through the same runner as `macros run`.
It applies macro guards without the enclosing playbook's page checks, so
individual gestures can be retried after editing. Pack macros use qualified
names (`app/name`, or `app/playbook.move` for inline bodies); callers retain
that identity when recording runs and reporting observations.
"""

from dataclasses import dataclass, field
from pathlib import Path

from physiclaw.common import paths
from physiclaw.common.logger import write_json_atomic
from physiclaw.conductor.drive import exchange, rehearsal
from physiclaw.conductor.drive.hooks import Emit, McpCaller, Observe, OnExchange
from physiclaw.conductor.load.pack import load_spec, qualified_all
from physiclaw.conductor.spec.model import (
    AgentNode,
    AskNode,
    DoNode,
    Node,
    Playbook,
    PlaybookError,
    RunNode,
    SelectNode,
    TellNode,
    resolve_inputs,
)
from physiclaw.conductor.spec.pack import macro_app, qualified_macro
from physiclaw.conductor.spec.specfile import SpecError
from physiclaw.conductor.walk.course import Course
from physiclaw.conductor.walk.gate import Gate
from physiclaw.conductor.walk.suspension import (
    position_index,
    read_checkpoint,
    read_position,
)
from physiclaw.contract.dto import ToolCall
from physiclaw.debug import thread as vthread
from physiclaw.macros.model import Macro, MacroError, MacroInput
from physiclaw.macros.steps import Step as MacroStep
from physiclaw.port.locks import exclusive_file_lock

STATE_FILENAME = "walk.json"

# What a step ends as — one closed vocabulary both skins read.
PAUSED = "paused"  # the node settled; the cursor moved on
SUSPENDED = "suspended"  # an ask ran out of patience: stage a reply, step again
STOPPED = "stopped"  # handed over or errored; the position is kept on the node
COMPLETED = "completed"  # past the last node; the position is cleared

# The route's entry kinds, as the panel labels them.
KIND_START = "start"
KIND_DO = "do"
KIND_AGENT = "agent"
KIND_ASK = "ask"
KIND_TELL = "tell"
KIND_SELECT = "select"
KIND_RUN = "run"


def state_path() -> Path:
    return paths.debug_dir() / STATE_FILENAME


# ---------- the route, for the eye ----------


@dataclass(frozen=True)
class NodeInfo:
    """One compiled move as the panel lists it. `macro` is the qualified
    name of the hand a `do`/`start` runs (or an ask's resume), the name
    the Macro tab steps gesture by gesture."""

    id: str
    kind: str
    enter: str = ""
    verify: str = ""
    irreversible: str | None = None
    macro: str | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "enter": self.enter,
            "verify": self.verify,
            "irreversible": self.irreversible,
            "macro": self.macro,
        }


def node_info(app: str, node: Node) -> NodeInfo:
    if isinstance(node, DoNode):
        return NodeInfo(
            node.id,
            KIND_START if node.start else KIND_DO,
            node.enter,
            node.verify,
            node.irreversible,
            qualified_macro(app, node.macro),
        )
    if isinstance(node, AgentNode):
        return NodeInfo(node.id, KIND_AGENT, node.enter, node.verify, node.irreversible)
    if isinstance(node, AskNode):
        resume = qualified_macro(app, node.resume) if node.resume else None
        return NodeInfo(node.id, KIND_ASK, node.enter, macro=resume)
    if isinstance(node, SelectNode):
        return NodeInfo(node.id, KIND_SELECT, node.enter)
    if isinstance(node, RunNode):
        irreversible = next(
            (
                child.irreversible
                for child in node.sub.nodes
                if isinstance(child, (DoNode, AgentNode)) and child.irreversible
            ),
            None,
        )
        return NodeInfo(node.id, KIND_RUN, node.enter, node.verify, irreversible)
    assert isinstance(node, TellNode)
    return NodeInfo(node.id, KIND_TELL)


def route(spec: Playbook) -> list[NodeInfo]:
    return [node_info(spec.app, n) for n in spec.nodes]


def node_index(spec: Playbook, node: str) -> int:
    ids = [n.id for n in spec.nodes]
    if node not in ids:
        raise PlaybookError(
            f"no node {node!r} in {spec.app}/{spec.name}; nodes: {', '.join(ids)}"
        )
    return ids.index(node)


def node_label(spec: Playbook, idx: int) -> str:
    """The walk's own spelling of a spec position (`Course.label`), for
    a stored state that carries none."""
    course = Course(spec)
    course.skip_to(idx)
    return course.label()


# ---------- the position ----------


@dataclass(frozen=True)
class Position:
    """Where a stepped walk stands — the stored projection, read for
    the eye (`status`) and for the next step."""

    app: str
    name: str
    idx: int
    node: str  # the label of the node at the cursor, "(i/N)" included
    values: dict[str, str]
    outputs: dict[str, str]
    awaiting: bool
    quoted: float | None
    consented: float | None
    staged: list[str] = field(default_factory=list)
    currency: str | None = None

    def to_dict(self) -> dict:
        return {
            "app": self.app,
            "playbook": self.name,
            "idx": self.idx,
            "node": self.node,
            "values": dict(self.values),
            "outputs": dict(self.outputs),
            "awaiting": self.awaiting,
            "quoted": self.quoted,
            "consented": self.consented,
            **({"currency": self.currency} if self.currency else {}),
            "staged": list(self.staged),
        }

    def describe(self) -> str:
        return "\n".join(
            [
                f"{self.app}/{self.name}: at node {self.node}",
                f"  inputs: {self.values}",
                f"  outputs: {self.outputs}",
                f"  gate: awaiting={self.awaiting} quoted={self.quoted} "
                f"consented={self.consented}"
                + (f" currency={self.currency}" if self.currency else ""),
                f"  staged replies: {self.staged}",
            ]
        )


def read_state() -> dict | None:
    """The one stored position, whoever's — None when missing or
    unreadable. `load_state` narrows it to a playbook."""
    return read_position(state_path())


def _owned(state: dict | None, app: str, name: str) -> dict | None:
    if state is None or state.get("app") != app or state.get("playbook") != name:
        return None
    return state


def _checkpoint_error() -> str:
    data = read_checkpoint(state_path()) or {}
    app, name = data.get("app"), data.get("playbook")
    owner = f" for {app}/{name}" if app and name else ""
    return f"Cannot read the saved position{owner}. Use --reset to start over."


def load_state(app: str, name: str) -> dict | None:
    """Require an explicit reset before replacing an unreadable checkpoint."""
    saved = read_state()
    if saved is None and state_path().exists():
        raise PlaybookError(_checkpoint_error())
    return _owned(saved, app, name)


def save_state(state: dict) -> None:
    p = state_path()
    with exclusive_file_lock(p.with_suffix(".lock"), timeout=5):
        write_json_atomic(p, state)


def reset(app: str, name: str) -> str:
    """Forget this playbook's position. An unreadable checkpoint can be reset too."""
    p = state_path()
    missing = f"{app}/{name}: no stored position"
    if not p.exists():
        return missing
    with exclusive_file_lock(p.with_suffix(".lock"), timeout=5):
        state = read_checkpoint(p)
        if (
            state
            and state.get("app")
            and state.get("playbook")
            and not _owned(state, app, name)
        ):
            return missing
        try:
            p.unlink()
        except FileNotFoundError:
            return missing
    return f"{app}/{name}: position cleared — the next step starts the route over"


def position(spec: Playbook, state: dict, staged: list[str] | None = None) -> Position:
    """`staged` is the virtual thread's queue; read here when the caller
    has not already."""
    idx = position_index(state, len(spec.nodes))
    return Position(
        app=spec.app,
        name=spec.name,
        idx=idx,
        node=str(state.get("label") or node_label(spec, idx)),
        values=dict(state.get("values") or {}),
        outputs=dict(state.get("outputs") or {}),
        awaiting=bool(state.get("awaiting")),
        quoted=state.get("quoted"),
        consented=state.get("consented"),
        currency=state.get("currency"),
        staged=list(vthread.load().staged if staged is None else staged),
    )


def status(app: str, name: str) -> Position | None:
    """The stored position, or None when the next step starts the route."""

    state = load_state(app, name)
    if state is None:
        return None
    spec, _pack = load_spec(app, name)
    try:
        return position(spec, state)
    except (KeyError, TypeError, ValueError, OverflowError) as e:
        raise PlaybookError(
            f"Invalid saved position. Use --reset to start over. {e}"
        ) from e


def catalog() -> list[dict]:
    """Every pack that has playbooks, each playbook with its inputs,
    its route, and its stored position — the studio panel's whole
    model, JSON-shaped. A pack that fails to load reports its error
    instead of hiding."""
    from physiclaw.conductor.load.pack import list_apps, load_pack, scan_playbooks

    stored = read_state()
    error = _checkpoint_error() if stored is None and state_path().exists() else None
    staged = list(vthread.load().staged)
    packs: list[dict] = []
    for app in list_apps():
        try:
            pack = load_pack(app)
        except Exception as e:
            packs.append({"app": app, "error": str(e), "playbooks": []})
            continue
        entries: list[dict] = []
        for entry in scan_playbooks(app, pack):
            item: dict = {
                "name": entry.name,
                "enabled": bool(entry.spec and entry.spec.enabled),
                "error": entry.error,
            }
            spec = entry.spec
            if spec is not None:
                item["description"] = spec.description
                item["inputs"] = [_input_item(i) for i in spec.inputs]
                item["nodes"] = [n.to_dict() for n in route(spec)]
                state = _owned(stored, app, entry.name)
                item["position"] = None
                if error:
                    item["position_error"] = error
                elif state:
                    try:
                        item["position"] = position(spec, state, staged).to_dict()
                    except (KeyError, TypeError, ValueError, OverflowError) as e:
                        # Keep the playbook selectable so Reset can recover it.
                        # Never discard a cursor or silently restart its actions.
                        item["position_error"] = (
                            f"Saved position is invalid: {e}. Use Reset to start over."
                        )
            entries.append(item)
        if entries:
            packs.append({"app": app, "playbooks": entries})
    return packs


def _input_item(i: MacroInput) -> dict:
    return {
        "name": i.name,
        "description": i.description,
        "default": i.default,
        "example": i.example,
    }


# ---------- one step ----------


@dataclass(frozen=True)
class StepResult:
    """What a step ended as, where the walk stands, and the one line a
    skin prints."""

    outcome: str
    message: str
    position: Position | None  # None once the walk completed

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome,
            "message": self.message,
            "position": self.position.to_dict() if self.position else None,
        }


async def step(
    app: str,
    name: str,
    mcp: McpCaller,
    *,
    values: dict[str, str] | None = None,
    at: str | None = None,
    to: str | None = None,
    outputs: dict[str, str] | None = None,
    reply: str | None = None,
    start_at: str = "",
    stop_after: str = "",
    emit: Emit,
    emit_warn: Emit | None = None,
    verbose: bool = False,
    observe: Observe | None = None,
    raw: bool = False,
    on_exchange: OnExchange | None = None,
) -> StepResult:
    """Rebuild the walk at its stored position, run one node (or up to
    `to`, `end` for the route's end), persist where it stands, and say
    what happened. `values` are a fresh walk's inputs (refused mid-walk:
    reset to start over); `at` puts the cursor on a node first; `outputs`
    seed a pure-text agent's answer, and the cursor fast-forwards past
    the settled prefix so no call fires for it (an explicit `at` wins);
    `reply` stages the user's next reply (for the boot, the request the
    thread shows); `start_at`/`stop_after` narrow
    the first macro of this invocation to a step range. `mcp` is an
    open client with `call_tool`; `emit` receives every progress line,
    `emit_warn` the readiness advisories, `observe(call, blocks)` every
    real result before the virtual channel rewrites it; `raw` emits
    every model round-trip as sent and received, and `on_exchange`
    receives each one as a record (`exchange.exchanges`).
    Raises PlaybookError on a bad ref, node, or input."""
    from physiclaw.conductor.drive import activation, build
    from physiclaw.conductor.drive import setup as conductor_setup
    from physiclaw.conductor.load import channel as channel_mod
    from physiclaw.conductor.route import lints
    from physiclaw.debug.interceptor import FakeChannel

    emit_warn = emit_warn or emit
    spec, pack = load_spec(app, name)
    # Refuse invalid targets before resetting the script or staging a reply.
    at_idx = node_index(spec, at) if at is not None else None
    to_idx = None
    if to is not None:
        to_idx = len(spec.nodes) if to == "end" else node_index(spec, to)
    channel = channel_mod.load_channel()
    # The boot's menu of enabled playbooks: every pack on disk, read
    # once per invocation rather than per node built.
    menu = activation.activation_for(channel) if spec.activates else None
    state = load_state(app, name)
    start_idx = position_index(state, len(spec.nodes)) if state else 0
    if at_idx is not None:
        start_idx = at_idx
    if to_idx is not None and start_idx > to_idx:
        raise PlaybookError(f"the starting position is already past {to!r}")
    if state is None:
        # A new walk's position at the route top — `Program.state`, the
        # one projection, off a program that never advanced.
        state = build.build_program(
            spec,
            pack,
            resolve_inputs(spec, values or {}),
            channel,
            dry=True,
            activation=menu,
        ).state()
        for line in lints.walk_warnings(spec, pack):
            emit_warn(line)
        # The virtual thread opens with the user's words — the playbook's
        # first declared input, the one the boot fills from the message —
        # so an ask's reply reading has a thread. The boot has no inputs
        # and reads the thread first: `--reply` IS the user's message
        # there, staged for its opening read.
        said = (
            str(state["values"].get(spec.inputs[0].name) or "") if spec.inputs else ""
        )
        if not said and reply is not None and spec.activates:
            said, reply = reply, None
        vthread.seed(said or f"(stepping {app}/{name})", [])
        emit(
            "user channel is virtual while stepping: an ask reads the reply you "
            "stage (its send still runs on the phone)"
        )
    elif values:
        raise PlaybookError(
            "inputs are fixed for a walk in progress — reset to start over"
        )
    if not isinstance(state.get("outputs"), dict) or not isinstance(
        state.get("values"), dict
    ):
        raise PlaybookError("Invalid saved playbook data. Use --reset to start over.")
    state["outputs"].update(outputs or {})
    if at_idx is not None:
        # A jump abandons whatever the cursor was holding — an ask left
        # awaiting its reply (`Gate.abandon_ask` says what goes and what
        # stays) — and forgets the jumped-to node's own recorded answer,
        # so a re-run really re-runs it (the walk starts past any
        # SETTLED pure-text node).
        state["idx"] = at_idx
        # …including the round it was in. The stored offset is read
        # against whatever run the new index lands on, so leaving it
        # behind seats the cursor INSIDE that run at the old node —
        # a jump backwards onto `run: checkout` would reopen its
        # payment move, with the consent an abandoned ask keeps.
        state["round"] = None
        try:
            gate = Gate.from_suspended(state)
        except (TypeError, ValueError) as e:
            raise PlaybookError(
                f"Invalid saved gate. Use --reset to start over. {e}"
            ) from e
        state.update(gate.abandon_ask().to_suspended())
        state["outputs"] = {
            k: v for k, v in state["outputs"].items() if not k.startswith(f"{at}.")
        }
    fake = FakeChannel()
    opts = {k: v for k, v in (("start_at", start_at), ("stop_after", stop_after)) if v}
    first = True
    while True:
        try:
            program = build.build_program(
                spec,
                pack,
                state["values"],
                channel,
                position=state,
                dry=True,
                activation=menu,
            )
        except (KeyError, TypeError, ValueError, OverflowError) as e:
            raise PlaybookError(
                f"Invalid saved position. Use --reset to start over. {e}"
            ) from e
        if first and reply is not None:
            vthread.stage([reply])
        program.step_one = True
        program.step_through = to_idx
        registry = conductor_setup.walk_registry(program, channel)
        emit(f"node {program.course.label()}")
        outcome = await rehearsal.walk(
            program,
            registry,
            mcp,
            emit=emit,
            transform=lambda call, blocks: fake.intercept(
                call, "physiclaw.playbook", blocks
            ),
            macro_opts=opts,
            verbose=verbose,
            observe=observe,
            raw=raw,
            on_exchange=on_exchange,
            unlock=first,  # the lock-screen preamble once per invocation
        )
        first = False
        opts = {}  # a step range narrows the first node's macro only
        if program.outcome == "completed":
            reset(app, name)
            return StepResult(
                COMPLETED, f"{app}/{name}: playbook complete — position cleared", None
            )
        # The projection is whole wherever the walk stopped — an ask
        # awaiting its reply, the cursor after a pause or a handover.
        state = program.state()
        save_state(state)
        here = position(spec, state)
        if outcome == rehearsal.WALK_SUSPENDED:
            return StepResult(
                SUSPENDED,
                f"ask sent — waiting for the reply at {here.node}: stage one and "
                "step again",
                here,
            )
        if outcome != rehearsal.WALK_PAUSED:
            return StepResult(
                STOPPED,
                f"{outcome}; position kept at {here.node} — fix, then step again",
                here,
            )
        if to_idx is None or here.idx > to_idx:
            return StepResult(PAUSED, f"paused — next node is {here.node}", here)


# ---------- macros: one gesture at a time ----------


def _macro_item(name: str, source: str, spec: Macro | None, error: str | None) -> dict:
    item: dict = {
        "name": name,
        "source": source,
        "enabled": bool(spec and spec.live),
        "error": error,
    }
    if spec is not None:
        item["description"] = spec.description
        item["inputs"] = [_input_item(i) for i in spec.inputs]
        item["steps"] = [
            {"name": st.name, "tool": st.tool, "detail": _step_detail(st)}
            for st in spec.steps
        ]
    return item


def _step_detail(st: MacroStep) -> str:
    """The one thing to show beside a step: its target label, its text,
    its wait, or a jump line's mark."""
    args = getattr(st, "args", None) or {}
    label = args.get("label") or args.get("text")
    if isinstance(label, list):
        label = " / ".join(map(str, label))
    if label:
        return str(label)
    return st.object  # a wait's seconds, a jump line's mark


def _pack_macros(app: str) -> tuple[dict[str, Macro], dict[str, str]]:
    """A pack's macros under their qualified names — directory macros
    and every playbook's inline bodies, what a walk of that pack can
    dispatch — and the directory macros that failed to parse, by the
    same names. Raises MacroError when the pack itself does not load."""
    from physiclaw.conductor.load.pack import load_pack

    try:
        pack = load_pack(app)
    except (SpecError, OSError) as e:
        raise MacroError(f"pack {app!r}: {e}") from e
    errors = {qualified_macro(app, n): e for n, e in pack.macro_errors.items()}
    return qualified_all(app, pack), errors


def macro_catalog() -> list[dict]:
    """Every macro a rehearsal can run by name: the user's own, then each
    pack's under `app/name` — with inputs and steps, the Macro tab's
    whole model. A pack or macro that fails to load reports its error."""
    from physiclaw.conductor.load.pack import list_apps
    from physiclaw.macros import store as macro_store

    out = [_macro_item(e.name, "user", e.spec, e.error) for e in macro_store.scan()]
    for app in list_apps():
        try:
            macros, errors = _pack_macros(app)
        except MacroError as e:
            out.append(_macro_item(app, app, None, str(e)))
            continue
        out.extend(
            _macro_item(name, app, spec, None) for name, spec in sorted(macros.items())
        )
        out.extend(
            _macro_item(name, app, None, err) for name, err in sorted(errors.items())
        )
    return out


def find_macro(name: str) -> Macro:
    """The macro a name addresses: a user macro's directory name, or a
    pack macro's qualified `app/name` (an inline body is
    `app/<playbook>.<move>`). Raises MacroError, naming the reason."""
    from physiclaw.macros import store as macro_store

    app = macro_app(name)
    if app:
        macros, errors = _pack_macros(app)
        spec = macros.get(name)
        if spec is None:
            if name in errors:
                raise MacroError(f"{name}: {errors[name]}")
            raise MacroError(
                f"no macro {name!r} in pack {app!r}; it has: "
                f"{', '.join(sorted(macros)) or '(none)'}"
            )
        return spec
    for e in macro_store.scan():
        if e.name == name:
            if e.spec is None:
                raise MacroError(f"{name}: {e.error}")
            return e.spec
    raise MacroError(f"no macro named {name!r}")


async def run_macro(
    spec: Macro,
    values: dict[str, str],
    mcp: McpCaller,
    *,
    start_at: str = "",
    stop_after: str = "",
    emit: Emit,
    observe: Observe | None = None,
    caller: str = "cli",
    record_as: str = "",
) -> dict:
    """Run a macro's step range through the macro runner — no page
    checks, the runner's own guards only — emitting its header and step
    log, and showing `observe` the result view. Returns {ok, message,
    run_id}. Pass the requested qualified name as `record_as` for pack
    macros, so history and observations retain their namespace. Defaults
    to the spec's name for standalone macros.
    Raises MacroError before any gesture on bad inputs or an
    unknown step handle (recorded as bad_input by the runner)."""
    from physiclaw.common import gesture_vocab, verdict
    from physiclaw.macros import runner as macro_runner

    name = record_as or spec.name
    result = await macro_runner.run_and_record(
        spec,
        values,
        mcp,
        caller=caller,
        start_at=start_at,
        stop_after=stop_after,
        record_as=name,
    )
    text = verdict.action_text(result.blocks)
    lines = exchange.result_lines(text, False)
    for line in lines:
        emit(line)
    if observe is not None:
        observe(
            ToolCall(
                id="macro", name=gesture_vocab.RUN_MACRO, arguments={"name": name}
            ),
            result.blocks,
        )
    return {
        "ok": result.ok,
        "message": lines[0] if lines else f"macro {name}: no result",
        "run_id": result.run_id,
    }
