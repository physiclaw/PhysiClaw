"""Rehearse playbook nodes and save the debugger's position in debug/walk.json.

A handover keeps the cursor for a retry. Completion clears it. The runtime uses
a separate suspension file. Sends can reach real chats even with scripted replies.
"""

from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NotRequired, TypedDict

from physiclaw.common import paths
from physiclaw.common.logger import write_json_atomic
from physiclaw.conductor.drive import rehearsal
from physiclaw.conductor.drive.hooks import Emit, McpCaller, Observe, OnExchange
from physiclaw.conductor.load.pack import load_spec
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
from physiclaw.conductor.spec.pack import qualified_macro
from physiclaw.conductor.walk.course import Course
from physiclaw.conductor.walk.gate import Gate
from physiclaw.conductor.walk.suspension import (
    Checkpoint,
    checkpoint_owner,
    is_string_map,
    position_index,
    read_checkpoint,
    read_position,
    saved_record,
)
from physiclaw.debug import thread as vthread
from physiclaw.port.locks import FileLockBusy, exclusive_file_lock

STATE_FILENAME = "walk.json"

PAUSED = "paused"
SUSPENDED = "suspended"
STOPPED = "stopped"
COMPLETED = "completed"

KIND_START = "start"
KIND_DO = "do"
KIND_AGENT = "agent"
KIND_ASK = "ask"
KIND_TELL = "tell"
KIND_SELECT = "select"
KIND_RUN = "run"


def state_path() -> Path:
    return paths.debug_dir() / STATE_FILENAME


@dataclass(frozen=True)
class NodeInfo:
    """A route node as shown in Studio, with the qualified macro name if applicable."""

    id: str
    kind: str
    enter: str = ""
    verify: str = ""
    irreversible: str | None = None
    macro: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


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
    for index, candidate in enumerate(spec.nodes):
        if candidate.id == node:
            return index
    ids = ", ".join(n.id for n in spec.nodes)
    raise PlaybookError(f"no node {node!r} in {spec.app}/{spec.name}; nodes: {ids}")


def node_label(spec: Playbook, idx: int) -> str:
    """Return the walk's display label for the given route index."""
    course = Course(spec)
    course.skip_to(idx)
    return course.label()


@dataclass(frozen=True)
class Position:
    """A saved playbook position and the replies currently staged for it."""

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

    def to_dict(self) -> dict[str, object]:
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


def read_state() -> dict[str, object] | None:
    """Return the saved position for any playbook, or None if it cannot be read."""
    return read_position(state_path())


def _checkpoint_error() -> str:
    owner = checkpoint_owner(read_checkpoint(state_path()))
    where = f" for {owner[0]}/{owner[1]}" if owner else ""
    return f"Cannot read the saved position{where}. Use --reset to start over."


def load_state(app: str, name: str) -> dict[str, object] | None:
    """Return this playbook's position. An unreadable checkpoint requires an explicit reset."""
    saved = read_state()
    if saved is None and state_path().exists():
        raise PlaybookError(_checkpoint_error())
    return saved if checkpoint_owner(saved) == (app, name) else None


@contextmanager
def _position_lock() -> Iterator[None]:
    """Reserve the saved cursor before any step can act on it."""
    with ExitStack() as stack:
        try:
            stack.enter_context(exclusive_file_lock(state_path().with_suffix(".lock")))
        except FileLockBusy as exc:
            raise PlaybookError(
                "The playbook stepper is busy. Try again when it finishes."
            ) from exc
        yield


def save_state(state: Checkpoint) -> None:
    with _position_lock():
        write_json_atomic(state_path(), state)


def reset(app: str, name: str) -> str:
    """Clear this playbook's position unless a step is in progress."""
    with _position_lock():
        return _reset_locked(app, name)


def _reset_locked(app: str, name: str) -> str:
    p = state_path()
    owner = checkpoint_owner(read_checkpoint(p))
    missing = f"{app}/{name}: no stored position"
    if owner and owner != (app, name):
        return missing
    try:
        p.unlink()
    except FileNotFoundError:
        return missing
    return f"{app}/{name}: position cleared — the next step starts the route over"


def position(
    spec: Playbook, state: Mapping[str, object], staged: Iterable[str] | None = None
) -> Position:
    """Describe the saved cursor using the supplied replies or the current thread."""
    idx = position_index(state, len(spec.nodes))
    # A position preview can be a partial checkpoint without revision history.
    gate = Gate.from_suspended({"revisions_by_run": {}, **state})
    return Position(
        app=spec.app,
        name=spec.name,
        idx=idx,
        node=str(state.get("label") or node_label(spec, idx)),
        values=saved_record(state.get("values", {})),
        outputs=saved_record(state.get("outputs", {})),
        awaiting=gate.awaiting,
        quoted=gate.quoted,
        consented=gate.consented,
        currency=gate.currency,
        staged=vthread.load().staged if staged is None else list(staged),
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


class PlaybookItem(TypedDict):
    name: str
    enabled: bool
    error: str | None
    description: NotRequired[str]
    inputs: NotRequired[list[dict[str, str | None]]]
    nodes: NotRequired[list[dict[str, str | None]]]
    position: NotRequired[dict[str, object] | None]
    position_error: NotRequired[str]


class PackItem(TypedDict):
    app: str
    playbooks: list[PlaybookItem]
    error: NotRequired[str]


def catalog() -> list[PackItem]:
    """List playbooks with their inputs, route nodes, and saved position for Studio.

    Include load and position errors so a damaged entry remains visible.
    """
    from physiclaw.conductor.load.pack import list_apps, load_pack, scan_playbooks

    stored = read_state()
    owner = checkpoint_owner(stored)
    error = _checkpoint_error() if stored is None and state_path().exists() else None
    packs: list[PackItem] = []
    for app in list_apps():
        try:
            pack = load_pack(app)
        except Exception as e:
            packs.append({"app": app, "error": str(e), "playbooks": []})
            continue
        entries: list[PlaybookItem] = []
        for entry in scan_playbooks(app, pack):
            item: PlaybookItem = {
                "name": entry.name,
                "enabled": bool(entry.spec and entry.spec.enabled),
                "error": entry.error,
            }
            spec = entry.spec
            if spec is not None:
                item["description"] = spec.description
                item["inputs"] = [asdict(i) for i in spec.inputs]
                item["nodes"] = [n.to_dict() for n in route(spec)]
                state = stored if owner == (app, entry.name) else None
                item["position"] = None
                if error:
                    item["position_error"] = error
                elif state:
                    try:
                        item["position"] = position(spec, state).to_dict()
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


@dataclass(frozen=True)
class StepResult:
    """A rehearsal outcome, its display message, and any remaining position."""

    outcome: str
    message: str
    position: Position | None  # None once the walk completed

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "message": self.message,
            "position": self.position.to_dict() if self.position else None,
        }


def _jump_to(
    state: dict[str, object], outputs: Mapping[str, str], index: int, node_id: str
) -> None:
    """Reopen the target node without carrying over a pending ask or nested round."""
    try:
        gate = Gate.from_suspended(state)
    except (TypeError, ValueError) as e:
        raise PlaybookError(
            f"Invalid saved gate. Use --reset to start over. {e}"
        ) from e
    state.update(gate.abandon_ask().to_suspended())
    state["idx"] = index
    # A round offset belongs to its original nested playbook.
    state["round"] = None
    prefix = f"{node_id}."
    state["outputs"] = {k: v for k, v in outputs.items() if not k.startswith(prefix)}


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
    """Run one playbook node, or continue through the named target or the end of the route.

    Inputs are fixed when a walk starts. Seeded outputs can skip settled nodes.
    An explicit jump reopens the target node. A reply is staged unless a fresh boot
    playbook needs it as the opening message.

    The macro range applies only to the first node's first macro. Observers see real
    results before scripted replacements. Progress, warnings, and model exchanges
    go to the supplied callbacks. A competing step or reset raises PlaybookError.
    """
    from physiclaw.conductor.drive import activation, build
    from physiclaw.conductor.drive import setup as conductor_setup
    from physiclaw.conductor.load import channel as channel_mod
    from physiclaw.conductor.route import lints
    from physiclaw.debug.interceptor import FakeChannel

    with _position_lock():
        emit_warn = emit_warn or emit
        spec, pack = load_spec(app, name)
        # Refuse invalid targets before resetting the script or staging a reply.
        at_idx = node_index(spec, at) if at is not None else None
        to_idx = None
        if to is not None:
            to_idx = len(spec.nodes) if to == "end" else node_index(spec, to)
        channel = channel_mod.load_channel()
        menu = activation.activation_for(channel) if spec.activates else None
        state = load_state(app, name)
        start_idx = position_index(state, len(spec.nodes)) if state else 0
        if at_idx is not None:
            start_idx = at_idx
        if to_idx is not None and start_idx > to_idx:
            raise PlaybookError(f"the starting position is already past {to!r}")
        if state is None:
            initial = build.build_program(
                spec,
                pack,
                resolve_inputs(spec, values or {}),
                channel,
                dry=True,
                activation=menu,
            ).state()
            state = dict(initial)
            for line in lints.walk_warnings(spec, pack):
                emit_warn(line)
            # A fresh boot reads its request from the thread before it has any inputs.
            said = (
                str(initial["values"].get(spec.inputs[0].name) or "")
                if spec.inputs
                else ""
            )
            if not said and reply is not None and spec.activates:
                said, reply = reply, None
            vthread.seed(said or f"(stepping {app}/{name})", [])
            emit(
                "Sends run on the phone and can reach the real chat. "
                "Stage a reply for the playbook to read."
            )
        elif values:
            raise PlaybookError(
                "inputs are fixed for a walk in progress — reset to start over"
            )
        saved_outputs, inputs = state.get("outputs"), state.get("values")
        if not is_string_map(saved_outputs) or not is_string_map(inputs):
            raise PlaybookError(
                "Invalid saved playbook data. Use --reset to start over."
            )
        saved_outputs.update(outputs or {})
        if at_idx is not None:
            _jump_to(state, saved_outputs, at_idx, spec.nodes[at_idx].id)
        fake = FakeChannel()
        opts = {
            k: v for k, v in (("start_at", start_at), ("stop_after", stop_after)) if v
        }
        cursor: Mapping[str, object] = state
        first = True
        while True:
            try:
                program = build.build_program(
                    spec,
                    pack,
                    inputs,
                    channel,
                    position=cursor,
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
                _reset_locked(app, name)
                return StepResult(
                    COMPLETED,
                    f"{app}/{name}: playbook complete — position cleared",
                    None,
                )
            cursor = program.state()
            write_json_atomic(state_path(), cursor)
            here = position(spec, cursor)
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
