"""Choose which playbook, if any, should run when the agent wakes.

A saved checkpoint takes precedence over task selection. If it cannot be resumed,
this wake skips the boot playbook to avoid repeating earlier actions.
"""

import logging

from physiclaw.conductor.drive.activation import activation_for, activation_from
from physiclaw.conductor.drive.build import build_program
from physiclaw.conductor.drive.hooks import Emit
from physiclaw.conductor.load import scaffold
from physiclaw.conductor.load.channel import load_channel
from physiclaw.conductor.load.pack import discover, load_spec
from physiclaw.conductor.route import lints
from physiclaw.conductor.spec.channel import Channel
from physiclaw.conductor.spec.live import require_live
from physiclaw.conductor.spec.model import resolve_inputs
from physiclaw.conductor.walk import suspension
from physiclaw.conductor.walk.program import Program
from physiclaw.contract.plugin import EventSink
from physiclaw.macros.model import Macro

log = logging.getLogger(__name__)


def load_suspended(
    channel: Channel | None = None, events: EventSink | None = None
) -> Program | None:
    """Resume once on any wake. Preserve incompatible checkpoints for inspection.
    `channel` lets callers reuse a channel they already hold. Otherwise
    it loads only after the saved playbook is confirmed live."""
    try:
        saved = suspension.claim_suspended()
    except OSError:
        log.warning("Could not reserve the saved playbook for resume", exc_info=True)
        return None
    if saved is None:
        return None
    try:
        data = suspension.read_suspended(saved)
        owner = suspension.checkpoint_owner(data)
        if owner is None:
            raise ValueError("invalid saved playbook owner")
        spec, pack = load_spec(*owner)
        require_live(spec, pack)
        values = data.get("values") or {}
        if not isinstance(values, dict):
            raise ValueError("invalid saved playbook inputs")
        program = build_program(
            spec,
            pack,
            {str(k): str(v) for k, v in values.items()},
            channel if channel is not None else load_channel(load_boot=False),
            suspended=data,
            events=events,
        )
    except Exception as e:
        log.warning(
            "Cannot resume saved playbook (%s). Checkpoint retained at %s",
            e,
            saved,
            extra={
                "console_message": f"Cannot resume saved playbook. Check {saved} before restarting."
            },
        )
        return None
    try:
        saved.unlink()
    except OSError:
        log.warning("Could not remove consumed checkpoint %s", saved, exc_info=True)
    return program


def walk_registry(program: Program, channel: Channel | None) -> dict[str, Macro]:
    """Return the qualified macro handlers for the program's pack and its user channel."""
    registry: dict[str, Macro] = {}
    if channel is not None:
        registry.update(channel.macros)
    registry.update(program.pack_macros)
    return registry


def session_setup(
    events: EventSink | None = None,
) -> tuple[Program | None, dict[str, Macro]]:
    """Return the program for this wake, if any, and its private macro registry.

    A resumed program needs only its pack and channel macros. The boot can select
    any live playbook, so its registry also includes discovered pack macros. A
    failed resume returns no program and an empty registry.
    """
    if suspension.suspended_path().exists():
        program = load_suspended(events=events)
        if program is None:
            # A fresh boot could repeat actions from an unreadable checkpoint.
            return None, {}
        return program, walk_registry(program, program.channel)
    found = discover()
    log.debug("Playbooks on disk: %s", ", ".join(found.roster) or "none")
    # The optional channel is still loaded for the hidden registry, but
    # missing setup matters to the user only when a live playbook needs it.
    channel = load_channel(warn=bool(found.entries))
    hidden: dict[str, Macro] = {}
    if channel is not None:
        hidden.update(channel.macros)
        if channel.boot is not None:
            # The boot may activate any playbook, so every pack's hands
            # are the conductor's to dispatch (and hidden from the model).
            hidden.update(found.macros)

    def quiet(reason: str) -> tuple[None, dict[str, Macro]]:
        log.debug("Plain model session: %s", reason)
        return None, hidden

    # Report inactive playbooks before unused channel setup.
    if not found.roster:
        return quiet("no task pack on disk (`physiclaw playbooks init <app>`)")
    if not found.entries:
        return quiet("no live playbook — none of the roster above is enabled and valid")
    if channel is None:
        return quiet("no usable channel pack (`physiclaw playbooks init channel/<im>`)")
    if channel.boot is None:
        return quiet("the channel has no live boot (see above)")
    # The lock screen is matched by shape; `ensure_ios_pack` materializes
    # the OS declarations on first look so a device that prints a hint
    # gets the sharper belt without the user having run `playbooks init
    # ios`. Fail-open inside.
    scaffold.ensure_ios_pack()
    boot = build_program(
        channel.boot,
        channel.pack,
        {},
        channel,
        dry=True,  # the boot leaves no record: no runs row, no daily-log line
        activation=activation_from(found.entries, channel, events),
        events=events,
    )
    hidden.update(boot.pack_macros)  # a hand embedded in the boot route
    log.debug("Boot drives: offering %s", ", ".join(found.entries))
    return boot, hidden


def arm(
    app: str, name: str, values: dict[str, str], emit_warn: Emit, *, dry: bool = False
) -> "tuple[Program, dict[str, Macro]]":
    """Load, validate, and build the walk — no connection, no gesture.
    Raises PlaybookError/MacroError on a bad spec or bad inputs.
    Returns (program, registry) ready for `walk`; `dry` builds the
    walk the offline replay drives (it writes nothing)."""
    from physiclaw.conductor.drive import setup as conductor_setup
    from physiclaw.conductor.load import channel as channel_mod

    spec, pack = load_spec(app, name)
    values = resolve_inputs(spec, values)
    if not spec.enabled:
        emit_warn(f"{app}/{name} is disabled — rehearsing it anyway")
    for line in lints.walk_warnings(spec, pack):
        emit_warn(line)
    channel = channel_mod.load_channel()
    program = build_program(
        spec,
        pack,
        values,
        channel,
        dry=dry,
        activation=activation_for(channel) if spec.activates else None,
    )
    # The dispatch registry a real wake would arm — one spelling, shared
    # with `session_setup` (a gate's ask dispatches `channel/send`,
    # which is not this pack's macro).
    registry = conductor_setup.walk_registry(program, channel)
    return program, registry
