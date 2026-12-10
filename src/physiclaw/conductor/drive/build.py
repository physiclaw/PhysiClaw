"""Assemble a playbook program with its page matcher, step executors, and channel."""

from collections.abc import Mapping

from physiclaw.conductor.load import prints
from physiclaw.conductor.spec.channel import Channel
from physiclaw.conductor.spec.model import Playbook
from physiclaw.conductor.spec.pack import Pack, qualified_inline, qualified_pack
from physiclaw.conductor.steps.table import STEPS
from physiclaw.conductor.walk.program import Program
from physiclaw.conductor.walk.surface import Activator
from physiclaw.conductor.walk.thread import Thread
from physiclaw.contract.plugin import EventSink


def build_program(
    spec: Playbook,
    pack_: Pack,
    values: dict[str, str],
    channel: Channel | None,
    *,
    suspended: Mapping[str, object] | None = None,
    position: Mapping[str, object] | None = None,
    dry: bool = False,
    activation: Activator | None = None,
    events: "EventSink | None" = None,
    thread: "Thread | None" = None,
) -> "Program":
    """Build a program with the pack's macros and page definitions, OS pages, and step
    executors.

    A debugger position restores a cursor without the wake-time unlock available to
    a suspended program. Dry programs omit run and daily-log entries but can still
    emit events to a supplied sink.
    """
    return Program(
        steps=STEPS,
        spec=spec,
        values=values,
        pack_macros=qualified_pack(spec.app, pack_) | qualified_inline(spec.app, spec),
        prints=[*pack_.prints, *prints.os_prints()],
        channel=channel,
        suspended=suspended,
        position=position,
        landmarks=pack_.landmarks,
        dry=dry,
        activation=activation,
        events=events,
        thread=thread,
    )
