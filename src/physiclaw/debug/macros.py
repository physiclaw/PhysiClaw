"""Look up macros for CLI and Studio rehearsals and present their execution results.

Pack macros retain their qualified names in observations and run history.
A macro rehearsal applies the macro's guards without a playbook's page checks.
"""

from dataclasses import asdict
from typing import NotRequired, TypedDict

from physiclaw.common.pack_format import entry_of
from physiclaw.conductor.drive import exchange
from physiclaw.conductor.drive.hooks import Emit, McpCaller, Observe
from physiclaw.conductor.load.pack import qualified_all
from physiclaw.conductor.spec.pack import macro_app, qualified_macro
from physiclaw.conductor.spec.specfile import SpecError
from physiclaw.contract.dto import ToolCall
from physiclaw.macros.model import Macro, MacroError
from physiclaw.macros.steps import GestureStep
from physiclaw.macros.steps import Step as MacroStep


class MacroItem(TypedDict):
    name: str
    source: str
    enabled: bool
    error: str | None
    description: NotRequired[str]
    inputs: NotRequired[list[dict[str, str | None]]]
    steps: NotRequired[list[dict[str, str]]]


class MacroResult(TypedDict):
    ok: bool
    message: str
    run_id: str


def _macro_item(
    name: str, source: str, spec: Macro | None, error: str | None
) -> MacroItem:
    item: MacroItem = {
        "name": name,
        "source": source,
        "enabled": bool(spec and spec.live),
        "error": error,
    }
    if spec is not None:
        item["description"] = spec.description
        item["inputs"] = [asdict(i) for i in spec.inputs]
        item["steps"] = [
            {"name": st.name, "tool": st.tool, "detail": _step_detail(st)}
            for st in spec.steps
        ]
    return item


def _step_detail(st: MacroStep) -> str:
    """Return the target label, text, or step object shown beside a gesture."""
    if not isinstance(st, GestureStep):
        return st.object
    args = st.args
    label = args.get("label") or args.get("text")
    if isinstance(label, list):
        label = " / ".join(map(str, label))
    if label:
        return str(label)
    return st.object


def macro_file_ref(app: str, name: str, playbook: str | None = None) -> str:
    """Return a macro file's rehearsal name. Child playbooks share the entry's files."""
    if playbook:
        name = f"{entry_of(playbook)}.{name}"
    return qualified_macro(app, name)


def _pack_macros(app: str) -> tuple[dict[str, Macro], dict[str, str]]:
    """Return a pack's directory and inline macros, plus parse errors, by qualified name.

    Raise MacroError if the pack cannot be loaded.
    """
    from physiclaw.conductor.load.pack import load_pack

    try:
        pack = load_pack(app)
    except (SpecError, OSError) as e:
        raise MacroError(f"pack {app!r}: {e}") from e
    macros = qualified_all(app, pack)
    errors = {macro_file_ref(app, n): e for n, e in pack.macro_errors.items()}
    for entry, files in pack.local.items():
        for name, error in files.macros.errors.items():
            errors[macro_file_ref(app, name, entry)] = error
    # An inline macro can share a rejected file's name. Show the macro
    # that rehearsal would run.
    return macros, {name: error for name, error in errors.items() if name not in macros}


def macro_catalog() -> list[MacroItem]:
    """List user and pack macros with their inputs, steps, and any load errors."""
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
    """Return a user macro by name or a pack macro by qualified name.

    Raise MacroError if the name cannot be found or its definition cannot be loaded.
    """
    from physiclaw.macros import store as macro_store

    app = macro_app(name)
    if app:
        macros, errors = _pack_macros(app)
        spec = macros.get(name)
        if spec is not None:
            return spec
        if name in errors:
            raise MacroError(f"{name}: {errors[name]}")
        raise MacroError(
            f"no macro {name!r} in pack {app!r}; it has: "
            f"{', '.join(sorted(macros)) or '(none)'}"
        )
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
) -> MacroResult:
    """Run the requested gesture range and return its success flag, message, and run ID.

    Emit the step log and pass the result blocks to the optional observer. Use
    record_as to retain a pack macro's qualified name in history and observations.
    Invalid inputs or step handles raise MacroError before any gesture runs.
    """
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
