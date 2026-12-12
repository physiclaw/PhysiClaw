"""Resolve declared macro inputs and substitute their values into step arguments."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from physiclaw.macros.model import MacroError
from physiclaw.macros.template import fill


class _InputDecl(Protocol):
    """The name and optional default needed to resolve a macro or playbook input."""

    @property
    def name(self) -> str: ...
    @property
    def default(self) -> str | None: ...


class _HasInputs(Protocol):
    @property
    def inputs(self) -> Sequence[_InputDecl]: ...


def resolve_inputs(spec: _HasInputs, provided: Mapping[str, object]) -> dict[str, str]:
    """Return the declared inputs with supplied strings taking precedence over
    defaults.

    Unknown names, non-string supplied values, and missing required inputs raise
    MacroError before any steps run.
    """
    declared = {i.name: i for i in spec.inputs}
    unknown = sorted(map(str, provided.keys() - declared.keys()))
    if unknown:
        raise MacroError(
            f"unknown input(s): {', '.join(unknown)}. "
            f"Declared: {', '.join(sorted(declared)) or '(none)'}"
        )
    values: dict[str, str] = {}
    for inp in spec.inputs:
        if inp.name in provided:
            value = provided[inp.name]
            if not isinstance(value, str):
                raise MacroError(f"input {inp.name!r} must be a string")
            values[inp.name] = value
        elif inp.default is not None:
            values[inp.name] = inp.default
        else:
            raise MacroError(f"missing required input {inp.name!r}")
    return values


def substitute(args: Mapping[str, object], values: dict[str, str]) -> dict[str, object]:
    """Return step arguments with placeholders filled in string values, including
    those nested in lists and mappings.
    """
    return {k: _fill(v, values) for k, v in args.items()}


def _fill(value: object, values: dict[str, str]) -> object:
    if isinstance(value, str):
        return fill(value, values)
    if isinstance(value, list):
        return [_fill(v, values) for v in value]
    if isinstance(value, dict):
        # Traverse mappings just as parse._check_placeholders does, or nested
        # placeholders survive validation but replay literally.
        return {k: _fill(v, values) for k, v in value.items()}
    return value
