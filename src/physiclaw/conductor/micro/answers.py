"""Validate a model reply against the answer choices and tool arguments allowed for
its call.
"""

from collections.abc import Callable, Mapping

from physiclaw.common.bbox import parse_box
from physiclaw.common.text import json_span
from physiclaw.conductor.micro.calltable import SPECS, macro_key
from physiclaw.conductor.micro.decision import PARSE_TASK
from physiclaw.conductor.spec.calls import (
    ACTION,
    ACTION_WORDS,
    ARGS,
    AT,
    DIRECTION,
    LABEL,
    NAME,
    SCROLL_ARMS,
    TOOL_ARGS,
)


def parse_reply(
    text: str, allowed: tuple[str, ...], call: str = PARSE_TASK
) -> tuple[tuple[str, str, float, dict[str, object]] | None, str]:
    """Return a validated reply and an empty error string, or None and a repair
    message.

    The reply contains the selected word, reason, confidence, and parsed object.
    Action replies must also satisfy the selected tool's argument rules.
    """
    obj = json_span(text, "{", "}")
    if not isinstance(obj, dict):
        return None, "no JSON object found"
    field = SPECS[call].field
    word = obj.get(field)
    if not isinstance(word, str) or word not in allowed:
        return None, f"{field} must be exactly one of the allowed values"
    if field == ACTION:
        if word not in ACTION_WORDS:
            return None, f"{field} must be exactly one of the allowed values"
        args = obj.get(ARGS, {})
        if not isinstance(args, dict):
            return None, f'"{ARGS}" must be an object with the tool\'s arguments'
        err = _check_action(word, args, allowed)
        if err:
            return None, err
    reason = obj.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None, "a non-empty reason is required"
    confidence = obj.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        # Compare before converting: JSON integers can exceed float range.
        # They are invalid replies to repair, not provider failures.
        or not 0 <= confidence <= 1
    ):
        return None, "confidence must be a number between 0 and 1"
    return (word, reason.strip(), float(confidence), obj), ""


# Each argument's hint (the repair message's words, beside the legend's)
# and its check — "" when the value fits, MISSING when it is absent or
# not even the right shape, else why not. `_check_action` walks a
# tool's `TOOL_ARGS` through this table, so a new argument gets its
# validation the moment it is named.
MISSING = "missing"


def _check_label(value: object, allowed: tuple[str, ...]) -> str:
    return "" if isinstance(value, str) and value.strip() else MISSING


def _check_box(value: object, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, list):
        return MISSING
    try:
        parse_box(value)  # the engine's own rules, bools refused
    except ValueError as e:
        return str(e)
    return ""


def _check_direction(value: object, allowed: tuple[str, ...]) -> str:
    return "" if isinstance(value, str) and value in SCROLL_ARMS else MISSING


def _check_macro(value: object, allowed: tuple[str, ...]) -> str:
    return "" if isinstance(value, str) and macro_key(value) in allowed else MISSING


_ARG_CHECKS: dict[str, tuple[str, Callable[[object, tuple[str, ...]], str]]] = {
    LABEL: (
        "what the box is — its on-screen text, or a short description",
        _check_label,
    ),
    AT: ("a box [left, top, right, bottom]", _check_box),
    DIRECTION: ('"down" or "up"', _check_direction),
    NAME: ("a granted macro name", _check_macro),
}


def _check_action(
    action: str, args: Mapping[str, object], allowed: tuple[str, ...]
) -> str:
    """A tool call's args against its tool: every key `TOOL_ARGS` lists,
    present and fitting. Extra keys are ignored. "" when the args fit."""
    for key in TOOL_ARGS.get(action, ()):
        hint, check = _ARG_CHECKS[key]
        err = check(args[key], allowed) if key in args else MISSING
        if err == MISSING:
            return f"{action} needs args.{key}: {hint}"
        if err:
            return err
    return ""
