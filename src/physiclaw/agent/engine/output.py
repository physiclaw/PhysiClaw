"""Build the session's model-visible action catalog and validate proposed turns before
dispatch.

The local dispatcher may also have private handlers. Only eligible schemas enter
this catalog, and validation itself never executes a tool.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from typing import cast
from uuid import uuid4

from physiclaw.agent.engine.validator import (
    BRANCH_KEYWORDS,
    SCHEMA_TYPES,
    ValidationError,
    validate_arguments,
    validate_value,
)
from physiclaw.common import gesture_vocab as gv
from physiclaw.contract.decision import DecisionValue, decision_json, freeze_mapping
from physiclaw.contract.dto import AssistantMessage, FinishReason, ToolCall, ToolSchema
from physiclaw.contract.structured import OutputSpec
from physiclaw.contract.turn import TurnOutput

_COUNT_LIMITS = (
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minProperties",
    "maxProperties",
)
_KEYWORDS = frozenset(
    [
        "type",
        "enum",
        "const",
        "minimum",
        "maximum",
        *_COUNT_LIMITS,
        "items",
        "properties",
        "required",
        "additionalProperties",
        *BRANCH_KEYWORDS,
        "title",
        "description",
        "default",
        "examples",
        "deprecated",
    ]
)


def _check_constraints(schema: Mapping[str, object]) -> None:
    """Check the types of schema constraints before validating model output."""
    for key in _COUNT_LIMITS:
        count = schema.get(key, 0)
        if type(count) is not int or count < 0:
            raise ValueError(f"schema {key} must be a nonnegative integer")
    for key in ("minimum", "maximum"):
        if key in schema and type(schema[key]) not in (int, float):
            raise ValueError(f"schema {key} must be a number")
    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(k, str) for k in required):
        raise ValueError("schema required must be an array of property names")
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise ValueError("schema enum must be an array")


def _check_schema(schema: object) -> None:
    """Fail closed on constraints our validator cannot enforce."""
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict) or not _KEYWORDS.issuperset(schema):
        raise ValueError(f"unsupported action schema: {schema!r}")
    _check_constraints(schema)
    types = schema.get("type", [])
    if isinstance(types, str):
        types = [types]
    if (
        not isinstance(types, list)
        or ("type" in schema and not types)
        or any(not isinstance(t, str) or t not in SCHEMA_TYPES for t in types)
    ):
        raise ValueError("unsupported schema type")
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError("schema properties must be an object")
    for child in properties.values():
        _check_schema(child)
    for key in ("items", "additionalProperties"):
        if key in schema:
            _check_schema(schema[key])
    for key in BRANCH_KEYWORDS:
        if key not in schema:
            continue
        branches = schema[key]
        if not isinstance(branches, list) or not branches:
            raise ValueError(f"{key} must contain schema branches")
        for child in branches:
            _check_schema(child)


def _configure_sequence(tools: Mapping[str, ToolSchema]) -> None:
    """Derive each sequence action from the corresponding standalone tool schema.

    Each step describes the action. The sequence owns the observation mode.
    """
    branches = []
    for name in sorted(gv.PRESS_TOOLS | {gv.SWIPE, gv.SEND_TO_CLIPBOARD}):
        if name not in tools:
            continue
        schema = tools[name]["input_schema"]
        try:
            fields = schema["properties"]
            if name in gv.PRESS_TOOLS:
                argument_schema = fields["bbox"]
            elif name == gv.SEND_TO_CLIPBOARD:
                argument_schema = fields["text"]
            else:
                # Older recordings must round-trip with their original swipe schema.
                stroke = {key: fields[key] for key in gv.SWIPE_FIELDS if key in fields}
                argument_schema = schema
                if stroke != fields:
                    argument_schema = {
                        **schema,
                        "properties": stroke,
                        "additionalProperties": False,
                    }
        except (KeyError, TypeError) as error:
            raise ValueError(f"invalid {name} schema for sequence") from error
        branches.append(
            {
                "type": "object",
                "properties": {
                    gv.STEP_TOOL: {"const": name},
                    gv.STEP_ARG: argument_schema,
                },
                "required": [gv.STEP_TOOL, gv.STEP_ARG],
                "additionalProperties": False,
            }
        )
    if not branches:
        raise ValueError("sequence requires eligible gesture schemas")
    # The decoder expects every sequence to contain an array of actions.
    sequence = tools[gv.SEQUENCE]["input_schema"]
    required = sequence.get("required")
    properties = sequence.get("properties")
    actions = properties.get(gv.STEP_ACTIONS) if isinstance(properties, dict) else None
    if (
        not isinstance(required, list)
        or gv.STEP_ACTIONS not in required
        or not isinstance(actions, dict)
        or actions.get("type") not in ("array", ["array"])
    ):
        raise ValueError("invalid sequence actions schema: expected a required array")
    actions["items"] = {"oneOf": branches}


@dataclass(frozen=True, slots=True)
class ActionCatalog:
    """Frozen model-visible actions, shared by the schema and prompt index."""

    _tools: tuple[Mapping[str, DecisionValue], ...]
    max_scratchpad: int

    @classmethod
    def compile(
        cls,
        mcp_tools: Iterable[ToolSchema],
        local_tools: Iterable[ToolSchema],
        *,
        max_scratchpad: int,
    ) -> "ActionCatalog":
        if type(max_scratchpad) is not int or max_scratchpad < 0:
            raise ValueError("scratchpad limit must be a nonnegative integer")
        tools: dict[str, ToolSchema] = {}
        for tool in chain(mcp_tools, local_tools):
            name = tool.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("action name must be nonempty text")
            if name == "note":
                continue
            schema = tool.get("input_schema")
            if not isinstance(schema, dict) or schema.get("type", "object") != "object":
                raise ValueError("action input schema must describe an object")
            # Only sequence is rewritten before the catalog freezes every schema.
            tools[name] = deepcopy(tool) if name == gv.SEQUENCE else tool
        if not tools:
            raise ValueError("action catalog must not be empty")
        if gv.SEQUENCE in tools:
            _configure_sequence(tools)
        for tool in tools.values():
            _check_schema(tool["input_schema"])
        return cls(tuple(freeze_mapping(t) for t in tools.values()), max_scratchpad)

    @classmethod
    def from_recorded_schema(cls, schema: object) -> "ActionCatalog":
        """Rebuild the action catalog and reject schemas that no longer round-trip."""
        if not isinstance(schema, dict):
            raise ValueError("invalid recorded output schema")
        properties = schema["properties"]
        tools: list[ToolSchema] = []
        for branch in properties["action"]["oneOf"]:
            ((name, arguments),) = branch["properties"].items()
            arguments = dict(arguments)
            tools.append(
                {
                    "name": name,
                    "description": arguments.pop("description", ""),
                    "input_schema": arguments,
                }
            )
        catalog = cls.compile(
            tools, [], max_scratchpad=properties["scratchpad"]["maxLength"]
        )
        if catalog.schema != schema:
            raise ValueError("recorded output schema no longer matches the decoder")
        return catalog

    @property
    def tools(self) -> list[ToolSchema]:
        # Freezing and thawing the validated tools preserves each schema's keys.
        return cast(list[ToolSchema], decision_json(self._tools))

    @property
    def schema(self) -> dict[str, DecisionValue]:
        return {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Last result and next action; aim for 20 words or fewer.",
                },
                "scratchpad": {
                    "type": ["string", "null"],
                    "maxLength": self.max_scratchpad,
                },
                "action": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                t["name"]: {
                                    **t["input_schema"],
                                    "description": t.get("description", ""),
                                }
                            },
                            "required": [t["name"]],
                            "additionalProperties": False,
                        }
                        for t in self.tools
                    ]
                },
            },
            "required": ["summary", "scratchpad", "action"],
            "additionalProperties": False,
        }

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            json.dumps(self.schema, sort_keys=True).encode()
        ).hexdigest()

    def spec(self) -> OutputSpec[TurnOutput]:
        return OutputSpec("turn_output", self.schema, self.decode)

    def decode(self, value: object) -> TurnOutput:
        validate_value(value, self.schema)
        assert isinstance(value, dict)
        name, args = next(iter(value["action"].items()))
        # The envelope already validates the action schema; retain bbox geometry.
        validate_arguments(args, {})
        if name == gv.SEQUENCE:
            for step in args[gv.STEP_ACTIONS]:
                tool, arg = step[gv.STEP_TOOL], step[gv.STEP_ARG]
                if tool in gv.PRESS_TOOLS:
                    validate_arguments({"bbox": arg}, {})
                elif tool == gv.SWIPE:
                    validate_arguments(arg, {})
        try:
            return TurnOutput(value["summary"], value["scratchpad"], value["action"])
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    def lower(self, value: TurnOutput) -> AssistantMessage:
        # Revalidate even manually constructed DTOs at the conversion boundary.
        action = decision_json(value.action)
        checked = self.decode(
            {
                "summary": value.summary,
                "scratchpad": value.scratchpad,
                "action": action,
            }
        )
        name, arguments = next(iter(action.items()))
        assert isinstance(arguments, dict)
        note = {"summary": checked.summary}
        if checked.scratchpad is not None:
            note["scratchpad"] = checked.scratchpad
        return AssistantMessage(
            content="",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[
                ToolCall(f"note_{uuid4().hex}", "note", note),
                ToolCall(f"action_{uuid4().hex}", name, arguments),
            ],
        )
