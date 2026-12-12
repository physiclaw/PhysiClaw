"""Validate tool arguments before dispatch using the engine's supported JSON Schema
rules.

Checks cover types, object and array constraints, alternatives, enum and constant
values, lengths, and numeric bounds. Values are never coerced. Unknown types and
unsupported schema keywords are ignored.
"""

import math
from collections.abc import Mapping
from typing import Any, TypeGuard

from physiclaw.common.bbox import validate_bbox

type _Schema = Mapping[str, Any] | bool


class ValidationError(ValueError):
    """Raised when arguments don't match the schema. Caller converts this
    into an error ToolResult rather than executing the tool."""


_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}
SCHEMA_TYPES = frozenset(_TYPE_MAP)
BRANCH_KEYWORDS = ("anyOf", "oneOf", "allOf")


def _is_number(v: object) -> TypeGuard[int | float]:
    """Exclude booleans even though Python treats them as integers."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _matches_type(value: object, name: str) -> bool:
    py_type = _TYPE_MAP.get(name)
    if py_type is None:  # Preserve forward compatibility with unknown types.
        return True
    if name in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, py_type)


def _json_equal(left: object, right: object) -> bool:
    """JSON enums distinguish booleans from numbers, including inside containers."""
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def validate_arguments(args: object, schema: Mapping[str, Any]) -> None:
    """Raise ValidationError if the arguments are not an object or violate a supported
    schema rule.

    A supplied non-null top-level bbox must also be a valid normalized screen box.
    Nested fields named bbox receive only their declared schema checks.
    """
    if not isinstance(args, dict):
        raise ValidationError(
            f"arguments must be a JSON object, got {type(args).__name__}"
        )

    # Validate only the top-level gesture box here. Nested fields named bbox
    # may be unrelated metadata. Report geometry errors before schema errors.
    bbox = args.get("bbox")
    if bbox is not None:
        try:
            validate_bbox(bbox)
        except ValueError as e:
            raise ValidationError(str(e)) from e

    try:
        _check_value("", args, schema)
    except RecursionError as e:
        raise ValidationError("arguments or schema are too deeply nested") from e


def _check_object(
    key: str, value: Mapping[str, object], schema: Mapping[str, Any]
) -> None:
    size = len(value)
    if size < schema.get("minProperties", 0) or size > schema.get(
        "maxProperties", size
    ):
        raise ValidationError(f"{key or 'arguments'}: invalid number of properties")
    prefix = f"{key}." if key else ""
    properties = schema.get("properties") or {}
    required = schema.get("required") or []
    missing = sorted(prefix + name for name in required if name not in value)
    if missing:
        raise ValidationError(f"missing required argument(s): {', '.join(missing)}")
    additional = schema.get("additionalProperties", True)
    for name, item in value.items():
        if not isinstance(name, str):
            raise ValidationError("JSON object keys must be strings")
        _check_value(prefix + name, item, properties.get(name, additional))


def _matches_branch(key: str, value: object, branch: _Schema) -> bool:
    try:
        _check_value(key, value, branch)
    except ValidationError:
        return False
    return True


def _check_branches(key: str, value: object, prop: Mapping[str, Any]) -> None:
    """Apply allOf, anyOf and oneOf alongside the other constraints on this value."""
    for keyword in BRANCH_KEYWORDS:
        if keyword not in prop:
            continue
        matches = (_matches_branch(key, value, branch) for branch in prop[keyword])
        if keyword == "anyOf":
            valid = any(matches)
        elif keyword == "allOf":
            valid = all(matches)
        else:
            valid = sum(matches) == 1
        if not valid:
            raise ValidationError(f"{key or 'arguments'}: does not match {keyword}")


def _check_value_constraints(
    label: str, value: object, prop: Mapping[str, Any]
) -> None:
    if "const" in prop and not _json_equal(value, prop["const"]):
        raise ValidationError(f"{label}: does not match const")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValidationError(f"{label}: number must be finite, got {value!r}")

    enum = prop.get("enum")
    if enum is not None and not any(_json_equal(value, choice) for choice in enum):
        raise ValidationError(f"{label}: value {value!r} is not one of {enum}")

    if _is_number(value):
        minimum = prop.get("minimum")
        if minimum is not None and value < minimum:
            raise ValidationError(f"{label}: {value} < minimum {minimum}")
        maximum = prop.get("maximum")
        if maximum is not None and value > maximum:
            raise ValidationError(f"{label}: {value} > maximum {maximum}")

    if isinstance(value, str):
        min_len = prop.get("minLength")
        if min_len is not None and len(value) < min_len:
            raise ValidationError(
                f"{label}: string length {len(value)} < minLength {min_len}"
            )
        max_len = prop.get("maxLength")
        if max_len is not None and len(value) > max_len:
            raise ValidationError(
                f"{label}: string length {len(value)} > maxLength {max_len}"
            )


def _check_array(key: str, value: list[object], prop: Mapping[str, Any]) -> None:
    label = key or "arguments"
    min_items = prop.get("minItems")
    if isinstance(min_items, int) and len(value) < min_items:
        raise ValidationError(f"{label}: array has {len(value)} items, min {min_items}")
    max_items = prop.get("maxItems")
    if isinstance(max_items, int) and len(value) > max_items:
        raise ValidationError(f"{label}: array has {len(value)} items, max {max_items}")
    items_schema = prop.get("items", True)
    for i, elem in enumerate(value):
        _check_value(f"{key}[{i}]", elem, items_schema)


def _check_value(key: str, value: object, prop: _Schema) -> None:
    label = key or "arguments"
    if prop is False:
        raise ValidationError(f"{label}: value is not allowed by the schema")
    if prop is True:
        prop = {}

    _check_branches(key, value, prop)
    _check_value_constraints(label, value, prop)
    expected_type = prop.get("type")
    if expected_type is not None:
        # `type` may be a list in JSONSchema (e.g. ["string", "null"]).
        types_to_check = (
            expected_type if isinstance(expected_type, list) else [expected_type]
        )
        if not any(_matches_type(value, name) for name in types_to_check):
            got = type(value).__name__
            want = "|".join(types_to_check)
            raise ValidationError(f"{label}: expected {want}, got {got} ({value!r})")

    # Constraints apply to the instance's shape, independently of `type`.
    if isinstance(value, list):
        _check_array(key, value, prop)
    elif isinstance(value, dict):
        _check_object(key, value, prop)


def validate_value(value: object, schema: _Schema) -> None:
    """Validate a JSON value against the full schema, including its branches."""
    try:
        _check_value("output", value, schema)
    except RecursionError as exc:
        raise ValidationError("output or schema is too deeply nested") from exc
