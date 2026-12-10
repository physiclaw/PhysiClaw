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


def _is_number(v: object) -> TypeGuard[int | float]:
    """True iff v is int or float — NOT bool (Python bool is subclass of int)."""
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
    value: Mapping[str, object], schema: Mapping[str, Any], prefix: str = ""
) -> None:
    properties = schema.get("properties") or {}
    required = schema.get("required") or []
    missing = sorted(prefix + name for name in required if name not in value)
    if missing:
        raise ValidationError(f"missing required argument(s): {', '.join(missing)}")
    additional = schema.get("additionalProperties", True)
    for name, item in value.items():
        _check_value(prefix + name, item, properties.get(name, additional))


def _check_value(key: str, value: object, prop: Mapping[str, Any] | bool) -> None:
    label = key or "arguments"
    if prop is False:
        raise ValidationError(f"{label}: value is not allowed by the schema")
    if prop is True:
        prop = {}
    for keyword in ("anyOf", "oneOf", "allOf"):
        if keyword in prop:
            matches = 0
            for branch in prop[keyword]:
                try:
                    _check_value(key, value, branch)
                except ValidationError:
                    continue
                matches += 1
            required = 1 if keyword == "oneOf" else len(prop[keyword])
            if (keyword == "anyOf" and matches == 0) or (
                keyword != "anyOf" and matches != required
            ):
                raise ValidationError(f"{label}: does not match {keyword}")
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
        min_items = prop.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            raise ValidationError(
                f"{label}: array has {len(value)} items, min {min_items}"
            )
        max_items = prop.get("maxItems")
        if isinstance(max_items, int) and len(value) > max_items:
            raise ValidationError(
                f"{label}: array has {len(value)} items, max {max_items}"
            )
        items_schema = prop.get("items", True)
        for i, elem in enumerate(value):
            _check_value(f"{key}[{i}]", elem, items_schema)

    if isinstance(value, dict):
        if len(value) < prop.get("minProperties", 0) or len(value) > prop.get(
            "maxProperties", len(value)
        ):
            raise ValidationError(f"{label}: invalid number of properties")
        _check_object(value, prop, prefix=key + "." if key else "")


def validate_value(value: object, schema: Mapping[str, Any] | bool) -> None:
    """Validate a complete JSON value, including root and union constraints."""
    try:
        _check_value("output", value, schema)
    except RecursionError as exc:
        raise ValidationError("output or schema is too deeply nested") from exc
