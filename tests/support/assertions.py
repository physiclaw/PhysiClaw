"""Narrow values returned by the system under test, checking them at runtime."""

from dataclasses import FrozenInstanceError

import pytest


def present[T](value: T | None) -> T:
    assert value is not None
    return value


def expect_type[T](value: object, expected: type[T]) -> T:
    assert isinstance(value, expected), (
        f"Expected {expected.__name__}, got {type(value).__name__}"
    )
    return value


def assert_frozen(instance: object, field: str, value: object) -> None:
    """Verify that an existing field rejects a write at runtime."""
    assert hasattr(instance, field)
    with pytest.raises(FrozenInstanceError, match=field):
        setattr(instance, field, value)
