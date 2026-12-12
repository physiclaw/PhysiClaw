"""Camera properties and locking operations shared by native control backends."""

from types import TracebackType
from typing import Protocol, TypeGuard

# Linux and Windows use signed 32-bit positions. macOS supplies a 16-bit limit.
MAX_FOCUS_POSITION = 2**31 - 1


def valid_focus_position(
    value: object, maximum: int = MAX_FOCUS_POSITION
) -> TypeGuard[int | float]:
    """Check that the position is a whole number between 0 and maximum, inclusive."""
    return (
        (type(value) is int or type(value) is float)
        and 0 <= value <= maximum
        and int(value) == value
    )


class CaptureProperties(Protocol):
    def get(self, prop: int, /) -> float: ...
    def set(self, prop: int, value: float, /) -> bool: ...


class CaptureMutex(Protocol):
    """Camera lock. Backends may return different values from __enter__."""

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool: ...
    def release(self) -> None: ...
    def locked(self) -> bool: ...
    def __enter__(self) -> object: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None: ...
