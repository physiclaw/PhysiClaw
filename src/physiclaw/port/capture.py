"""Camera properties and locking operations shared by native control backends."""

from types import TracebackType
from typing import Protocol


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
