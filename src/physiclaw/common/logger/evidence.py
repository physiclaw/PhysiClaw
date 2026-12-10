"""Scoped evidence hooks for server operations; inert outside a recording scope.

Hardware and vision depend on this leaf interface, never on a setup recorder.
The scope travels through asyncio.to_thread; long-lived device threads must
publish their diagnostics through an explicitly bound sink instead.
"""

from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np


class EvidenceSink(Protocol):
    def recording_failure(self, exc: Exception) -> None: ...

    def event(
        self, event: str, *, summarize: bool = False, **fields: object
    ) -> Mapping[str, object] | None: ...

    def frame(self, frame: "np.ndarray | None", **fields: object) -> None: ...

    def upload(self, data: bytes, **fields: object) -> None: ...


class EvidenceOperation(EvidenceSink, Protocol):
    result: object


class OperationRecorder(Protocol):
    """Optional recorder injected by the application, independent of hardware."""

    def begin(self) -> None: ...

    def operation(
        self, step: str, parameters: dict[str, object] | None = None
    ) -> AbstractContextManager[EvidenceOperation | None]: ...

    def close(self) -> None: ...


_sink: ContextVar[EvidenceSink | None] = ContextVar("operation_evidence", default=None)


@contextmanager
def evidence_scope(sink: EvidenceSink) -> Iterator[None]:
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def _record(method: str, value: object, fields: Mapping[str, object]) -> object:
    if (sink := _sink.get()) is None:
        return None
    try:
        return getattr(sink, method)(value, **fields)
    except Exception as exc:
        # Diagnostics must never replace a device outcome, even when the
        # failure reporter itself is broken. The owner tracks missing evidence.
        try:
            sink.recording_failure(exc)
        except Exception:
            pass
        return None


def record_event(event: str, **fields: object) -> Mapping[str, object] | None:
    """Record an observation and return its journal/frame reference, if available.

    summarize=True also exposes a decision in the setup summaries. References
    identify observations, not proof that an asynchronously queued image saved.
    """
    reference = _record("event", event, fields)
    return reference if isinstance(reference, Mapping) else None


def record_frame(frame: "np.ndarray | None", **fields: object) -> None:
    _record("frame", frame, fields)


def record_upload(data: bytes, **fields: object) -> None:
    _record("upload", data, fields)


def current_evidence() -> EvidenceSink | None:
    return _sink.get()
