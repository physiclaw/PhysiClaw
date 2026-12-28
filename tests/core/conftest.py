"""Shared helpers for core-subsystem tests."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock


def stream_request(data: bytes, **fields) -> SimpleNamespace:
    """Minimal request with a streamed body and caller-supplied metadata."""

    async def stream():
        yield data

    return SimpleNamespace(stream=stream, **fields)


def wire_locked(rig: MagicMock) -> MagicMock:
    """Wire a mock rig's ``locked()`` to delegate to its ``acquire()`` /
    ``release()``, mirroring ``HardwareRig.locked``.

    The connect / calibration / warm-start handlers serialize hardware work
    through ``with rig.locked():``, so tests that assert the acquire→release
    bracket (and its call ordering in ``mock_calls``) need the mock to record
    those calls. Returns ``rig`` so callers can write
    ``rig = wire_locked(MagicMock(name="rig"))``.
    """

    @contextmanager
    def _locked(*, check=None, read_only=False):
        rig.acquire()
        try:
            if check is not None:
                check()
            yield
        finally:
            rig.release()

    rig.locked.side_effect = _locked
    return rig


def rig_mock() -> MagicMock:
    rig = wire_locked(MagicMock(name="rig"))
    rig.setup_recording = None
    return rig
