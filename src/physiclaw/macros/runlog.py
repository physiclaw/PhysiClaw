"""Record macro steps, outcomes, and available screen images in a directory for each
run.

The run ID links the tool result to its files. Diagnostic writes are best effort so
a logging failure does not change the outcome of a gesture.
"""

import json
import logging
import secrets
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

from physiclaw.common import paths
from physiclaw.common.config import CONFIG
from physiclaw.common.logger import iso_now, save_image
from physiclaw.common.logger.retention import protect_session, purge_old_sessions
from physiclaw.common.mcp_blocks import McpBlock
from physiclaw.common.text import append_text, clip
from physiclaw.port.locks import FileLockBusy

log = logging.getLogger(__name__)

RUN_ID_PREFIX = "macro-run-"
# Sweep once per process because scanning every retained file before
# each macro blocks the event loop.
_purged = False
_TRUNCATE_INPUT = 120
_TRUNCATE_SCREEN = 500


def new_run_id() -> str:
    return RUN_ID_PREFIX + secrets.token_hex(3)


def run_dir(run_id: str) -> Path:
    return paths.macros_log_dir() / run_id


class RunLogger:
    """One macro run's event emitter. Construction mints the run id,
    creates the run dir and protects it until the run ends. Logging is
    best-effort."""

    def __init__(self, macro: str, caller: str) -> None:
        self.macro = macro
        self.caller = caller
        self._t0 = time.monotonic()
        self._writer = ExitStack()
        self._enabled = False
        global _purged
        try:
            for _ in range(3):
                self.run_id = new_run_id()
                self.dir = run_dir(self.run_id)
                try:
                    self._writer.enter_context(protect_session(self.dir))
                    self.dir.mkdir()
                    break
                except (FileLockBusy, FileExistsError):
                    self._writer.close()
            else:
                raise OSError("could not reserve a unique macro run directory")
            (self.dir / "images").mkdir()
            self._enabled = True
            if not _purged:
                _purged = True
                purge_old_sessions(
                    paths.macros_log_dir(),
                    days=CONFIG.retention.trace_days,
                    active_dir=self.dir,
                )
        except OSError:
            log.warning("macros run log dir unavailable", exc_info=True)

    def start(self, inputs: dict[str, str], start_at: str = "") -> None:
        self._emit(
            "start",
            caller=self.caller,
            session=paths.live_session_id(),
            inputs={k: clip(v, _TRUNCATE_INPUT) for k, v in inputs.items()},
            start_at=start_at,
        )

    def step(
        self,
        i: int,
        tool: str,
        name: str,
        outcome: str,
        *,
        args: Mapping[str, object] | None = None,
        verdict: bool | None = None,
        guard_polls: int = 0,
        ms: int = 0,
        detail: str = "",
        screen_text: str = "",
        view: Sequence[McpBlock] | None = None,
        at: str = "",
    ) -> None:
        fields: dict[str, object] = {
            "i": i,
            "tool": tool,
            "name": name,
            "outcome": outcome,
            "args": args or {},
            "verdict": _verdict_str(verdict),
            "guard_polls": guard_polls,
            "ms": ms,
        }
        if at:
            fields["at"] = at
        if detail:
            fields["detail"] = detail
        if screen_text:
            fields["screen_text"] = clip(screen_text, _TRUNCATE_SCREEN)
        image = self._save_view(i, view) if self._enabled and view else None
        if image:
            fields["image"] = image
        self._emit("step", **fields)

    def end(
        self,
        *,
        ok: bool,
        aborted_step: int | None = None,
        reason: str | None = None,
        detail: str = "",
    ) -> None:
        with self._writer:
            self._emit(
                "end",
                ok=ok,
                aborted_step=aborted_step,
                reason=reason,
                detail=detail,
                ms=int((time.monotonic() - self._t0) * 1000),
            )

    def close(self) -> None:
        """Release retention protection even if execution was cancelled."""
        self._writer.close()

    def _save_view(self, i: int, view: Sequence[McpBlock]) -> str | None:
        """The step's first image block → images/, named by step number.
        Pixel-level 'what did the camera see at this step' for later
        debugging; fail-open like everything here."""
        block = next((b for b in view if "type" in b and b["type"] == "image"), None)
        if block is None:
            return None
        try:
            return save_image(
                self.dir / "images",
                i,
                block.get("mime_type") or "image/jpeg",
                block.get("data") or "",
            )
        except OSError:
            log.warning("macros run image write failed", exc_info=True)
            return None

    def _emit(self, event: str, **fields: object) -> None:
        if not self._enabled:
            return
        line = {
            "ts": iso_now(),
            "run": self.run_id,
            "macro": self.macro,
            "event": event,
            **fields,
        }
        try:
            append_text(
                self.dir / "events.jsonl",
                json.dumps(line, ensure_ascii=False) + "\n",
            )
        except OSError:
            log.warning("macros run log write failed", exc_info=True)


def _verdict_str(changed: bool | None) -> str | None:
    if changed is None:
        return None
    return "changed" if changed else "unchanged"
