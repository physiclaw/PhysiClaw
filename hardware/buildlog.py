"""Build events: one collector owns terminal output and the JSONL run log.

CAD workers send prefixed JSON over their own stdout pipes. Only the collector
writes the run log, so concurrent workers cannot interleave records. Unprefixed
native/library output is retained as diagnostics, never parsed as build events.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
import traceback
import warnings
from argparse import ArgumentParser, Namespace
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from io import BytesIO, StringIO
from pathlib import Path
from threading import Event
from typing import IO, TYPE_CHECKING, Literal, Self, TextIO, Unpack, overload
from uuid import uuid4

from hardware.log_style import (
    LEVELS,
    WORKER_PREFIX,
    BuildState,
    ConsoleHandler,
    EventFileHandler,
    EventRecord,
)

if TYPE_CHECKING:
    from hardware.port.processes import ProcessOptions

CRASH_LOG_ENV = "PHYSICLAW_HW_CRASH_LOG"


def _worker_record(line: str, stems: Sequence[str]) -> EventRecord | None:
    """Decode worker output without letting malformed lines affect build progress."""
    if not line.startswith(WORKER_PREFIX):
        return None
    try:
        record = json.loads(line[len(WORKER_PREFIX) :])
    except (ValueError, RecursionError):
        return None
    if not isinstance(record, dict) or not all(
        isinstance(record.get(key), str) for key in ("event", "message", "level")
    ):
        return None
    # Only the coordinator can report its plan, child process status and summary.
    event = record["event"]
    if event in {
        "build_started",
        "build_plan",
        "command_started",
        "step_cached",
        "annotations_generated",
        "cache_checked",
        "worker_running",
        "worker_timeout",
        "worker_exited",
        "worker_failed",
        "build_summary",
        "build_finished",
        "command_finished",
    }:
        return None
    if "stem" in record or event in ("step_started", "step_finished"):
        stem = record.get("stem")
        if not isinstance(stem, str) or stem not in stems:
            return None
    if event == "step_finished" and record.get("status") not in ("failed", "success"):
        return None
    return record


class BuildLog:
    def __init__(
        self,
        *,
        log_format: str = "text",
        verbose: bool = False,
        path: Path | None = None,
        worker: bool = False,
    ) -> None:
        self.log_format = log_format
        self.verbose = verbose
        self.worker = worker
        self.started = time.monotonic()
        self.run_id = uuid4().hex[:12]
        self.path = path
        crash_path = os.environ.get(CRASH_LOG_ENV)
        self.crash_path = Path(crash_path) if crash_path is not None else None
        if path is not None:
            self.crash_path = path.with_suffix(".crash.log")
        self._lock = threading.Lock()
        self._sequence = 0
        self._logger = logging.Logger("hardware.build", logging.DEBUG)
        self._logger.propagate = False
        self._console = ConsoleHandler(
            log_format=log_format, verbose=verbose, worker=worker
        )
        self._logger.addHandler(self._console)
        self._complete: set[str] = set()
        self._successful: set[str] = set()
        self._total: int | None = None
        self._summary: Mapping[str, object] | None = None
        self._tasks = 0
        self.command = "build"

    def __enter__(self) -> Self:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = EventFileHandler(self.path)
            # Persist the original event before applying console-only policy.
            self._logger.removeHandler(self._console)
            self._logger.addHandler(file_handler)
            self._logger.addHandler(self._console)
        return self

    def __exit__(self, *exc: object) -> None:
        with self._lock:
            for handler in self._logger.handlers:
                handler.close()

    def emit(
        self, event: str, message: str, *, level: str = "info", **fields: object
    ) -> None:
        self.write(
            {
                **fields,
                "event": event,
                "message": message,
                "level": level,
                "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "pid": os.getpid(),
            }
        )

    def _track_progress(self, record: EventRecord) -> BuildState:
        """Update run totals and the outcome of each step's latest attempt."""
        event = record["event"]
        total = record.get("total")
        if event == "build_summary":
            self._summary = record
        elif (
            event in ("build_started", "build_plan")
            and "worker_pid" not in record
            and isinstance(total, int)
        ):
            self._total = total

        stem = record.get("stem")
        repeated = False
        if isinstance(stem, str):
            if event in ("step_started", "step_finished"):
                self._successful.discard(stem)
            if event == "step_finished":
                repeated = stem in self._complete
                if record.get("status") == "success":
                    self._successful.add(stem)
                    self._complete.add(stem)
                else:
                    self._complete.discard(stem)
            elif event in ("step_cached", "annotations_generated"):
                self._complete.add(stem)
        return BuildState(self._total, len(self._complete), self._summary, repeated)

    def write(self, record: EventRecord) -> None:
        with self._lock:
            self._sequence += 1
            state = self._track_progress(record)
            record = {
                **record,
                "command": self.command,
                "schema_version": 1,
                "run_id": self.run_id,
                "sequence": self._sequence,
                "elapsed_s": round(time.monotonic() - self.started, 3),
            }
            if state.total is not None and record.get("stem"):
                record.update(completed=state.completed, total=state.total)
            entry = self._logger.makeRecord(
                self._logger.name,
                LEVELS.get(str(record["level"]), logging.INFO),
                "",
                0,
                record["message"],
                (),
                None,
                extra={
                    "hardware_event": record,
                    "hardware_state": state,
                },
            )
            # The run owns this logger; host/root verbosity must not discard events.
            self._logger.handle(entry)

    def worker_line(self, line: str, *, stems: Sequence[str], worker_pid: int) -> None:
        record = _worker_record(line, stems)
        if record is not None:
            self.write({**record, "worker_pid": worker_pid})
            return
        self.emit(
            "worker_output",
            line.rstrip("\n"),
            level="debug",
            stems=stems,
            worker_pid=worker_pid,
        )


_current = BuildLog()


def event(name: str, message: str, *, level: str = "info", **fields: object) -> None:
    _current.emit(name, message, level=level, **fields)


def worker_line(line: str, *, stems: Sequence[str], worker_pid: int) -> None:
    _current.worker_line(line, stems=stems, worker_pid=worker_pid)


def successful_stems() -> frozenset[str]:
    """Snapshot steps whose latest attempt finished successfully."""
    with _current._lock:
        return frozenset(_current._successful)


def add_arguments(
    parser: ArgumentParser,
    *,
    format_help: str | None = None,
    verbose_help: str = "show saved diagnostic events",
) -> None:
    """Common presentation options; keep command-specific flags in their CLI."""
    parser.add_argument(
        "--log-format", choices=("text", "json"), default="text", help=format_help
    )
    parser.add_argument("--verbose", action="store_true", help=verbose_help)


class Command:
    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = output_dir
        self.exit_code = 0
        self.summary = ""
        self.details: list[str] = []

    def artifacts(self, paths: Collection[Path]) -> None:
        for path in paths:
            event("artifact_written", str(path), level="debug", path=str(path))
        self.summary = f"{len(paths)} {'file' if len(paths) == 1 else 'files'}"


@contextmanager
def command(
    title: str,
    args: Namespace | None = None,
    *,
    name: str | None = None,
    output_dir: Path | None = None,
) -> Iterator[Command]:
    """One lifecycle for hardware CLIs, including saved errors and cancellation."""
    from hardware.scheme import OUTPUT_DIR

    with session(
        OUTPUT_DIR,
        log_format=getattr(args, "log_format", "text"),
        verbose=getattr(args, "verbose", False),
    ) as log:
        result = Command(output_dir)
        log.command = name or title.removeprefix("Hardware ").lower().replace(" ", "_")
        event("command_started", title, title=title)
        event(
            "log_opened",
            f"Detailed event log: {log.path}",
            level="debug",
            log_path=str(log.path),
        )
        try:
            yield result
        except KeyboardInterrupt:
            result.exit_code = 130
            event(
                "command_interrupted",
                "Interrupted by user",
                level="warning",
                traceback=traceback.format_exc(),
            )
            raise SystemExit(130) from None
        except (Exception, SystemExit) as exc:
            code = exc.code if isinstance(exc, SystemExit) else 1
            result.exit_code = code if isinstance(code, int) else int(code is not None)
            if result.exit_code:
                event(
                    "command_error",
                    str(exc),
                    level="error",
                    traceback=traceback.format_exc(),
                )
            raise SystemExit(result.exit_code) from None
        finally:
            status = (
                "cancelled"
                if result.exit_code == 130
                else "failed"
                if result.exit_code
                else "success"
            )
            event(
                "command_finished",
                status,
                status=status,
                level="error" if status == "failed" else "info",
                exit_code=result.exit_code,
                summary=result.summary,
                details=result.details,
                output_dir=str(result.output_dir) if result.output_dir else None,
                log_path=str(log.path),
            )


@contextmanager
def step(label: str) -> Iterator[None]:
    """Save start/duration details and print one completed task with total elapsed time."""
    started = time.monotonic()
    event("task_started", label, level="debug", item=label)
    try:
        yield
    except BaseException:
        event(
            "task_failed",
            label,
            level="debug",
            item=label,
            duration_s=time.monotonic() - started,
            traceback=traceback.format_exc(),
        )
        raise
    _current._tasks += 1
    event(
        "task_finished",
        label,
        item=label,
        status="success",
        completed=_current._tasks,
        duration_s=time.monotonic() - started,
    )


@overload
def run_process(
    args: Sequence[str],
    *,
    timeout: float | None = None,
    merge_stderr: bool = True,
    cancelled: Event | None = None,
    text: Literal[True] = True,
    **kwargs: Unpack[ProcessOptions],
) -> str: ...


@overload
def run_process(
    args: Sequence[str],
    *,
    timeout: float | None = None,
    merge_stderr: bool = True,
    cancelled: Event | None = None,
    text: Literal[False],
    **kwargs: Unpack[ProcessOptions],
) -> bytes: ...


def run_process(
    args: Sequence[str],
    *,
    timeout: float | None = None,
    merge_stderr: bool = True,
    cancelled: Event | None = None,
    text: bool = True,
    **kwargs: Unpack[ProcessOptions],
) -> str | bytes:
    """Stream child diagnostics to the run log and clean up its process group."""
    from hardware.port.processes import ignore_interrupts, is_interrupted, owned_process

    if cancelled is not None and cancelled.is_set():
        raise KeyboardInterrupt
    log = _current
    buffer = StringIO if text else BytesIO
    stdout, stderr = buffer(), buffer()
    reader_errors: list[Exception] = []

    def collect[StreamData: (str, bytes)](
        pipe: Iterable[StreamData], output: IO[StreamData], stream: str
    ) -> None:
        try:
            fields = {"child_pid": child.pid, "stream": stream}
            for raw in pipe:
                output.write(raw)
                line = (
                    raw.decode("utf-8", errors="replace")
                    if isinstance(raw, bytes)
                    else raw
                )
                try:
                    child_event = json.loads(line)
                except ValueError:
                    child_event = None
                if (
                    isinstance(child_event, dict)
                    and "event" in child_event
                    and "schema_version" in child_event
                ):
                    log.emit(
                        "subprocess_event",
                        child_event.get("message", ""),
                        level="debug",
                        child_event=child_event,
                        **fields,
                    )
                else:
                    log.emit(
                        "subprocess_output", line.rstrip("\n"), level="debug", **fields
                    )
        except Exception as exc:
            reader_errors.append(exc)
            child.kill()

    with owned_process(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
        text=text,
        encoding="utf-8" if text else None,
        errors="replace" if text else None,
        **kwargs,
    ) as owner:
        child = owner.process
        readers = [
            threading.Thread(target=collect, args=(child.stdout, stdout, "stdout"))
        ]
        if child.stderr is not None:
            readers.append(
                threading.Thread(target=collect, args=(child.stderr, stderr, "stderr"))
            )
        timed_out = False
        try:
            for reader in readers:
                reader.start()
            if cancelled is None:
                child.wait(timeout=timeout)
            else:
                deadline = None if timeout is None else time.monotonic() + timeout
                while True:
                    if cancelled.is_set():
                        raise KeyboardInterrupt
                    interval = 0.1
                    if deadline is not None:
                        interval = min(interval, max(0, deadline - time.monotonic()))
                    try:
                        child.wait(timeout=interval)
                        break
                    except subprocess.TimeoutExpired:
                        if deadline is not None and time.monotonic() >= deadline:
                            assert timeout is not None
                            raise subprocess.TimeoutExpired(args, timeout) from None
        except subprocess.TimeoutExpired:
            timed_out = True
            raise
        finally:
            with ignore_interrupts():
                owner.stop(timeout=5, cooperative_cancel=cancelled is not None)
                for reader in readers:
                    if reader.ident is not None:
                        reader.join()
            log.emit(
                "subprocess_exited",
                str(args[0]),
                level="debug",
                returncode=124 if timed_out else child.returncode,
                process_returncode=child.returncode,
                child_pid=child.pid,
            )
        if reader_errors:
            raise reader_errors[0]

        if is_interrupted(child.returncode):
            raise KeyboardInterrupt
        output = stdout.getvalue()
        if child.returncode:
            raise subprocess.CalledProcessError(
                child.returncode, args, output=output, stderr=stderr.getvalue()
            )
        return output


def retain_logs(directory: Path) -> None:
    """Keep stage logs after a release's private output tree is removed."""
    if _current.path is None:
        return
    destination = _current.path.parent / f"{_current.path.stem}.children"
    for source in sorted(Path(directory).glob("build-*")):
        if not source.is_file() or source.is_symlink():
            continue
        destination.mkdir(exist_ok=True)
        saved = destination / source.name
        shutil.copy2(source, saved)
        event(
            "diagnostic_saved",
            source.name,
            level="debug",
            source=str(source),
            path=str(saved),
        )


def _save_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    file: TextIO | None = None,
    line: str | None = None,
) -> None:
    event(
        "python_warning",
        f"{category.__name__}: {message}",
        level="warning",
        category=category.__name__,
        filename=filename,
        lineno=lineno,
    )


@contextmanager
def session(
    output_dir: Path,
    *,
    log_format: str = "text",
    verbose: bool = False,
    worker: bool = False,
) -> Iterator[BuildLog]:
    global _current
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = (
        None
        if worker
        else output_dir / "logs" / f"build-{stamp}-{uuid4().hex[:8]}.jsonl"
    )
    previous = _current
    with BuildLog(
        log_format=log_format, verbose=verbose, path=path, worker=worker
    ) as log:
        _current = log
        previous_crash = os.environ.get(CRASH_LOG_ENV)
        if not worker:
            os.environ[CRASH_LOG_ENV] = str(log.crash_path)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.showwarning = _save_warning
                yield log
        finally:
            _current = previous
            if previous_crash is None:
                os.environ.pop(CRASH_LOG_ENV, None)
            else:
                os.environ[CRASH_LOG_ENV] = previous_crash
