"""Tests for `physiclaw.common.logger.logger`."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from freezegun import freeze_time

from physiclaw.common.log_style import TaggedFormatter as _TaggedFormatter
from physiclaw.common.logger import logger as logger_mod
from physiclaw.common.logger.logger import (
    LineLogStream,
    _colorize,
    _format_args,
    logged,
    make_tagged_logger,
    setup_logging,
)


def test_colorize_true_when_tty_and_no_color_unset(
    mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    mocker.patch.object(sys.stderr, "isatty", return_value=True)

    assert _colorize() is True


def test_colorize_false_when_not_tty(mocker) -> None:
    mocker.patch.object(sys.stderr, "isatty", return_value=False)

    assert _colorize() is False


def test_colorize_false_when_no_color_env_set(
    mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mocker.patch.object(sys.stderr, "isatty", return_value=True)
    monkeypatch.setenv("NO_COLOR", "1")

    assert _colorize() is False


# ---------- _TaggedFormatter ----------


def _record(msg: str = "hi", level: int = logging.INFO) -> logging.LogRecord:
    return logging.LogRecord(
        name="x",
        level=level,
        pathname="x.py",
        lineno=1,
        msg=msg,
        args=(),
        exc_info=None,
    )


def test_formatter_plain_mode_renders_tag_and_message() -> None:
    fmt = _TaggedFormatter(tag="physiclaw", color=False)

    out = fmt.format(_record("hello"))

    assert "[physiclaw]" in out
    assert "hello" in out
    # No ANSI escape sequences in plain mode.
    assert "\033[" not in out


def test_formatter_color_mode_paints_tag(mocker) -> None:
    fmt = _TaggedFormatter(tag="physiclaw", color=True)

    out = fmt.format(_record("hello"))

    # Cyan ANSI for "physiclaw".
    assert "\033[36m" in out


def test_formatter_paints_warning_yellow() -> None:
    fmt = _TaggedFormatter(tag="physiclaw", color=True)

    out = fmt.format(_record("warn", level=logging.WARNING))

    assert "\033[33m" in out


def test_formatter_paints_error_red() -> None:
    fmt = _TaggedFormatter(tag="physiclaw", color=True)

    out = fmt.format(_record("oh no", level=logging.ERROR))

    assert "\033[31m" in out


def test_formatter_plain_mode_strips_ansi_in_message() -> None:
    # Embedded ANSI in the message content (subprocess output)
    # must not survive into a file sink.
    fmt = _TaggedFormatter(tag="runtime", color=False)

    out = fmt.format(_record("saw \033[31mred\033[0m text"))

    assert "\033[" not in out  # no escape sequence anywhere
    assert "saw red text" in out


def test_formatter_includes_exception_traceback() -> None:
    import sys

    fmt = _TaggedFormatter(tag="runtime", color=False)
    try:
        raise ValueError("boom-detail")
    except ValueError:
        rec = logging.LogRecord(
            "physiclaw.x", logging.ERROR, "f", 1, "provider failed", (), sys.exc_info()
        )

    out = fmt.format(rec)

    assert "provider failed" in out
    assert "Traceback" in out  # the traceback is no longer dropped
    assert "ValueError: boom-detail" in out


def test_formatter_indents_continuation_lines() -> None:
    fmt = _TaggedFormatter(tag="runtime", color=False)

    out = fmt.format(_record("line one\nline two"))

    lines = out.split("\n")
    # Continuation indent matches the prefix length.
    assert "line one" in lines[0]
    assert lines[1] == " " * lines[0].index("line one") + "line two"


def test_setup_logging_force_replaces_handlers(mocker) -> None:
    mocker.patch.object(logger_mod, "_colorize", return_value=False)

    setup_logging("physiclaw", level=logging.WARNING)

    root = logging.getLogger()
    # Root stays permissive (DEBUG) so a later DEBUG session-capture
    # handler can see everything; the console handler gates at `level`.
    assert root.level == logging.DEBUG
    stream = next(h for h in root.handlers if isinstance(h.formatter, _TaggedFormatter))
    assert stream.level == logging.WARNING


# ---------- attach_session_log / detach_session_log ----------


def test_session_log_captures_own_debug_and_others_info(tmp_path, mocker) -> None:
    """The session capture keeps physiclaw.* down to DEBUG, but only
    INFO+ from other loggers — full detail for our code, no third-party
    DEBUG spew."""
    mocker.patch.object(logger_mod, "_colorize", return_value=False)
    from physiclaw.common.logger.logger import attach_session_log, detach_session_log

    setup_logging("runtime", level=logging.INFO)  # console at INFO, root at DEBUG
    path = tmp_path / "runtime.log"
    handler = attach_session_log(path)
    try:
        logging.getLogger("physiclaw.x").debug("own-debug-line")
        logging.getLogger("some.thirdparty").debug("tp-debug-line")
        logging.getLogger("some.thirdparty").warning("tp-warning-line")
    finally:
        detach_session_log(handler)

    text = path.read_text(encoding="utf-8")
    assert "own-debug-line" in text  # our DEBUG kept despite console INFO
    assert "tp-warning-line" in text  # third-party WARNING kept
    assert "tp-debug-line" not in text  # third-party DEBUG dropped


def test_detach_session_log_closes_file_and_stops_capture(tmp_path, mocker) -> None:
    mocker.patch.object(logger_mod, "_colorize", return_value=False)
    from physiclaw.common.logger.logger import attach_session_log, detach_session_log

    setup_logging("runtime", level=logging.INFO)
    path = tmp_path / "runtime.log"
    handler = attach_session_log(path)
    logging.getLogger("physiclaw.x").info("before-detach")
    detach_session_log(handler)
    logging.getLogger("physiclaw.x").info("after-detach")

    text = path.read_text(encoding="utf-8")
    assert "before-detach" in text
    assert "after-detach" not in text  # handler removed → no more capture
    assert handler not in logging.getLogger().handlers


def test_setup_logging_file_level_debug_keeps_own_debug(tmp_path, mocker) -> None:
    """A DEBUG service file (file_level) captures physiclaw.* DEBUG while the
    console stays at `level` — how the server persists tune detail."""
    from freezegun import freeze_time

    mocker.patch.object(logger_mod, "_colorize", return_value=False)
    with freeze_time("2026-04-28T10:00:00"):
        setup_logging(
            "physiclaw",
            level=logging.INFO,
            file_dir=tmp_path,
            file_level=logging.DEBUG,
            file_prefix="server",
        )
        logging.getLogger("physiclaw.srv").debug("tune-debug-line")
        logging.getLogger("noisy.dep").debug("dep-debug-line")
        for h in logging.getLogger().handlers:
            h.flush()

    text = (tmp_path / "server.log").read_text(encoding="utf-8")
    assert "[physiclaw]" in text  # File names do not change the console/service tag.
    assert "tune-debug-line" in text  # our DEBUG persisted
    assert "dep-debug-line" not in text  # third-party DEBUG filtered out


def test_session_capture_drops_write_after_close(tmp_path) -> None:
    import contextlib
    import io

    from physiclaw.common.logger.logger import _SessionCaptureHandler

    h = _SessionCaptureHandler(tmp_path / "runtime.log")
    lg = logging.getLogger("t.cap.afterclose")
    lg.propagate = False
    lg.setLevel(logging.DEBUG)
    lg.handlers = [h]
    lg.info("before")
    h.close()  # simulate logging.shutdown() at interpreter exit

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        lg.info("after-close")  # a stray record after close must not spam

    assert "Logging error" not in err.getvalue()
    assert "closed file" not in err.getvalue()


def test_attach_session_log_failopen_on_bad_path(tmp_path) -> None:
    from physiclaw.common.logger.logger import attach_session_log, detach_session_log

    blocker = tmp_path / "blocked"
    blocker.write_text("a file where a dir must go", encoding="utf-8")

    handler = attach_session_log(blocker / "sub" / "runtime.log")

    assert handler is None  # unwritable → None, no raise
    detach_session_log(None)  # no-op, no raise


# ---------- active-session marker + server mcp tee ----------


def test_session_sidecars_publishes_and_clears_marker(tmp_path) -> None:
    from physiclaw.common import paths
    from physiclaw.common.logger.logger import SessionLogSidecars

    session_dir = tmp_path / "20260101-000000-abcdef"
    session_dir.mkdir()

    sidecars = SessionLogSidecars(session_dir)
    marker = paths.active_session_marker()
    assert marker.read_text(encoding="utf-8").strip() == session_dir.name  # the sid

    sidecars.close()
    assert not marker.exists()  # cleared on close


def _marker_for(sid: str):
    from physiclaw.common import paths

    marker = paths.active_session_marker()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(sid, encoding="utf-8")
    return marker


def test_server_mcp_tee_writes_to_active_session(tmp_path) -> None:
    from physiclaw.common import paths
    from physiclaw.common.logger.logger import attach_server_mcp_tee

    sid = "20260101-000000-abcdef"
    session_dir = paths.sessions_dir() / sid  # tee resolves the id → dir
    session_dir.mkdir(parents=True)
    _marker_for(sid)

    setup_logging("physiclaw", level=logging.INFO)
    tee = attach_server_mcp_tee()
    try:
        logging.getLogger("physiclaw.core.tune").info("exposure tune: in band")
    finally:
        logging.getLogger().removeHandler(tee)
        tee.close()

    assert "exposure tune: in band" in (session_dir / "server.log").read_text(
        encoding="utf-8"
    )


def test_server_mcp_tee_drops_between_sessions(tmp_path) -> None:
    from physiclaw.common.logger.logger import attach_server_mcp_tee

    # No marker → records belong to no session and are dropped (no crash).
    setup_logging("physiclaw", level=logging.INFO)
    tee = attach_server_mcp_tee()
    try:
        logging.getLogger("physiclaw.core.tune").info("orphan line")
    finally:
        logging.getLogger().removeHandler(tee)
        tee.close()


def test_server_mcp_tee_repoints_on_marker_change(tmp_path) -> None:
    from physiclaw.common import paths
    from physiclaw.common.logger.logger import attach_server_mcp_tee

    sid_a, sid_b = "20260101-000000-aaaaaa", "20260101-000001-bbbbbb"
    a = paths.sessions_dir() / sid_a
    b = paths.sessions_dir() / sid_b
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    marker = _marker_for(sid_a)

    setup_logging("physiclaw", level=logging.INFO)
    tee = attach_server_mcp_tee()
    lg = logging.getLogger("physiclaw.core.tune")
    try:
        # Two publishes back-to-back (same mtime tick) — id identity repoints
        # anyway, where mtime tracking would have missed the second.
        lg.info("line-A")
        marker.write_text(sid_b, encoding="utf-8")
        lg.info("line-B")
    finally:
        logging.getLogger().removeHandler(tee)
        tee.close()

    assert "line-A" in (a / "server.log").read_text(encoding="utf-8")
    assert "line-B" in (b / "server.log").read_text(encoding="utf-8")
    assert "line-B" not in (a / "server.log").read_text(
        encoding="utf-8"
    )  # repointed, no leak


def test_regression_server_tee_retries_failed_open(mocker) -> None:
    from physiclaw.common import paths

    session_dir = paths.sessions_dir() / "session"
    session_dir.mkdir(parents=True)
    _marker_for("session")
    tee = logger_mod.attach_server_mcp_tee()
    failure = mocker.patch.object(
        logger_mod, "_open_log_file", side_effect=PermissionError
    )
    tee.handle(_record("initial open failed"))
    mocker.stop(failure)

    try:
        tee.handle(_record("after recovery"))
    finally:
        logger_mod.detach_session_log(tee)

    assert "after recovery" in (session_dir / "server.log").read_text(encoding="utf-8")


def test_regression_server_tee_retries_when_session_directory_appears() -> None:
    from physiclaw.common import paths

    session_dir = paths.sessions_dir() / "session"
    _marker_for("session")
    tee = logger_mod.attach_server_mcp_tee()
    tee.handle(_record("directory missing"))
    session_dir.mkdir(parents=True)

    try:
        tee.handle(_record("directory available"))
    finally:
        logger_mod.detach_session_log(tee)

    assert "directory available" in (session_dir / "server.log").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("sid", ["..", "../escape", "."])
def test_regression_server_tee_ignores_marker_path_traversal(sid) -> None:
    from physiclaw.common import paths

    base = paths.sessions_dir()
    outside = base / sid
    outside.mkdir(parents=True, exist_ok=True)
    _marker_for(sid)
    tee = logger_mod.attach_server_mcp_tee()

    try:
        tee.handle(_record("must stay in session"))
    finally:
        logger_mod.detach_session_log(tee)

    assert not (outside / "server.log").exists()


def test_regression_sidecars_detach_after_corrupt_marker(tmp_path) -> None:
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    previous_handlers = logging.getLogger().handlers.copy()
    sidecars = logger_mod.SessionLogSidecars(session_dir)
    marker = _marker_for("session")
    marker.write_bytes(b"\xff")

    sidecars.close()

    assert logging.getLogger().handlers == previous_handlers


@pytest.mark.parametrize("sid", ["D:escape", "C:", "bad\0id", r"..\escape"])
def test_regression_server_tee_invalid_path_ids_never_probe_directories(
    sid, mocker
) -> None:
    from physiclaw.common import paths

    _marker_for(sid)
    root = mocker.patch.object(paths, "sessions_dir")
    tee = logger_mod.attach_server_mcp_tee()

    try:
        tee.handle(_record("invalid marker"))
    finally:
        logger_mod.detach_session_log(tee)

    root.assert_not_called()


def test_session_sidecars_marker_encoding_failure_is_nonfatal(tmp_path, mocker) -> None:
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    mocker.patch.object(
        Path,
        "write_text",
        side_effect=UnicodeEncodeError("utf-8", "\ud800", 0, 1, "bad"),
    )
    previous_handlers = logging.getLogger().handlers.copy()

    sidecars = logger_mod.SessionLogSidecars(session_dir)
    sidecars.close()

    assert logging.getLogger().handlers == previous_handlers


def test_make_tagged_logger_is_standalone_and_tagged(mocker) -> None:
    mocker.patch.object(logger_mod, "_colorize", return_value=False)

    lg = make_tagged_logger("physiclaw.test_wizard", "setup wizard")

    # Standalone: won't double-print through the root [physiclaw] handler.
    assert lg.propagate is False
    assert len(lg.handlers) == 1
    fmt = lg.handlers[0].formatter
    assert isinstance(fmt, _TaggedFormatter)
    rec = logging.LogRecord("x", logging.INFO, "f", 1, "hi", None, None)
    assert fmt.format(rec).endswith("[setup wizard] hi")


def test_make_tagged_logger_does_not_stack_handlers(mocker) -> None:
    mocker.patch.object(logger_mod, "_colorize", return_value=False)

    first = make_tagged_logger("physiclaw.test_wizard_2", "setup wizard")
    again = make_tagged_logger("physiclaw.test_wizard_2", "setup wizard")

    assert again is first
    assert len(again.handlers) == 1  # idempotent — no duplicate handler


# ---------- LineLogStream ----------


def test_line_log_stream_emits_full_lines() -> None:
    logger = MagicMock()
    stream = LineLogStream(logger)

    n = stream.write("── 1. Connect phone ──\n")

    logger.info.assert_called_once_with("── 1. Connect phone ──")
    assert n == len("── 1. Connect phone ──\n")


def test_line_log_stream_strips_ansi_and_skips_blank_lines() -> None:
    logger = MagicMock()
    stream = LineLogStream(logger)

    stream.write("\n")  # blank line from print("\n── …") — dropped
    stream.write("  \033[32m✓\033[0m Arm connected\n")  # ANSI stripped

    logger.info.assert_called_once_with("  ✓ Arm connected")


def test_line_log_stream_buffers_partial_lines() -> None:
    logger = MagicMock()
    stream = LineLogStream(logger)

    stream.write("half ")  # no newline yet — buffered, not emitted
    logger.info.assert_not_called()
    stream.write("line\n")
    logger.info.assert_called_once_with("half line")


def test_regression_line_log_stream_flush_emits_partial_line_once() -> None:
    logger = MagicMock()
    stream = LineLogStream(logger)
    stream.write("last line without newline")

    stream.flush()
    stream.flush()

    logger.info.assert_called_once_with("last line without newline")


def test_format_args_send_to_clipboard_redacts_text() -> None:
    out = _format_args("send_to_clipboard", {"text": "secret password"})

    # Length only, never the value.
    assert "secret" not in out
    assert "<15 chars>" in out


def test_format_args_send_to_clipboard_handles_missing_text() -> None:
    out = _format_args("send_to_clipboard", {})

    assert "<0 chars>" in out


def test_format_args_sequence_summarizes_tool_names() -> None:
    # Real MCPServer shape: ONE kwarg holding the list of step dicts. The
    # old test passed steps as separate kwargs — an encoding the tool
    # never receives — which let every live batch log as "0 steps".
    out = _format_args(
        "sequence",
        {
            "actions": [
                {"tool_name": "tap", "arg": [0, 0, 1, 1]},
                {"tool_name": "send_to_clipboard", "arg": "secret text"},
                "garbage",
            ],
        },
    )

    assert "3 steps:" in out
    assert "tap" in out
    assert "send_to_clipboard" in out
    assert "secret text" not in out  # step args stay redacted


def test_format_args_sequence_accepts_indexed_steps() -> None:
    class Steps:
        def __getitem__(self, index: int) -> dict[str, str]:
            return [{"tool_name": "tap"}][index]

    assert _format_args("sequence", {"actions": Steps()}) == "1 steps: tap"


def test_format_args_sequence_handles_missing_actions() -> None:
    assert "0 steps:" in _format_args("sequence", {})


def test_format_args_default_renders_repr() -> None:
    out = _format_args("tap", {"bbox": [0.1, 0.2, 0.3, 0.4]})

    assert "bbox=[0.1, 0.2, 0.3, 0.4]" in out


def test_format_args_truncates_long_arg_strings() -> None:
    long_text = "x" * 200
    out = _format_args("custom", {"value": long_text})

    # Truncated to _MAX_ARG_LOG_LEN with ellipsis.
    assert out.endswith("...")
    assert len(out) == 80  # _MAX_ARG_LOG_LEN


# ---------- logged decorator ----------


@pytest.mark.asyncio
async def test_logged_calls_wrapped_function(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @logged
    async def my_tool(bbox):
        return f"tapped {bbox}"

    with caplog.at_level(logging.DEBUG, logger="physiclaw.tools"):
        out = await my_tool(bbox=[0, 0, 1, 1])

    assert out == "tapped [0, 0, 1, 1]"
    assert any(
        "my_tool" in r.getMessage() and "—" in r.getMessage() for r in caplog.records
    )


@pytest.mark.asyncio
async def test_logged_announces_the_call_once_without_success_chatter(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @logged
    async def my_tool():
        return "ok"

    with caplog.at_level(logging.INFO, logger="physiclaw.tools"):
        out = await my_tool()

    assert out == "ok"
    records = [r for r in caplog.records if "my_tool" in r.getMessage()]
    assert len(records) == 1
    assert vars(records[0])["event"] == "tool.started"
    assert vars(records[0])["console_message"] == "Tool: my_tool()"


@pytest.mark.asyncio
async def test_logged_marks_failure_when_function_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @logged
    async def my_tool():
        raise RuntimeError("boom")

    with caplog.at_level(logging.INFO, logger="physiclaw.tools"):
        with pytest.raises(RuntimeError, match="boom"):
            await my_tool()

    # A raise logs a distinct FAILED line carrying the error, so a fast
    # failure isn't mistaken for a fast success in the server stream.
    msgs = [r.getMessage() for r in caplog.records if "my_tool" in r.getMessage()]
    assert msgs
    assert any("FAILED: RuntimeError: boom" in m for m in msgs)
    assert all(
        r.levelno == logging.WARNING
        for r in caplog.records
        if getattr(r, "event", None) == "tool.failed"
    )


@pytest.mark.asyncio
async def test_logged_success_line_has_no_failed_marker(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @logged
    async def my_tool():
        return "ok"

    with caplog.at_level(logging.DEBUG, logger="physiclaw.tools"):
        await my_tool()

    msgs = [r.getMessage() for r in caplog.records if "my_tool" in r.getMessage()]
    assert msgs
    assert not any("FAILED" in m for m in msgs)


@pytest.mark.asyncio
async def test_regression_logged_sink_failure_preserves_tool_result(
    mocker, caplog
) -> None:
    @logged
    async def tool():
        return "action completed"

    mocker.patch.object(logger_mod.log, "log", side_effect=OSError("disk full"))

    with caplog.at_level(logging.INFO, logger="physiclaw.tools"):
        result = await tool()

    assert result == "action completed"


@pytest.mark.asyncio
async def test_regression_logged_sink_failure_preserves_original_error(
    mocker, caplog
) -> None:
    failure = ValueError("actual tool failure")

    @logged
    async def tool():
        raise failure

    mocker.patch.object(logger_mod.log, "log", side_effect=OSError("disk full"))

    with caplog.at_level(logging.INFO, logger="physiclaw.tools"):
        with pytest.raises(ValueError) as caught:  # noqa: PT011 -- original exception identity is asserted below.
            await tool()

    assert caught.value is failure


@pytest.mark.asyncio
async def test_regression_logged_bad_arguments_do_not_mask_tool_error(caplog) -> None:
    failure = ValueError("tool_name must be a string")

    @logged
    async def sequence(actions):
        raise failure

    with caplog.at_level(logging.INFO, logger="physiclaw.tools"):
        with pytest.raises(ValueError) as caught:  # noqa: PT011 -- original exception identity is asserted below.
            await sequence(actions=[{"tool_name": None}])

    assert caught.value is failure


# ---------- _ServiceFileHandler ----------


def _file_logger(tmp_path, name: str):
    import logging

    from physiclaw.common.logger.logger import _ServiceFileHandler

    handler = _ServiceFileHandler(tmp_path, "runtime", "runtime")
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers = [handler]
    return logger, handler


def test_service_file_handler_writes_uncolored_tagged_lines(tmp_path) -> None:
    from freezegun import freeze_time

    with freeze_time("2026-04-28T10:00:00"):
        logger, handler = _file_logger(tmp_path, "t.service.plain")
        logger.info("hello \033[31mred\033[0m world")
        handler.close()

    text = (tmp_path / "runtime.log").read_text(encoding="utf-8")
    assert "[runtime] t.service.plain:" in text
    assert "| hello red world" in text
    assert "\033[" not in text.split("hello")[0]  # prefix uncolored


def test_service_file_handler_reopens_after_close(tmp_path) -> None:
    from freezegun import freeze_time

    # logging.shutdown() closes the file at interpreter exit while the app
    # still logs (arm teardown) — emit must reopen, not raise per record.
    with freeze_time("2026-04-28T10:00:00"):
        logger, handler = _file_logger(tmp_path, "t.service.reopen")
        logger.info("before shutdown")
        handler.close()  # simulate logging.shutdown() closing the handle
        logger.info(">>> M5")  # a teardown G-code line after close
        handler.close()

    text = (tmp_path / "runtime.log").read_text(encoding="utf-8")
    assert "before shutdown" in text
    assert ">>> M5" in text  # captured after reopen, no "closed file" error


def test_service_file_handler_keeps_same_file_across_midnight(tmp_path) -> None:
    from freezegun import freeze_time

    with freeze_time("2026-04-28T23:59:00") as ft:
        logger, handler = _file_logger(tmp_path, "t.service.roll")
        logger.info("before midnight")
        ft.move_to("2026-04-29T00:01:00")
        logger.info("after midnight")
        handler.close()

    text = (tmp_path / "runtime.log").read_text(encoding="utf-8")
    assert "before midnight" in text and "after midnight" in text
    assert list(tmp_path.glob("*.log")) == [tmp_path / "runtime.log"]


@freeze_time("2026-08-30 12:00", real_asyncio=True)
def test_service_file_handler_purges_old_archives_at_construction(tmp_path) -> None:
    import datetime as dt
    import os

    from physiclaw.common.config import CONFIG

    archive = tmp_path / "archive"
    archive.mkdir()
    old = archive / "runtime.log.1"
    old.write_text("x", encoding="utf-8")
    active = tmp_path / "runtime.log"
    active.write_text("startup evidence", encoding="utf-8")
    ago = (
        dt.datetime.now() - dt.timedelta(days=CONFIG.retention.log_days + 1)
    ).timestamp()
    os.utime(old, (ago, ago))
    os.utime(active, (ago, ago))

    _, handler = _file_logger(tmp_path, "t.service.purge")
    handler.close()

    assert not old.exists()
    assert active.read_text(encoding="utf-8") == "startup evidence"


def test_setup_logging_with_unwritable_dir_falls_back_to_stderr(tmp_path) -> None:
    import logging

    from physiclaw.common.logger.logger import setup_logging

    blocker = tmp_path / "blocked"
    blocker.write_text("a file where a dir must go", encoding="utf-8")

    setup_logging("runtime", logging.INFO, file_dir=blocker / "sub")

    root = logging.getLogger()
    assert len(root.handlers) == 1  # stream only


def test_tag_accent_paints_the_tag_green_while_a_playbook_drives() -> None:
    from physiclaw.common.logger import PLAYBOOK_ACCENT, set_tag_accent

    fmt = _TaggedFormatter(tag="runtime", color=True)
    try:
        set_tag_accent(PLAYBOOK_ACCENT)
        driven = fmt.format(_record("turn 5: PLAYBOOK taobao/buy → note, tap"))
        set_tag_accent(None)
        back = fmt.format(_record("turn 6: MODEL → note, tap"))
    finally:
        set_tag_accent(None)

    assert "\033[92m[runtime]" in driven  # green while the playbook drives
    assert "\033[35m[runtime]" in back  # the tag's own magenta once the model does
    # Plain sinks never see the accent.
    set_tag_accent(PLAYBOOK_ACCENT)
    try:
        assert "\033[" not in _TaggedFormatter(tag="runtime", color=False).format(
            _record("x")
        )
    finally:
        set_tag_accent(None)
