"""Expose shared logging configuration, session capture, and session artifact writers."""

from physiclaw.common.logger.context import bind_log_context, reset_log_context
from physiclaw.common.logger.logger import (
    PLAYBOOK_ACCENT,
    SERVER_LOG_TAG,
    LineLogStream,
    SessionLogSidecars,
    attach_server_mcp_tee,
    attach_session_log,
    detach_session_log,
    logged,
    make_tagged_logger,
    set_tag_accent,
    setup_logging,
)
from physiclaw.common.logger.session_artifacts import (
    append_stats,
    build_summary,
    ensure_readme,
    env_snapshot,
    image_filename,
    iso_now,
    save_image,
    write_json_atomic,
)

__all__ = [
    "SERVER_LOG_TAG",
    "LineLogStream",
    "SessionLogSidecars",
    "append_stats",
    "attach_server_mcp_tee",
    "attach_session_log",
    "build_summary",
    "bind_log_context",
    "detach_session_log",
    "ensure_readme",
    "env_snapshot",
    "image_filename",
    "iso_now",
    "logged",
    "make_tagged_logger",
    "save_image",
    "PLAYBOOK_ACCENT",
    "set_tag_accent",
    "reset_log_context",
    "setup_logging",
    "write_json_atomic",
]
