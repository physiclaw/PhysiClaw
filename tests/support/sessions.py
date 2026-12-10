"""Complete session summaries for tests that inspect individual fields."""

from physiclaw.common.logger.session_artifacts import SessionSummary, build_summary


def session_summary(
    *, status: str = "DONE", recap: str = "", duration: float = 1.0
) -> SessionSummary:
    return build_summary(
        sid="test",
        started_at="2026-01-01T00:00:00",
        duration_s=duration,
        model_ref="test/model",
        prompt_hash="",
        triggers=[],
        sentinel=status,
        recap=recap,
        crashed=False,
        turns=0,
        provider_calls=0,
        provider_time_ms=0,
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        tool_calls={},
        errors={},
        stuck_events=0,
        images=0,
        env={},
    )
