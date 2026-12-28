"""Tests for `physiclaw.common.config` — TOML loader, write, set/unset, model
ref resolution, provider credential resolution.

Module-level `CONFIG` is loaded once at import and refreshed by
`set_dotted` / `unset_dotted`. The autouse `_isolated_config` fixture
snapshots/restores it so mutating tests don't bleed.

`config_path()` returns `paths.HOME / "config.toml"`. `paths.HOME` is
pinned per-test by the global conftest fixture, but tests that exercise
default-path behavior pass `tmp_path / "config.toml"` explicitly to
avoid relying on the conftest interaction.

Accepted equivalent mutmut survivor: in `get()`'s "unknown key" branch,
`walked = ".".join(parts[:i])` mutated to `"XX.XX".join(parts[:i])` is
unreachable as a discriminator — when this line fires, parts[:i] has
at most one element (Config has only one nesting level: Config →
SectionConfig → leaf), so the join separator is never applied to two
strings. Joining an empty or 1-element list ignores the separator.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from physiclaw.common import config, model_ref


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot the module-level CONFIG so tests that call set_dotted /
    unset_dotted (which mutate it) don't leak state."""
    monkeypatch.setattr(config, "CONFIG", config.Config())


@pytest.fixture(autouse=True)
def _no_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop PHYSICLAW_MODEL from the env so model-ref tests aren't
    contaminated by the host shell."""
    monkeypatch.delenv("PHYSICLAW_MODEL", raising=False)


# ---------- ConfigError ----------


def test_config_error_is_value_error_subclass() -> None:
    assert issubclass(config.ConfigError, ValueError)


# ---------- Config dataclass defaults ----------


@pytest.mark.parametrize(
    "section, field, expected",
    [
        # ServerConfig
        ("server", "port", 8048),
        # Loopback: the control plane must not be LAN-reachable — only the
        # bridge listener (port+1) binds 0.0.0.0 (see core/server/planes.py).
        ("server", "host", "127.0.0.1"),
        ("server", "save_tool_calls", False),
        ("server", "save_snapshots", False),
        ("server", "save_screenshots", False),
        ("server", "save_raw_camera", False),
        # WarmStartConfig
        ("warm_start", "bridge_wait_timeout_seconds", 120),
        ("warm_start", "bridge_settle_seconds", 2.0),
        ("warm_start", "port_wait_timeout_seconds", 10.0),
        ("warm_start", "port_wait_connect_timeout_seconds", 0.2),
        ("warm_start", "port_wait_interval_seconds", 0.1),
        # AutoPickConfig
        ("auto_pick", "bridge_wait_timeout_seconds", 25),
        ("auto_pick", "bridge_settle_seconds", 1.5),
        # EngineConfig
        ("engine", "max_turns", 300),
        ("engine", "max_session_seconds", 3600),
        ("engine", "max_attempts", 3),
        ("engine", "retry_backoff_seconds", 5.0),
        ("engine", "provider_timeout_seconds", 300.0),
        ("engine", "wait_default_minutes", 15),
        ("engine", "react_cooldown_seconds", 6.0),
        ("engine", "stale_tick_threshold", 8),
        ("engine", "state_decay_turns", 4),
        ("engine", "same_target_warn", 3),
        ("engine", "same_target_block", 5),
        ("engine", "step_stuck_warn", 8),
        ("engine", "step_stuck_urgent", 12),
        ("engine", "plan_required_after", 8),
        # AgentConfig
        ("agent", "model", ""),
        # DecisionConfig
        ("decision", "model", ""),
        ("decision", "mode", "off"),
        ("decision", "timeout_seconds", 2.0),
        # ProviderConfig
        ("provider", "qwen_api_key", ""),
        ("provider", "moonshot_api_key", ""),
        ("provider", "openai_api_key", ""),
        ("provider", "anthropic_api_key", ""),
        ("provider", "google_api_key", ""),
        ("provider", "deepseek_api_key", ""),
        # CompactConfig
        ("compact", "max_image_edge_px", 1566),
        ("compact", "jpeg_quality", 85),
        # MemoryConfig
        ("memory", "default_log_entries", 20),
        ("memory", "bootstrap_log_entries", 10),
        ("pitfalls", "enabled", False),
        # RetentionConfig
        ("retention", "log_max_bytes", 10 * 1024 * 1024),
        ("retention", "log_backup_count", 5),
        ("retention", "trace_days", 30),
        # SkillsConfig
        ("skills", "default_source", ""),
        (
            "skills",
            "official_base_url",
            "https://physiclaw.ai/downloads/official-skills",
        ),
        ("skills", "sync_auto", True),
        # MacrosConfig
        ("macros", "enabled", True),
    ],
)
def test_default_config_field_value_pinned(
    section: str, field: str, expected: object
) -> None:
    cfg = config.Config()

    assert getattr(getattr(cfg, section), field) == expected


def test_default_config_factories_not_shared_between_instances() -> None:
    a = config.Config()
    b = config.Config()

    a.server.port = 9999

    assert b.server.port == 8048


def test_config_path_lives_under_paths_HOME(physiclaw_home: Path) -> None:
    assert config.config_path() == physiclaw_home / "config.toml"


def test_load_returns_default_config_when_file_missing(tmp_path: Path) -> None:
    p = tmp_path / "nonexistent.toml"

    cfg = config.load(p)

    assert cfg == config.Config()


def test_load_raises_friendly_ConfigError_when_file_isnt_utf8(
    tmp_path: Path,
) -> None:
    """Regression: on Chinese Windows (cp936), Path.write_text without
    encoding= silently encoded the template's em-dashes / ellipsis as GBK,
    then tomllib.load (which mandates UTF-8) raised an opaque
    UnicodeDecodeError that propagated all the way out and crashed the
    CLI at every subsequent invocation. The fix pins UTF-8 on every write
    AND converts a non-UTF-8 file into a ConfigError with a recovery hint.
    """
    p = tmp_path / "corrupted.toml"
    # Mimic the user's bug: "—" in a comment encoded as GBK (0xa1 0xad).
    p.write_bytes(b"# header with em-dash \xa1\xad and a key\nfoo = 1\n")

    with pytest.raises(config.ConfigError) as exc_info:
        config.load(p)

    msg = str(exc_info.value)
    assert "not valid UTF-8" in msg
    assert "0xa1" in msg  # the offending byte the user actually saw
    assert "backup" in msg
    assert "save as UTF-8" in msg
    assert str(p) in msg  # path identifies the file to repair


def test_load_parses_valid_toml(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text(
        "[server]\nport = 9999\n\n[engine]\nmax_turns = 500\n", encoding="utf-8"
    )

    cfg = config.load(p)

    assert cfg.server.port == 9999
    assert cfg.engine.max_turns == 500
    # Untouched sections retain defaults.
    assert cfg.compact.jpeg_quality == 85


def test_load_raises_ConfigError_on_unknown_section(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[mystery]\nx = 1\n", encoding="utf-8")

    # End-anchored to catch XX-wrap on the trailing "valid sections: …"
    # fragment.
    with pytest.raises(
        config.ConfigError,
        match=(
            r"^unknown section\(s\) in .+: \['mystery'\] — "
            r"valid sections: \[.+\]$"
        ),
    ):
        config.load(p)


def test_load_raises_ConfigError_on_unknown_key_in_known_section(
    tmp_path: Path,
) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[server]\nbogus = 1\n", encoding="utf-8")

    with pytest.raises(
        config.ConfigError, match=r"^unknown key\(s\) in \[server\]: \['bogus'\]"
    ):
        config.load(p)


def test_load_raises_ConfigError_when_section_is_not_a_table(
    tmp_path: Path,
) -> None:
    p = tmp_path / "config.toml"
    p.write_text('server = "string-not-a-table"\n', encoding="utf-8")

    with pytest.raises(
        config.ConfigError, match=r"^\[server\] must be a table, got str$"
    ):
        config.load(p)


def test_load_raises_ConfigError_on_malformed_toml(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[server\nport = 9999\n", encoding="utf-8")  # missing closing bracket

    with pytest.raises(config.ConfigError, match=r"^failed to read"):
        config.load(p)


@pytest.mark.parametrize("error", [ValueError, RecursionError])
def test_toml_parser_limits_stay_recoverable_for_config_commands(
    physiclaw_home, mocker, error
):
    path = config.config_path()
    path.write_text("[providers.openai]", encoding="utf-8")
    mocker.patch.object(tomllib, "loads", side_effect=error("parser limit"))

    with pytest.raises(config.ConfigError, match="failed to read"):
        config.load(path)
    assert model_ref.provider_base_url_override("openai") is None


def test_load_accepts_wellformed_providers_section(tmp_path: Path) -> None:
    # `[providers.<id>]` keys are free-form (unknown ids, extra keys OK);
    # Only effective endpoint overrides appear in the displayed settings.
    p = tmp_path / "config.toml"
    p.write_text(
        '[providers.openai]\nbase_url = "https://proxy.example/v1"\n'
        '[providers.custom-vendor]\nbase_url = "https://alt.example"\nextra = 1\n',
        encoding="utf-8",
    )

    cfg = config.load(p)

    assert cfg.providers == {
        "openai": "https://proxy.example/v1",
        "custom-vendor": "https://alt.example",
    }
    assert tomllib.loads(config.to_toml(cfg))["providers"] == {
        pid: {"base_url": url} for pid, url in cfg.providers.items()
    }


def test_load_rejects_flat_providers_entry(tmp_path: Path) -> None:
    # The natural typo: flattening the documented sub-table shape. Used
    # to pass load() and AttributeError at provider construction.
    p = tmp_path / "config.toml"
    p.write_text(
        '[providers]\nmoonshot = "https://api.moonshot.ai/v1"\n', encoding="utf-8"
    )

    with pytest.raises(config.ConfigError, match=r"moonshot: expected a sub-table"):
        config.load(p)


def test_load_rejects_non_table_providers_section(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("providers = 3\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match=r"\[providers\] must be a table"):
        config.load(p)


def test_load_rejects_non_string_base_url(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[providers.openai]\nbase_url = 42\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match=r"base_url: expected str"):
        config.load(p)


def test_to_toml_round_trips_through_load(tmp_path: Path) -> None:
    cfg = config.Config()
    cfg.server.port = 1234
    cfg.engine.max_turns = 42
    cfg.agent.model = "qwen/qwen3-plus"
    cfg.decision.model = "vendor/decision-model"
    cfg.decision.mode = "shadow"
    cfg.decision.timeout_seconds = 1.5

    p = tmp_path / "config.toml"
    p.write_text(config.to_toml(cfg), encoding="utf-8")
    reloaded = config.load(p)

    assert reloaded == cfg


@given(st.text())
@example("team/🦾")
@example("\x7f")
def test_to_toml_roundtrips_unicode_strings(value: str) -> None:
    cfg = config.Config()
    cfg.skills.default_source = value

    restored = tomllib.loads(config.to_toml(cfg))

    assert restored["skills"]["default_source"] == value


@pytest.mark.parametrize("value", ["nan", "+inf", "-inf", "1e999", "1" + "0" * 400])
def test_regression_load_rejects_nonfinite_thresholds(tmp_path, value) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[conductor]\nmicro_confidence = {value}\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match="micro_confidence.*finite"):
        config.load(path)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e999"])
def test_regression_set_rejects_nonfinite_before_changing_file(tmp_path, value) -> None:
    path = tmp_path / "config.toml"
    original = "[conductor]\nmicro_confidence = 0.8\n"
    path.write_text(original, encoding="utf-8")

    with pytest.raises(config.ConfigError, match="micro_confidence.*finite"):
        config.set_dotted("conductor.micro_confidence", value, path)

    assert path.read_text(encoding="utf-8") == original


def test_set_nonfinite_value_does_not_create_config(tmp_path) -> None:
    path = tmp_path / "absent" / "config.toml"

    with pytest.raises(config.ConfigError, match="finite"):
        config.set_dotted("conductor.micro_confidence", "nan", path)

    assert not path.exists()


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("camera", "width", 0),
        ("camera", "height", -1),
        ("compact", "max_image_edge_px", 0),
        ("compact", "jpeg_quality", -1),
        ("compact", "jpeg_quality", 101),
        ("retention", "trace_days", -1),
        ("retention", "log_days", -1),
        ("conductor", "micro_confidence", -0.01),
        ("conductor", "micro_confidence", 1.01),
    ],
)
def test_load_rejects_invalid_image_retention_and_confidence_ranges(
    tmp_path, section, key, value
):
    path = tmp_path / "config.toml"
    original = f"[{section}]\n{key} = {value}\n"
    path.write_text(original, encoding="utf-8")

    with pytest.raises(config.ConfigError, match=key + ": expected"):
        config.load(path)

    assert path.read_text(encoding="utf-8") == original
    assert not (tmp_path / "backups").exists()


@pytest.mark.parametrize(
    "key, value",
    [
        ("camera.width", "0"),
        ("compact.jpeg_quality", "101"),
        ("retention.trace_days", "-1"),
        ("conductor.micro_confidence", "2"),
    ],
)
def test_set_invalid_range_preserves_disk_and_effective_config(tmp_path, key, value):
    path = tmp_path / "config.toml"
    original = "[camera]\nwidth = 1920\n"
    path.write_text(original, encoding="utf-8")
    effective = config.CONFIG

    with pytest.raises(config.ConfigError, match="expected"):
        config.set_dotted(key, value, path)

    assert path.read_text(encoding="utf-8") == original
    assert config.CONFIG is effective
    assert not (tmp_path / "backups").exists()


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("camera", "width", 1),
        ("camera", "height", 1),
        ("compact", "max_image_edge_px", 1),
        ("compact", "jpeg_quality", 0),
        ("compact", "jpeg_quality", 100),
        ("retention", "trace_days", 0),
        ("retention", "log_days", 0),
        ("conductor", "micro_confidence", 0),
        ("conductor", "micro_confidence", 1),
    ],
)
def test_load_accepts_image_retention_and_confidence_boundaries(
    tmp_path, section, key, value
):
    path = tmp_path / "config.toml"
    path.write_text(f"[{section}]\n{key} = {value}\n", encoding="utf-8")

    loaded = config.load(path)

    assert getattr(getattr(loaded, section), key) == value


@pytest.mark.parametrize(
    "section, key",
    [("engine", "provider_timeout_seconds"), ("decision", "timeout_seconds")],
)
@pytest.mark.parametrize("value", ["0", "-0.1", "nan", "inf", "-inf", "1e999"])
def test_provider_timeout_rejects_invalid_load_and_set(
    tmp_path, section, key, value
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[{section}]\n{key} = {value}\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match=f"{key}.*float"):
        config.load(path)

    original = f"[{section}]\n{key} = 3\n"
    path.write_text(original, encoding="utf-8")
    with pytest.raises(config.ConfigError, match=f"{key}.*float"):
        config.set_dotted(f"{section}.{key}", value, path)

    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "key, value, expected_type",
    [
        ("model", "true", "str"),
        ("model", "2", "str"),
        ("mode", "true", "str"),
        ("mode", "2", "str"),
        ("timeout_seconds", "true", "float"),
        ("timeout_seconds", '"2"', "float"),
    ],
)
def test_decision_config_rejects_wrong_types(
    tmp_path, key, value, expected_type
) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f"[decision]\n{key} = {value}\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match=f"{key}: expected {expected_type}"):
        config.load(path)


def test_decision_config_set_and_unset(tmp_path) -> None:
    path = tmp_path / "config.toml"
    config.set_dotted("decision.model", "vendor/model", path)
    assert config.load(path).decision.mode == "off"
    config.set_dotted("decision.mode", "shadow", path)
    config.set_dotted("decision.timeout_seconds", "3", path)

    assert config.load(path).decision == config.DecisionConfig(
        model="vendor/model", mode="shadow", timeout_seconds=3.0
    )
    assert isinstance(config.load(path).decision.timeout_seconds, float)
    assert config.unset_dotted("decision.mode", path)
    assert config.load(path).decision.mode == "off"
    assert config.load(path).decision.model == "vendor/model"
    assert config.unset_dotted("decision.model", path)
    assert config.load(path).decision.model == ""


@pytest.mark.parametrize("mode", ["shadow", "active"])
def test_decision_mode_and_model_can_be_edited_in_either_order(tmp_path, mode) -> None:
    path = tmp_path / "config.toml"
    config.set_dotted("decision.mode", mode, path)
    assert config.load(path).decision.model == ""
    config.set_dotted("decision.model", "vendor/model", path)
    assert config.load(path).decision.mode == mode
    assert config.unset_dotted("decision.model", path)
    assert config.load(path).decision == config.DecisionConfig(mode=mode)


@pytest.mark.parametrize("mode", ["enabled", "SHADOW", "", " shadow "])
def test_decision_mode_rejects_unknown_load_and_set(tmp_path, mode) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'[decision]\nmode = "{mode}"\n', encoding="utf-8")

    with pytest.raises(
        config.ConfigError, match="mode: expected 'off', 'shadow' or 'active'"
    ):
        config.load(path)

    original = '[decision]\nmodel = "vendor/model"\nmode = "off"\n'
    path.write_text(original, encoding="utf-8")
    with pytest.raises(
        config.ConfigError, match="mode: expected 'off', 'shadow' or 'active'"
    ):
        config.set_dotted("decision.mode", mode, path)

    assert path.read_text(encoding="utf-8") == original


def test_decision_invalid_mode_does_not_create_config(tmp_path) -> None:
    path = tmp_path / "absent" / "config.toml"

    with pytest.raises(
        config.ConfigError, match="mode: expected 'off', 'shadow' or 'active'"
    ):
        config.set_dotted("decision.mode", "enabled", path)

    assert not path.exists()


def test_decision_shadow_model_is_unknown_on_load_and_set(tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[decision]\nshadow_model = "vendor/model"\n', encoding="utf-8")

    with pytest.raises(config.ConfigError, match=r"unknown key.*shadow_model"):
        config.load(path)

    original = '[decision]\nmodel = "vendor/model"\nmode = "off"\n'
    path.write_text(original, encoding="utf-8")
    with pytest.raises(config.ConfigError, match=r"unknown key.*shadow_model"):
        config.set_dotted("decision.shadow_model", "vendor/other", path)

    assert path.read_text(encoding="utf-8") == original


def test_to_toml_emits_header_and_section_comments_when_with_comments() -> None:
    out = config.to_toml(config.Config(), with_comments=True)

    assert out.startswith("# PhysiClaw config.")
    assert "# Timeouts for `physiclaw server --warm-start`" in out
    assert "# API model selection." in out
    assert "# Decision model selection and optional execution." in out
    assert "`mode = 'off'` skips projection and inference." in out
    assert "`mode = 'shadow'` evaluates in the background" in out


@pytest.mark.parametrize(
    "section_key, expected_comment_fragment",
    [
        (
            "warm_start",
            "Timeouts for `physiclaw server --warm-start` hardware reconnect.",
        ),
        (
            "auto_pick",
            "Timeouts for the camera auto-pick step in `physiclaw setup hardware`.",
        ),
        (
            "engine",
            "Agent tool-call loop: runaway safeguards (turn cap, stuck guard, "
            "plan gate) + retry + pacing.",
        ),
        (
            "compact",
            "Size/quality of every image the LLM sees. `max_image_edge_px` caps "
            "the long edge of camera views and phone screenshots (applied "
            "server-side at capture and again at the agent's ingress); 1566 ≈ "
            "the ~1.15-megapixel vision sweet spot — larger wastes tokens, "
            "smaller blurs fine print.",
        ),
        (
            "memory",
            "Daily-log loading: bootstrap preload + on-demand `read_logs` defaults.",
        ),
        ("retention", "Purge window for on-disk engine trace logs + cron job history."),
        (
            "macros",
            "`physiclaw macros`. `enabled = false` hides ALL macros from the "
            "agent (per-file `enabled` flags don't matter); the CLI authoring "
            "commands keep working so macros can still be rehearsed.",
        ),
    ],
)
def test_section_comment_pinned(
    section_key: str, expected_comment_fragment: str
) -> None:
    assert config._SECTION_COMMENTS[section_key] == expected_comment_fragment


def test_agent_section_comment_includes_provider_model_examples() -> None:
    # The agent comment is built via parens + concatenation; assert exact.
    assert config._SECTION_COMMENTS["agent"] == (
        "API model selection. `model` is a `provider/model` ref, e.g. "
        "`qwen/qwen3.6-plus` or `anthropic/claude-sonnet-5`. "
        "`PHYSICLAW_MODEL` env var overrides."
    )


def test_provider_section_comment_pinned() -> None:
    assert config._SECTION_COMMENTS["provider"] == (
        "Per-provider API keys. Field names match the provider id "
        "(qwen/moonshot/openai/anthropic). Env vars (QWEN_API_KEY, "
        "MOONSHOT_API_KEY, OPENAI_API_KEY, …) override these. Treat "
        "keys here like ssh keys."
    )


def test_skills_section_comment_pinned() -> None:
    assert config._SECTION_COMMENTS["skills"] == (
        "`physiclaw skills`. `default_source`: repo for `install` (empty = "
        "require `--from`; `owner/repo` or a git URL). `official_base_url` + "
        "`sync_auto`: the `sync official` pack source + auto-sync at startup."
    )


@pytest.mark.parametrize(
    "section, field, expected_inline",
    [
        ("server", "save_tool_calls", "save tool images with their element listings"),
        (
            "server",
            "save_snapshots",
            "dump each snapshot frame (rotated, with bbox overlay)",
        ),
        ("server", "save_screenshots", "dump every raw phone-own screenshot"),
        (
            "server",
            "save_raw_camera",
            "save raw captures except plain frames and live video",
        ),
        (
            "memory",
            "default_log_entries",
            "on-demand `read_logs` default size (max 200)",
        ),
        (
            "memory",
            "bootstrap_log_entries",
            "auto-preloaded into the memory slot at every wake",
        ),
    ],
)
def test_field_inline_comment_pinned(
    section: str, field: str, expected_inline: str
) -> None:
    assert config._FIELD_COMMENTS[(section, field)] == expected_inline


def test_to_toml_omits_comments_by_default() -> None:
    out = config.to_toml(config.Config())

    assert "PhysiClaw config." not in out
    assert "[server]" in out


def test_to_toml_emits_inline_comments_for_known_fields() -> None:
    out = config.to_toml(config.Config(), with_comments=True)

    assert "# save tool images with their element listings" in out


def test_to_toml_serializes_each_scalar_type_correctly() -> None:
    cfg = config.Config()
    cfg.server.port = 42
    cfg.server.save_tool_calls = True
    cfg.warm_start.bridge_settle_seconds = 1.5
    cfg.agent.model = "x/y"

    out = config.to_toml(cfg)

    assert "port = 42" in out
    assert "save_tool_calls = true" in out
    assert "bridge_settle_seconds = 1.5" in out
    assert 'model = "x/y"' in out


def test_to_toml_raises_on_non_finite_float() -> None:
    cfg = config.Config()
    cfg.warm_start.bridge_settle_seconds = float("nan")

    with pytest.raises(
        config.ConfigError, match=r"^non-finite float not representable in TOML"
    ):
        config.to_toml(cfg)


def test_to_toml_raises_on_unsupported_value_type() -> None:
    cfg = config.Config()
    cfg.server.port = [1, 2, 3]  # type: ignore[assignment]

    with pytest.raises(config.ConfigError, match=r"^cannot serialize"):
        config.to_toml(cfg)


def test_write_default_creates_empty_overrides_file(tmp_path: Path) -> None:
    p = tmp_path / "nested" / "config.toml"

    config.write_default(p)

    text = p.read_text(encoding="utf-8")
    assert text.startswith("# PhysiClaw config.")
    assert tomllib.loads(text) == {}
    assert "physiclaw config show" in text


def test_write_default_creates_intermediate_parent_directories(
    tmp_path: Path,
) -> None:
    # `mkdir(parents=True)` — required because the deep parent chain
    # doesn't exist yet.
    p = tmp_path / "a" / "b" / "c" / "config.toml"

    config.write_default(p)

    assert p.is_file()


def test_write_default_is_noop_when_file_already_exists(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("# user-written content\n[server]\nport = 1\n", encoding="utf-8")

    config.write_default(p)

    assert (
        p.read_text(encoding="utf-8") == "# user-written content\n[server]\nport = 1\n"
    )


def test_write_default_returns_path_argument(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"

    assert config.write_default(p) == p


def test_get_returns_section_dataclass_for_section_name() -> None:
    cfg = config.Config()

    section = config.get(cfg, "server")

    assert section is cfg.server


def test_get_returns_field_value_for_dotted_path() -> None:
    cfg = config.Config()

    assert config.get(cfg, "engine.max_turns") == 300


def test_get_raises_on_empty_path() -> None:
    with pytest.raises(config.ConfigError, match=r"^empty path: ''$"):
        config.get(config.Config(), "")


def test_get_raises_when_path_contains_empty_segment() -> None:
    with pytest.raises(
        config.ConfigError, match=r"^empty path: 'engine\.\.max_turns'$"
    ):
        config.get(config.Config(), "engine..max_turns")


def test_get_walked_path_uses_dot_separator_in_error_message() -> None:
    # When the failing segment is at depth 2, the error message reports
    # the walked path as "section.field". Mutating the join sep would
    # render it as "sectionXX.XXfield".
    with pytest.raises(
        config.ConfigError,
        match=r"^'engine\.max_turns' is a leaf value, not a section$",
    ):
        config.get(config.Config(), "engine.max_turns.deeper")


def test_get_raises_when_descending_into_a_leaf_value() -> None:
    with pytest.raises(
        config.ConfigError, match=r"^'engine.max_turns' is a leaf value"
    ):
        config.get(config.Config(), "engine.max_turns.deeper")


def test_get_raises_when_segment_unknown_at_level() -> None:
    with pytest.raises(config.ConfigError, match=r"^unknown key 'mystery' at <root>"):
        config.get(config.Config(), "mystery")


# ---------- _coerce (private; exercised via set_dotted) ----------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("true", True),
        ("1", True),
        ("yes", True),
        ("on", True),
        ("TRUE", True),
        ("Yes", True),
        ("false", False),
        ("0", False),
        ("no", False),
        ("off", False),
    ],
)
def test_coerce_bool_accepts_known_variants(raw: str, expected: bool) -> None:
    assert config._coerce(raw, True) is expected


def test_coerce_bool_rejects_unknown_string() -> None:
    with pytest.raises(config.ConfigError, match=r"^can't parse 'maybe' as bool"):
        config._coerce("maybe", True)


def test_coerce_int_parses_decimal_string() -> None:
    assert config._coerce("42", 0) == 42


def test_coerce_int_rejects_non_numeric() -> None:
    with pytest.raises(config.ConfigError, match=r"^can't parse 'abc' as int"):
        config._coerce("abc", 0)


def test_coerce_float_parses_decimal_string() -> None:
    assert config._coerce("3.14", 0.0) == 3.14


def test_coerce_float_rejects_non_numeric() -> None:
    with pytest.raises(config.ConfigError, match=r"^can't parse 'pi' as float"):
        config._coerce("pi", 0.0)


def test_coerce_str_passes_through_unchanged() -> None:
    assert config._coerce("hello world", "default") == "hello world"


# ---------- _validate_dotted (private; exercised via set/unset_dotted) ----------


def test_validate_dotted_returns_section_and_field() -> None:
    assert config._validate_dotted("engine.max_turns") == ("engine", "max_turns")


@pytest.mark.parametrize(
    "bad",
    ["", "single", "a.b.c", ".trailing", "leading.", "."],
)
def test_validate_dotted_rejects_wrong_shape(bad: str) -> None:
    with pytest.raises(config.ConfigError, match=r"^key must be section\.field"):
        config._validate_dotted(bad)


def test_validate_dotted_rejects_unknown_section() -> None:
    with pytest.raises(config.ConfigError, match=r"^unknown section 'mystery'"):
        config._validate_dotted("mystery.field")


def test_validate_dotted_rejects_unknown_field_within_known_section() -> None:
    with pytest.raises(config.ConfigError, match=r"^unknown key 'mystery' at server"):
        config._validate_dotted("server.mystery")


def test_set_dotted_writes_value_to_existing_section(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[engine]\nmax_turns = 300\n", encoding="utf-8")

    config.set_dotted("engine.max_turns", "500", path=p)

    text = p.read_text(encoding="utf-8")
    assert "max_turns = 500" in text


def test_set_dotted_creates_section_when_absent(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"

    config.set_dotted("engine.max_turns", "200", path=p)

    assert p.is_file()
    assert "max_turns = 200" in p.read_text(encoding="utf-8")


def test_set_dotted_coerces_to_field_type(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"

    config.set_dotted("server.save_tool_calls", "yes", path=p)

    # After write, reload sees True (not the string "yes").
    cfg = config.load(p)
    assert cfg.server.save_tool_calls is True


def test_set_dotted_refreshes_module_level_CONFIG(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"

    config.set_dotted("engine.max_turns", "777", path=p)

    assert config.CONFIG.engine.max_turns == 777


def test_set_dotted_adds_section_to_existing_file_that_lacks_it(
    tmp_path: Path,
) -> None:
    # File exists with one section; setting a key in a different section
    # must add the new [section] block via tomlkit, not error out.
    p = tmp_path / "config.toml"
    p.write_text("[server]\nport = 8048\n", encoding="utf-8")

    config.set_dotted("engine.max_turns", "200", path=p)

    text = p.read_text(encoding="utf-8")
    assert "[engine]" in text
    assert "max_turns = 200" in text


def test_set_dotted_raises_on_unknown_dotted(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"

    with pytest.raises(config.ConfigError, match=r"^unknown section"):
        config.set_dotted("mystery.field", "x", path=p)


# ---------- operational log rotation ----------


@pytest.mark.parametrize("key", ["log_max_bytes", "log_backup_count"])
@pytest.mark.parametrize("value", [0, -1, "100", True])
def test_log_rotation_limits_reject_invalid_config(tmp_path, key, value):
    path = tmp_path / "config.toml"
    literal = {str: '"100"', bool: "true"}.get(type(value), str(value))
    path.write_text(f"[retention]\n{key} = {literal}\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match=key):
        config.load(path)


@pytest.mark.parametrize("key", ["log_max_bytes", "log_backup_count"])
def test_log_rotation_limit_can_be_configured_and_invalid_set_keeps_file(tmp_path, key):
    path = tmp_path / "config.toml"
    config.set_dotted(f"retention.{key}", "123", path)
    assert getattr(config.load(path).retention, key) == 123
    before = path.read_bytes()

    with pytest.raises(config.ConfigError, match="positive integer"):
        config.set_dotted(f"retention.{key}", "0", path)

    assert path.read_bytes() == before


def test_unset_dotted_removes_existing_key(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[engine]\nmax_turns = 999\n", encoding="utf-8")

    removed = config.unset_dotted("engine.max_turns", path=p)

    assert removed is True
    assert "max_turns" not in p.read_text(encoding="utf-8")


def test_unset_dotted_returns_false_when_file_missing(tmp_path: Path) -> None:
    p = tmp_path / "missing.toml"

    assert config.unset_dotted("engine.max_turns", path=p) is False


def test_unset_dotted_returns_false_when_key_absent(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[engine]\nmax_turns = 999\n", encoding="utf-8")

    assert config.unset_dotted("engine.max_attempts", path=p) is False


def test_unset_dotted_returns_false_when_section_absent(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[server]\nport = 8048\n", encoding="utf-8")

    assert config.unset_dotted("engine.max_turns", path=p) is False


def test_unset_dotted_surfaces_schema_error_on_non_table_section(
    tmp_path: Path,
) -> None:
    # Same strict-load guard as set_dotted — `camera = 3` must raise the
    # schema ConfigError, not a raw TypeError from indexing the tomlkit doc.
    p = tmp_path / "config.toml"
    p.write_text("camera = 3\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match=r"must be a table"):
        config.unset_dotted("camera.width", path=p)


def test_unset_dotted_refreshes_CONFIG_to_default(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[engine]\nmax_turns = 999\n", encoding="utf-8")

    config.unset_dotted("engine.max_turns", path=p)

    assert config.CONFIG.engine.max_turns == 300  # back to default


def test_provider_base_url_override_returns_none_when_file_missing(
    physiclaw_home: Path,
) -> None:
    assert model_ref.provider_base_url_override("openai") is None


def test_provider_base_url_override_returns_none_on_malformed_toml(
    physiclaw_home: Path,
) -> None:
    p = config.config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("[providers.openai\nbase_url = ...\n", encoding="utf-8")  # malformed

    assert model_ref.provider_base_url_override("openai") is None


def test_provider_base_url_override_returns_none_when_provider_absent(
    physiclaw_home: Path,
) -> None:
    p = config.config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('[providers.qwen]\nbase_url = "https://x.com"\n', encoding="utf-8")

    assert model_ref.provider_base_url_override("openai") is None


def test_provider_base_url_override_returns_string_when_present(
    physiclaw_home: Path,
) -> None:
    p = config.config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        '[providers.openai]\nbase_url = "https://proxy.example/v1"\n', encoding="utf-8"
    )

    assert model_ref.provider_base_url_override("openai") == "https://proxy.example/v1"


def test_provider_base_url_override_returns_none_for_non_string_value(
    physiclaw_home: Path,
) -> None:
    p = config.config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("[providers.openai]\nbase_url = 42\n", encoding="utf-8")

    assert model_ref.provider_base_url_override("openai") is None


def test_provider_base_url_override_returns_none_for_flat_providers_table(
    physiclaw_home: Path,
) -> None:
    # `[providers]\nopenai = "url"` — a natural flattening of the
    # documented table shape — passes load() (free-form section) and must
    # fail soft here, not AttributeError at provider construction.
    p = config.config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('[providers]\nopenai = "https://proxy.example/v1"\n', encoding="utf-8")

    assert model_ref.provider_base_url_override("openai") is None


# ---------- model_ref + model_ref_with_source ----------


def test_model_ref_raises_when_neither_env_nor_config_set() -> None:
    # Exact-equality on the full message so any prose drift fails the test.
    expected = (
        "no model configured.\n\n"
        "  Set an API key for your provider (e.g. anthropic or openai):\n"
        "    physiclaw models key <provider>\n"
        "  Select a model from the list shown:\n"
        "    physiclaw models use <provider>/<model>"
    )
    with pytest.raises(RuntimeError) as exc_info:
        model_ref.model_ref()
    assert str(exc_info.value) == expected


def test_model_ref_uses_env_var_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(model_ref.MODEL_ENV_VAR, "qwen/qwen3-plus")

    assert model_ref.model_ref() == "qwen/qwen3-plus"


def test_model_ref_falls_back_to_config_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config.CONFIG.agent.model = "openai/gpt-5"

    assert model_ref.model_ref() == "openai/gpt-5"


def test_model_ref_with_source_reports_env_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(model_ref.MODEL_ENV_VAR, "x/y")

    ref, source = model_ref.model_ref_with_source()

    assert ref == "x/y"
    assert source == "PHYSICLAW_MODEL env"


def test_model_ref_with_source_reports_config_origin() -> None:
    config.CONFIG.agent.model = "anthropic/claude-opus-4-7"

    ref, source = model_ref.model_ref_with_source()

    assert ref == "anthropic/claude-opus-4-7"
    assert source == "config.toml [agent] model"


def test_model_env_var_constant_pinned() -> None:
    assert model_ref.MODEL_ENV_VAR == "PHYSICLAW_MODEL"


def test_parse_model_ref_splits_on_first_slash() -> None:
    assert model_ref.parse_model_ref("qwen/qwen3-plus") == ("qwen", "qwen3-plus")


def test_parse_model_ref_keeps_extra_slashes_in_model_segment() -> None:
    assert model_ref.parse_model_ref("openrouter/openai/gpt-5") == (
        "openrouter",
        "openai/gpt-5",
    )


def test_parse_model_ref_raises_on_no_slash() -> None:
    expected = "model ref 'qwen-only' must be 'provider/model' (e.g. 'openai/gpt-5')"
    with pytest.raises(ValueError) as exc_info:  # noqa: PT011 -- exact message is asserted below.
        model_ref.parse_model_ref("qwen-only")
    assert str(exc_info.value) == expected


@pytest.mark.parametrize("bad", ["/model", "provider/", "/", "openai/ \t", " /model"])
def test_parse_model_ref_raises_on_empty_segment(bad: str) -> None:
    with pytest.raises(ValueError, match=r"empty provider or model segment"):
        model_ref.parse_model_ref(bad)


def test_resolve_provider_key_uses_first_matching_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALT_KEY", "from-alt")
    monkeypatch.setenv("MAIN_KEY", "from-main")

    key, source = model_ref.resolve_provider_key(
        ("MAIN_KEY", "ALT_KEY"), config_key="qwen_api_key"
    )

    assert key == "from-main"
    assert source == "MAIN_KEY env"


def test_resolve_provider_key_skips_empty_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAIN_KEY", "")  # empty — falsy
    monkeypatch.setenv("ALT_KEY", "from-alt")

    key, source = model_ref.resolve_provider_key(
        ("MAIN_KEY", "ALT_KEY"), config_key="qwen_api_key"
    )

    assert key == "from-alt"
    assert source == "ALT_KEY env"


def test_resolve_provider_key_falls_back_to_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config.CONFIG.provider.qwen_api_key = "from-config"

    key, source = model_ref.resolve_provider_key(
        ("UNSET_VAR",), config_key="qwen_api_key"
    )

    assert key == "from-config"
    assert source == "config.toml [provider] qwen_api_key"


def test_resolve_provider_key_returns_none_when_nothing_set() -> None:
    key, source = model_ref.resolve_provider_key(
        ("UNSET_VAR",), config_key="qwen_api_key"
    )

    assert key is None
    assert source is None


def test_resolve_provider_key_returns_none_for_unknown_config_key() -> None:
    # getattr(provider, unknown, "") returns "" (the default), so source
    # is None.
    key, source = model_ref.resolve_provider_key(
        ("UNSET_VAR",), config_key="not_a_real_key"
    )

    assert key is None
    assert source is None


def test_camera_exposure_keys_default_and_render() -> None:
    cfg = config.Config()

    assert cfg.camera.auto_exposure is False
    assert cfg.camera.exposure == -6

    out = config.to_toml(cfg, with_comments=True)
    assert "auto_exposure = false" in out
    assert "exposure = -6" in out


def test_server_url_env_override_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(config.SERVER_ENV_VAR, "http://other.host:9999")

    assert config.server_url() == "http://other.host:9999"


def test_server_url_defaults_to_config_host_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(config.SERVER_ENV_VAR, raising=False)

    assert config.server_url() == "http://127.0.0.1:8048"


def test_server_url_normalizes_wildcard_binds_to_loopback(
    monkeypatch: pytest.MonkeyPatch, mocker
) -> None:
    # A server can listen on 0.0.0.0/:: but a client can't dial them.
    monkeypatch.delenv(config.SERVER_ENV_VAR, raising=False)
    for wildcard in ("0.0.0.0", "::"):
        mocker.patch.object(config.CONFIG.server, "host", wildcard)
        assert config.server_url() == "http://127.0.0.1:8048"


def test_server_url_respects_custom_host_and_port(
    monkeypatch: pytest.MonkeyPatch, mocker
) -> None:
    monkeypatch.delenv(config.SERVER_ENV_VAR, raising=False)
    mocker.patch.object(config.CONFIG.server, "host", "192.168.1.7")
    mocker.patch.object(config.CONFIG.server, "port", 9000)

    assert config.server_url() == "http://192.168.1.7:9000"


# ---------- load(): type validation ----------


def test_load_rejects_quoted_number_for_float_field(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text('[vision]\nblur_threshold = "80"\n', encoding="utf-8")

    with pytest.raises(config.ConfigError, match=r"\[vision\] blur_threshold"):
        config.load(p)


def test_load_rejects_string_for_int_field(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text('[server]\nport = "8048"\n', encoding="utf-8")

    with pytest.raises(config.ConfigError, match="expected int, got str"):
        config.load(p)


def test_load_rejects_bool_for_int_field(tmp_path: Path) -> None:
    # TOML `true` is a Python bool, and bool subclasses int — must not pass.
    p = tmp_path / "config.toml"
    p.write_text("[engine]\nmax_turns = true\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match="expected int, got bool"):
        config.load(p)


def test_load_rejects_int_for_bool_field(tmp_path: Path) -> None:
    p = tmp_path / "config.toml"
    p.write_text("[camera]\nauto_exposure = 1\n", encoding="utf-8")

    with pytest.raises(config.ConfigError, match="expected bool, got int"):
        config.load(p)


def test_load_coerces_toml_int_for_float_field(tmp_path: Path) -> None:
    # `retry_backoff_seconds = 5` is the natural way to write a
    # whole-number float in TOML — accepted and coerced.
    p = tmp_path / "config.toml"
    p.write_text("[engine]\nretry_backoff_seconds = 5\n", encoding="utf-8")

    cfg = config.load(p)
    assert cfg.engine.retry_backoff_seconds == 5.0
    assert isinstance(cfg.engine.retry_backoff_seconds, float)
