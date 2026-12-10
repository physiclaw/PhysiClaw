"""Config file validation, explicit edits, backups and concurrent writes."""

import os
import re
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path

import pytest
from freezegun import freeze_time

from physiclaw.common import config, model_ref
from physiclaw.provider.client.base import BaseAPIProvider
from tests.support.assertions import present
from tests.symlink_helpers import symlink_to
from tests.timing_helpers import PROCESS_TIMEOUT


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch):
    monkeypatch.setattr(config, "CONFIG", config.Config())


def test_cli_writes_only_explicit_overrides(tmp_path):
    path = tmp_path / "config.toml"
    config.set_dotted("server.port", "9000", path)
    assert tomllib.loads(path.read_text(encoding="utf-8")) == {"server": {"port": 9000}}
    assert not list((tmp_path / "backups").glob("*.bak"))
    first = path.read_bytes()
    config.set_dotted("update.check", "false", path)
    assert tomllib.loads(path.read_text(encoding="utf-8")) == {
        "server": {"port": 9000},
        "update": {"check": False},
    }
    backups = list((tmp_path / "backups").glob("*.bak"))
    assert [backup.read_bytes() for backup in backups] == [first]
    config.load(path)
    assert list((tmp_path / "backups").glob("*.bak")) == backups
    assert not list(tmp_path.rglob("*.sha256"))


@pytest.mark.parametrize("key_field", [f.name for f in fields(config.ProviderConfig)])
@pytest.mark.parametrize("env_override", [False, True])
def test_full_file_preserves_all_credentials_and_custom_providers(
    physiclaw_home, monkeypatch, caplog, key_field, env_override
):
    from physiclaw.provider.services import registry

    provider_id = key_field.removesuffix("_api_key")
    vendor = registry._VENDORS[provider_id]
    adapter = vendor.chat or present(vendor.decision).create
    assert isinstance(adapter, type) and issubclass(adapter, BaseAPIProvider)
    credentials = adapter.credentials()
    for env_var in credentials.env_vars:
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.delenv(model_ref.MODEL_ENV_VAR, raising=False)
    if env_override:
        monkeypatch.setenv(credentials.env_vars[0], "synthetic-env-key")
        monkeypatch.setenv(model_ref.MODEL_ENV_VAR, "openai/env-model")

    cfg = config.Config()
    for field in fields(cfg.provider):
        setattr(cfg.provider, field.name, f'synthetic-{field.name}-\\"云')
    cfg.agent.model = "openrouter/openai/custom-model"
    cfg.decision.model = f"{provider_id}/custom-decision-model"
    path = config.config_path()
    original = (
        config.to_toml(cfg, with_comments=True)
        + f'\n[providers.{provider_id}]\nbase_url = "https://proxy.example.test/v1"\n'
        '[providers.custom]\nbase_url = "https://custom.example.test/v1"\n'
        'api_key = "synthetic-custom-key"\n'
        '[providers.custom.headers]\nAuthorization = "Bearer synthetic-token"\n'
    )
    path.write_text(original, encoding="utf-8")
    cfg.providers = {
        provider_id: "https://proxy.example.test/v1",
        "custom": "https://custom.example.test/v1",
    }

    config.CONFIG = config.load(path)
    assert cfg == config.CONFIG
    expected_key = (
        "synthetic-env-key" if env_override else getattr(cfg.provider, key_field)
    )
    assert (
        model_ref.resolve_provider_key(credentials.env_vars, credentials.config_key)[0]
        == expected_key
    )
    assert adapter._resolved_base_url() == "https://proxy.example.test/v1"
    assert model_ref.model_ref() == (
        "openai/env-model" if env_override else cfg.agent.model
    )
    assert path.read_text(encoding="utf-8") == original
    assert not (physiclaw_home / "backups").exists()
    assert not caplog.text


@pytest.mark.parametrize("contents", ["", "[server]\nport = 9000\n", None])
def test_current_or_missing_file_is_not_rewritten(tmp_path, contents):
    path = tmp_path / "config.toml"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    config.load(path)
    assert path.exists() is (contents is not None)
    if contents is not None:
        assert path.read_text(encoding="utf-8") == contents
    assert not list((tmp_path / "backups").glob("*.bak"))


@pytest.mark.parametrize(
    "invalid",
    [
        b"[server]\nportt = 9000\n",
        b"[server]\nport = '9000'\n",
        b"[unknown]\nvalue = true\n",
        b"[server\n",
        b"# bad UTF-8 \xff\n",
        b"[providers.custom]\nbase_url = 7\n",
        b"[update]\nauto = false\n",
        b"[claude]\nmax_attempts = 3\n",
        b"[provider]\nname = 'qwen'\n",
    ],
)
def test_invalid_config_is_never_rewritten(tmp_path, invalid):
    path = tmp_path / "config.toml"
    path.write_bytes(invalid)
    files = set(tmp_path.iterdir())
    with pytest.raises(config.ConfigError):
        config.load(path)
    assert set(tmp_path.iterdir()) == files
    with pytest.raises(config.ConfigError):
        config.set_dotted("server.port", "9123", path)
    assert path.read_bytes() == invalid
    assert not list((tmp_path / "backups").glob("*.bak"))


@pytest.mark.parametrize(
    "target", ["tempfile.mkstemp", "os.fsync", "pathlib.Path.replace"]
)
def test_write_failure_keeps_original_and_allows_retry(tmp_path, mocker, target):
    path = tmp_path / "config.toml"
    original = b"[server]\nport = 9123\n"
    path.write_bytes(original)
    patched = mocker.patch(target, side_effect=PermissionError("read only"))
    with pytest.raises(PermissionError):
        config.set_dotted("server.port", "9000", path)
    mocker.stop(patched)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
    config.set_dotted("server.port", "9000", path)
    assert config.load(path).server.port == 9000
    for backup in (tmp_path / "backups").glob("*.bak"):
        assert backup.read_bytes() == original


@pytest.mark.parametrize("edited", [False, True])
def test_explicit_default_stays_pinned_in_new_overrides_file(tmp_path, edited):
    path = tmp_path / "config.toml"
    config.set_dotted("server.port", "8048", path)
    if edited:
        path.write_text(
            path.read_text(encoding="utf-8") + "# manual comment\n", encoding="utf-8"
        )
    before = path.read_bytes()
    config.load(path)
    assert path.read_bytes() == before
    assert tomllib.loads(path.read_text(encoding="utf-8"))["server"]["port"] == 8048
    assert not list((tmp_path / "backups").glob("*.bak"))


def test_manual_edits_are_backed_up_before_the_next_write(tmp_path):
    path = tmp_path / "config.toml"
    config.set_dotted("server.port", "9000", path)
    original = path.read_bytes() + (
        b'\n[provider]\nopenai_api_key = "manual-secret" # keep this key\n'
        b'[agent]\nmodel = "openai/custom-model"\n'
    )
    path.write_bytes(original)
    files = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}

    assert config.load(path).provider.openai_api_key == "manual-secret"
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == files
    assert not list((tmp_path / "backups").glob("*.bak"))

    config.set_dotted("server.port", "9123", path)
    assert [p.read_bytes() for p in (tmp_path / "backups").glob("*.bak")] == [original]
    cfg = config.load(path)
    assert cfg.provider.openai_api_key == "manual-secret"
    assert cfg.agent.model == "openai/custom-model"
    assert cfg.server.port == 9123
    assert "# keep this key" in path.read_text(encoding="utf-8")


def test_unset_removes_override_and_inherits_defaults(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[update]\ncheck = false\n", encoding="utf-8")
    config.set_dotted("update.check", "true", path)
    assert config.unset_dotted("update.check", path) is True
    assert config.load(path).update.check is True
    assert tomllib.loads(path.read_text(encoding="utf-8")).get("update", {}) == {}


def test_edit_preserves_symlink(tmp_path):
    path = tmp_path / "config.toml"
    original = b"[server]\nport = 9123\n"
    path.write_bytes(original)
    link = tmp_path / "linked.toml"
    symlink_to(link, path)
    config.set_dotted("server.port", "9000", link)
    assert link.is_symlink()
    assert config.load(path).server.port == 9000
    assert next((tmp_path / "backups").glob("*.bak")).read_bytes() == original


def test_handwritten_defaults_stay_explicit(tmp_path):
    path = tmp_path / "config.toml"
    original = b"# My explicit choice\n[server]\nport = 8048 # keep this port\n"
    path.write_bytes(original)
    config.load(path)
    assert path.read_bytes() == original
    config.set_dotted("update.check", "false", path)
    assert tomllib.loads(path.read_text(encoding="utf-8"))["server"]["port"] == 8048
    assert "port = 8048 # keep this port" in path.read_text(encoding="utf-8")


def test_timestamped_history_keeps_five_backups_and_noop_writes_are_idle(tmp_path):
    path = tmp_path / "config.toml"
    config.set_dotted("server.port", "9000", path)
    state = tmp_path / "backups"
    other = state / "other.toml.20260101T120000.abcdefgh.bak"
    other.write_text("keep unrelated history", encoding="utf-8")
    originals = []
    with freeze_time("2026-10-26 15:30:45"):
        for port in range(9001, 9008):
            originals.append(path.read_bytes())
            config.set_dotted("server.port", str(port), path)
    backups = list(state.glob("config.toml.*.bak"))
    assert len(backups) == 5
    assert {p.read_bytes() for p in backups} == set(originals[-5:])
    assert all(
        re.fullmatch(r"config\.toml\.20261026T153045\.[a-z0-9_]+\.bak", p.name)
        for p in backups
    )
    if os.name != "nt":
        assert state.stat().st_mode & 0o777 == 0o700
        assert all(p.stat().st_mode & 0o777 == 0o600 for p in backups)
    assert other.read_text(encoding="utf-8") == "keep unrelated history"

    files = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    config.load(path)
    config.set_dotted("server.port", "9007", path)
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == files


def test_rotation_keeps_new_backup_when_older_backups_have_future_times(tmp_path):
    path = tmp_path / "config.toml"
    config.set_dotted("server.port", "9000", path)
    original = path.read_bytes()
    directory = tmp_path / "backups"
    future = path.stat().st_mtime_ns + 10**15
    for index in range(5):
        backup = directory / f"config.toml.20990101T000000.{index}.bak"
        backup.write_text(f"older snapshot {index}", encoding="utf-8")
        os.utime(backup, ns=(future, future))

    config.set_dotted("server.port", "9123", path)

    backups = list(directory.glob("*.bak"))
    assert len(backups) == 5
    assert original in [backup.read_bytes() for backup in backups]


@pytest.mark.parametrize("clock_step", [0, -1], ids=["fixed-clock", "backwards-clock"])
def test_rotation_keeps_latest_snapshots_when_backup_mtimes_tie(
    tmp_path, mocker, clock_step
):
    path = tmp_path / "config.toml"
    config.set_dotted("server.port", "9000", path)
    suffixes = iter("gfedcba")

    def create_backup(*, prefix, suffix, dir):
        # Reverse filename order so a random-name tie-break cannot look correct.
        name = Path(dir) / f"{prefix}{next(suffixes)}{suffix}"
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0)
        return os.open(name, flags, 0o600), str(name)

    backup_config = config._backup_config

    def coarse_backup(target, original):
        backup = backup_config(target, original)
        os.utime(backup, ns=(1_700_000_000_000_000_000,) * 2)
        return backup

    mocker.patch.object(tempfile, "mkstemp", side_effect=create_backup)
    mocker.patch.object(config, "_backup_config", side_effect=coarse_backup)
    originals = []
    with freeze_time("2026-10-26 15:30:45") as clock:
        for port in range(9001, 9008):
            originals.append(path.read_bytes())
            config.set_dotted("server.port", str(port), path)
            clock.tick(clock_step)

    config.load(path)
    backups = list((tmp_path / "backups").glob("config.toml.*.bak"))
    assert len(backups) == 5
    assert {backup.read_bytes() for backup in backups} == set(originals[-5:])


def test_failed_write_preserves_config_and_history(tmp_path, mocker):
    path = tmp_path / "config.toml"
    for port in range(9000, 9006):
        config.set_dotted("server.port", str(port), path)
    before = path.read_bytes()
    history = {p: p.read_bytes() for p in (tmp_path / "backups").glob("*.bak")}
    mocker.patch.object(config, "write_text_atomic", side_effect=OSError("disk full"))

    with pytest.raises(OSError, match="disk full"):
        config.set_dotted("server.port", "9999", path)

    assert path.read_bytes() == before
    assert all(p.read_bytes() == data for p, data in history.items())


def test_cli_edit_detects_external_change_during_backup(tmp_path, mocker):
    path = tmp_path / "config.toml"
    config.set_dotted("server.port", "9000", path)
    original = path.read_bytes()
    concurrent = b"[server]\nport = 9001\n"
    backup = config._backup_config

    def external_edit(target, data):
        backup(target, data)
        target.write_bytes(concurrent)

    mocker.patch.object(config, "_backup_config", side_effect=external_edit)
    with pytest.raises(config.ConfigError, match="changed during update"):
        config.set_dotted("server.port", "9999", path)
    assert path.read_bytes() == concurrent
    assert next((tmp_path / "backups").glob("*.bak")).read_bytes() == original


def test_concurrent_process_writers_preserve_both_edits(physiclaw_home):
    # Hold the first writer just after its read. The second must report lock
    # contention before it can read, then include the first writer's update.
    config.set_dotted("provider.openai_api_key", "synthetic-secret")
    first_script = """
from physiclaw.common import config, model_ref
read_document = config._config_document
def paused_read(original, path):
    print('read', flush=True)
    input()
    return read_document(original, path)
config._config_document = paused_read
config.set_dotted('server.port', '9123')
"""
    second_script = """
from contextlib import contextmanager
from physiclaw.common import config, model_ref
from physiclaw.port import locks as file_lock
try_lock = file_lock._try_lock
reported = False
@contextmanager
def observed_lock(path):
    global reported
    try:
        with try_lock(path):
            yield
    except file_lock.FileLockBusy:
        if not reported:
            print('waiting', flush=True)
            reported = True
        raise
file_lock._try_lock = observed_lock
config.set_dotted('agent.model', 'openai/custom-model')
print('done', flush=True)
"""
    processes = []
    with ThreadPoolExecutor(max_workers=1) as reader:
        try:
            for script, expected in [
                (first_script, "read"),
                (second_script, "waiting"),
            ]:
                process = subprocess.Popen(
                    [sys.executable, "-c", script],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                processes.append(process)
                assert process.stdout is not None
                assert (
                    reader.submit(process.stdout.readline)
                    .result(timeout=PROCESS_TIMEOUT)
                    .strip()
                    == expected
                )
            _, err = processes[0].communicate("\n", timeout=PROCESS_TIMEOUT)
            assert processes[0].returncode == 0, err
            _, err = processes[1].communicate(timeout=PROCESS_TIMEOUT)
            assert processes[1].returncode == 0, err
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=PROCESS_TIMEOUT)

    cfg = config.load()
    assert cfg.server.port == 9123
    assert cfg.agent.model == "openai/custom-model"
    assert cfg.provider.openai_api_key == "synthetic-secret"
