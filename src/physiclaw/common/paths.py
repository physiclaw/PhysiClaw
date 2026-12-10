"""Resolve user data paths and locate files supplied by a source checkout.

The user data root defaults to ~/.physiclaw. Set PHYSICLAW_HOME before importing
this module to select a different root and disable source-tree pack discovery.
"""

import functools
import json
import os
from pathlib import Path

from physiclaw.common.pack_format import PACK_FILENAME
from physiclaw.common.text import read_text

HOME: Path = Path(os.environ.get("PHYSICLAW_HOME", "~/.physiclaw")).expanduser()
LOG_DIR: Path = HOME / "log"

# Whether the source-tree pack layer is eligible — decided ONCE at
# import, beside HOME and by the same knob: setting PHYSICLAW_HOME
# means "this exact home and nothing layered under it" (tests, probes).
# Tests toggle it with monkeypatch.setattr, like HOME itself.
SOURCE_LAYER: bool = "PHYSICLAW_HOME" not in os.environ

# Drafts and editor files can live beside published pack files.
SKIP_PREFIXES = ("_", ".")


def is_skipped(name: str) -> bool:
    return name.startswith(SKIP_PREFIXES)


def leaf_files(root: Path, suffix: str) -> list[Path]:
    """``<root>/*<suffix>``, sorted, minus the skip convention — the one
    walk every leaf-file lister takes (macros, prompts, stray routes),
    so the rule is read in one place. An absent root is no files."""
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.glob(f"*{suffix}") if p.is_file() and not is_skipped(p.name)
    )


def leaf_dirs(root: Path) -> list[Path]:
    """``<root>/*/``, sorted, minus the skip convention — `leaf_files`'
    twin for the folder walk (a pack's entry folders, an entry's
    subfolders). An absent root is no folders."""
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and not is_skipped(p.name))


def marked_subdirs(dirs: list[Path], marker: str) -> set[str]:
    """Subdir names bearing ``marker`` across a search path — the one
    union the pack lister takes, with the one skip convention."""
    names: set[str] = set()
    for root in dirs:
        if not root.is_dir():
            continue
        names.update(
            d.name
            for d in root.iterdir()
            if d.is_dir() and not is_skipped(d.name) and (d / marker).exists()
        )
    return names


@functools.cache
def _checkout_root() -> Path | None:
    root = Path(__file__).resolve().parents[3]
    if (root / "pyproject.toml").exists() and (root / "playbooks").is_dir():
        return root
    return None


def source_root() -> Path | None:
    """The repo checkout physiclaw runs from (editable install, `uv run`
    in the tree) — None on an installed wheel or when ``SOURCE_LAYER``
    is off."""
    return _checkout_root() if SOURCE_LAYER else None


def _layered(primary: Path, sub: str) -> list[Path]:
    dirs = [primary]
    root = source_root()
    if root is not None and (root / sub).is_dir():
        dirs.append(root / sub)
    return dirs


def playbooks_dirs() -> list[Path]:
    """The pack search path, precedence first: the local home (an
    installed pack shadows the same-named tree pack — this is THE
    layering rule; `macros_dirs` and the artifact listers follow it),
    then the source tree's ``playbooks/`` when running from a checkout —
    so repo edits are live in dev without an install step. Writes always
    target ``playbooks_dir()`` (the home)."""
    return _layered(playbooks_dir(), "playbooks")


# The user channel: `playbooks/channel/<im>/` is a pack per IM app, and
# `channel/ACTIVE.txt` holds the one word naming the folder in use. One
# folder needs no file.
CHANNEL_DIRNAME = "channel"
CHANNEL_ACTIVE_FILENAME = "ACTIVE.txt"


def channel_folder(root: Path) -> tuple[Path | None, str | None]:
    """The IM folder the channel under ``root`` resolves to, or why
    none does: (folder, None) / (None, the gap) / (None, None) when
    ``root`` holds no channel at all."""
    base = root / CHANNEL_DIRNAME
    if not base.is_dir():
        return None, None
    folders = sorted(marked_subdirs([base], PACK_FILENAME))
    active = base / CHANNEL_ACTIVE_FILENAME
    where = f"{CHANNEL_DIRNAME}/{CHANNEL_ACTIVE_FILENAME}"
    if active.is_file():
        word = read_text(active).strip()
        if word in folders:
            return base / word, None
        have = ", ".join(folders) or "none"
        return None, f"{where} names {word!r}, which is not an IM folder here ({have})"
    if len(folders) == 1:
        return base / folders[0], None
    if not folders:
        return None, f"{CHANNEL_DIRNAME}/ holds no IM folder with {PACK_FILENAME}"
    return (
        None,
        f"{CHANNEL_DIRNAME}/ holds {', '.join(folders)} — write {where} naming one",
    )


def channel_root() -> tuple[Path | None, str | None]:
    """The channel's pack folder, or why there is none: the first search
    dir holding a channel dir at all decides (the layering rule, the
    home first) — a misconfigured home channel is reported, never
    silently shadowed by the tree's template."""
    for d in playbooks_dirs():
        folder, why = channel_folder(d)
        if folder is not None or why is not None:
            return folder, why
    return None, None


def pack_root(app: str) -> Path:
    """The directory pack ``app`` loads from — the first search dir
    carrying ``<app>/APP.yml``; the home dir (the write target) when
    none does. The channel is the one pack that lives a level down
    (`channel_root`), so its root's name is the IM, not the app."""
    if app == CHANNEL_DIRNAME:
        folder, _ = channel_root()
        return folder if folder is not None else playbooks_dir() / CHANNEL_DIRNAME
    for d in playbooks_dirs():
        if (d / app / PACK_FILENAME).exists():
            return d / app
    return playbooks_dir() / app


def pack_gap(app: str) -> str:
    """Why ``app`` has no manifest to load — the channel's own reason
    (`channel_root`) when it has one, else the plain fact."""
    if app == CHANNEL_DIRNAME:
        _, gap = channel_root()
        if gap is not None:
            return gap
    return f"no pack {app!r} on disk (missing {PACK_FILENAME})"


def macros_dirs() -> list[Path]:
    """The standalone-macro search path — home, then the source tree's
    ``macros/`` (the `playbooks_dirs` layering rule). Writes —
    recordings, stats — always target ``macros_dir()``."""
    return _layered(macros_dir(), "macros")


def ensure_dirs() -> None:
    """Create HOME and LOG_DIR. Safe to call repeatedly."""
    HOME.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def model_cache() -> Path:
    return HOME / "models"


def cache_dir() -> Path:
    """Scratch space for background-staged/prefetched artifacts — currently the
    update-notice stage marker (``cache/update.json``, written by Phase B and
    consumed by Phase A at the next startup). Safe to delete; regenerated on
    demand. Distinct from uv's own wheel cache, which the marker points into."""
    return HOME / "cache"


def omniparser_onnx() -> Path:
    return model_cache() / "omniparser_icon_detect" / "model.onnx"


def calibration_dir() -> Path:
    """Arm/camera/screen calibration state — ``bundle.json`` + ``cache/``.
    Cleared by ``physiclaw reset`` so a new phone gets re-calibrated."""
    return HOME / "calibration"


def calibration_bundle() -> Path:
    return calibration_dir() / "bundle.json"


def load_calibration_bundle() -> dict[str, object] | None:
    """Read+parse the bundle; metadata errors propagate for status diagnostics."""
    p = calibration_bundle()
    try:
        p.stat()  # exists() suppresses permission errors starting with Python 3.14.
    except FileNotFoundError:
        return None
    try:
        data = json.loads(read_text(p))
    except (OSError, ValueError):  # ValueError covers JSON + UTF-8 decode errors
        return None
    return data if isinstance(data, dict) else None


def calibration_cache_dir() -> Path:
    return calibration_dir() / "cache"


def viewport_cache() -> Path:
    return calibration_cache_dir() / "viewport.img"


def snapshots_dir() -> Path:
    return HOME / "snapshots"


def screenshots_dir() -> Path:
    return HOME / "screenshots"


def tool_calls_dir() -> Path:
    return HOME / "tool_calls"


def raw_camera_dir() -> Path:
    return HOME / "raw_camera"


def jobs_file() -> Path:
    return HOME / "jobs" / "jobs.md"


def memory_dir() -> Path:
    return HOME / "memory"


def memory_file() -> Path:
    """`memory/memory.md` — the persistent-fact store. The one spelling of
    the filename: `engine.memory` reads it for the SYSTEM prompt, the
    conductor for `memory.*` decision-context slices (which may not
    import engine behavior)."""
    return memory_dir() / "memory.md"


def skills_dir() -> Path:
    return HOME / "skills"


def macros_dir() -> Path:
    """User-authored gesture macros — one ``<name>.yml`` file per macro
    (rehearsed MCP-gesture sequences the agent runs via ``run_macro``), plus a
    single machine-written ``stats.json`` and the format ``README.md`` at the
    root. Only ``*.yml`` is scanned, so neither can be read as a macro."""
    return HOME / "macros"


def playbooks_dir() -> Path:
    """Self-contained conductor app packs — one ``<app>/`` dir per app
    holding its ``APP.yml`` manifest (meta, placeholders, landmarks,
    shared pages), one ``<playbook>/PLAYBOOK.yml`` folder per playbook
    (with its own ``macros/`` and ``prompts/``), and the pack's
    private ``macros/``.
    Geometry never lives here; it is captured on-device into
    ``learned_pages_dir()`` — device variance (iPhone models, iOS and app
    versions) makes shipped or authored geometry infeasible."""
    return HOME / "playbooks"


def debug_dir() -> Path:
    """Return the directory for the scripted thread, pending wake, and stepper position."""
    return HOME / "debug"


def debug_thread_file() -> Path:
    return debug_dir() / "thread.json"


def debug_wake_file() -> Path:
    return debug_dir() / "wake.json"


def learned_pages_dir() -> Path:
    """Machine-captured page geometry per app — ``<app>.json`` holding the
    learned half of each page fingerprint (anchor positions/tolerances,
    OCR variants), merged with the authored
    declarations at load. Deleting a file resets that app's capture
    without touching any authoring."""
    return HOME / "learned" / "pages"


def live_session_id() -> str | None:
    """The engine session currently running, per the cross-process
    marker the runtime maintains — None when absent or unreadable (CLI
    rehearsals, probes). One reader spelling: macro run logs and walk
    telemetry both tag their records with it."""
    try:
        marker = active_session_marker()
        if marker.exists():
            return marker.read_text(encoding="utf-8").strip() or None
    except (OSError, UnicodeError):
        pass
    return None


def learned_dismiss_dir() -> Path:
    """Return the directory for learned popup dismissals."""
    return HOME / "learned" / "dismiss"


def official_dir() -> Path:
    """Official skill pack synced from the site (``physiclaw skills sync
    official``). Kept separate from ``skills_dir()`` (user-authored): the
    sync owns this tree wholesale — an atomic swap replaces ``official/skills``
    on every run, so anything a user drops here is blown away. Layout::

        official/
        ├── source.json       (upstream manifest, extracted verbatim)
        ├── skills/<name>/…    (the mounted skills)
        └── .sync-state.json   (client-written sync bookkeeping)
    """
    return HOME / "official"


def official_skills_dir() -> Path:
    """The mounted official skills tree — a ``<name>/SKILL.md`` root like
    ``skills_dir()``. Empty until the first successful ``skills sync official``."""
    return official_dir() / "skills"


def pitfalls_dir() -> Path:
    """Agent-flagged turn-wasting traps — ``learned/pitfalls/pitfalls.md`` (the
    live list, always injected into SYSTEM after user skills) plus an
    append-only ``history.jsonl``. The agent only *appends* ≤3 items per
    long DONE session; a post-session curator consolidates and caps the list.
    Pitfalls-only (no how-to) sidesteps the self-praise that poisons an
    agent-authored 'working flow'."""
    return HOME / "learned" / "pitfalls"


def screen_layout_dir() -> Path:
    """Learned key input-box + on-screen-keyboard bboxes (Spotlight search,
    chat input with/without keyboard), captured on first run by the
    ``screen-layout`` skill via ``report_screen_layout``. Empty until
    learned — the runtime keys first-run setup on that emptiness."""
    return HOME / "screen-layout"


def screen_layout_json() -> Path:
    return screen_layout_dir() / "layout.json"


def screen_layout_md() -> Path:
    return screen_layout_dir() / "layout.md"


def runtime_state_file() -> Path:
    return HOME / "run" / "server.json"


def runtime_lock_file() -> Path:
    return runtime_state_file().with_suffix(".lock")


def macros_log_dir() -> Path:
    """Per-step forensic records of macro runs — one
    ``<macro-run-hex6>/{events.jsonl, images/}`` dir per run (the engine
    session layout in miniature), engine runs and CLI rehearsals alike.
    Read by `physiclaw macros runs`."""
    return LOG_DIR / "macros"


def sessions_dir() -> Path:
    """Per-session artifact dirs: sessions/<sid>/{events.jsonl, model.jsonl,
    summary.json, images/}."""
    return LOG_DIR / "sessions"


def setup_log_dir() -> Path:
    """Server-owned setup runs, named YYYYMMDD-HHMMSS-<6 hex digits>."""
    return LOG_DIR / "setup"


def active_session_marker() -> Path:
    """Cross-process pointer to the agent's current session id. The runtime
    writes the session id here at session start and clears it at close; the
    MCP-server process (a separate process — no shared memory) reads it,
    resolves the id to its session dir, and tees `server.log` there."""
    return HOME / "run" / "active-session"
