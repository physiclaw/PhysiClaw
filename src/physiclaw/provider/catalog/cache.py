"""Persist model discovery results for offline browsing and capability lookups.

A provider's cached list does not restrict which model IDs users can select.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
from pathlib import Path

from physiclaw.common import paths
from physiclaw.common.log_style import console_text
from physiclaw.common.logger.session_artifacts import write_json_atomic
from physiclaw.common.text import read_text
from physiclaw.provider.catalog import model_id

log = logging.getLogger(__name__)

_DIR = paths.HOME / "discovered"


def cache_path(provider_id: str) -> Path:
    return _DIR / f"{provider_id}.json"


def save(provider_id: str, models: list[dict[str, object]]) -> None:
    """Save the model list with a UTC timestamp. Filesystem failures are logged so
    discovery can continue.
    """
    payload: dict[str, object] = {
        "fetched_at": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "models": models,
    }
    try:
        _DIR.mkdir(parents=True, exist_ok=True)
        write_json_atomic(cache_path(provider_id), payload)
    except OSError as e:
        log.warning(
            "failed to write discovered cache for %s: %s",
            provider_id,
            e,
            extra={
                "console_message": f"Could not save {provider_id} model list: {console_text(e)}"
            },
        )


def load(provider_id: str) -> list[dict[str, object]]:
    """Return cached model entries with nonblank IDs, or an empty list when the cache
    is missing, unreadable, or malformed.
    """
    try:
        payload = json.loads(read_text(cache_path(provider_id)))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as e:  # ValueError covers JSON + UTF-8 decode
        log.warning(
            "failed to read discovered cache for %s: %s",
            provider_id,
            e,
            extra={
                "console_message": f"Cached {provider_id} model list unavailable — run `physiclaw models discover {provider_id}`: {console_text(e, 120)}"
            },
        )
        return []
    if not isinstance(payload, dict):
        return []
    models = payload.get("models")
    if not isinstance(models, list):
        return []
    return [
        m
        for m in models
        if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"].strip()
    ]


def model_ids(provider_id: str) -> set[str]:
    return {model_id(m) for m in load(provider_id)}
