"""Persisted model-discovery metadata.

The cache performs no network calls or provider construction. Both model
browsing and adapters may read it; model selection remains caller-owned.
"""

from collections.abc import Mapping


def model_id(model: Mapping[str, object]) -> str:
    """Read the ID guaranteed by both HTTP discovery and the local cache."""
    identifier = model["id"]
    assert isinstance(identifier, str)
    return identifier
