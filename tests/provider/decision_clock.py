"""Deadlines relative to the provider fixture's monotonic clock."""

DECISION_NOW = 100.0


def deadline(seconds: float = 5.0) -> float:
    return DECISION_NOW + seconds
