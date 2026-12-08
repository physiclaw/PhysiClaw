"""Validate cron expressions and calculate when scheduled jobs can fire."""

import datetime as dt
import re

from croniter import CroniterError, croniter


def validate_schedule(schedule: str) -> None:
    """Raise ValueError unless the schedule expands to five deterministic cron fields."""
    error = (
        f"invalid cron expression: {schedule!r} "
        "(expected a deterministic 5-field schedule)"
    )
    # Expand aliases such as @daily before counting fields. Random R fields would change the
    # schedule each time the jobs file is loaded.
    try:
        fields, _ = croniter.expand(schedule)
    except CroniterError as exc:
        raise ValueError(error) from exc
    if len(fields) != 5 or re.search(r"\br\b", schedule, re.IGNORECASE):
        raise ValueError(error)


def matches_now(schedule: str, now: dt.datetime) -> bool:
    """Return whether the expression matches the minute containing now."""
    return croniter.match(schedule, now.replace(second=0, microsecond=0))


def next_fire(schedule: str, after: dt.datetime) -> dt.datetime | None:
    """Return the next matching time strictly after the supplied time."""
    return croniter(schedule, after).get_next(dt.datetime)


def min_fire_gap(
    schedule: str, start: dt.datetime, samples: int = 5
) -> dt.timedelta | None:
    """Return the smallest interval observed between successive scheduled times.

    Sample at least two days of allowed clock times unless a one-minute gap
    already establishes the minimum. Sparse schedules use their actual dates.
    """
    clock = croniter(schedule, start)
    minutes, hours = clock.expanded[:2]
    fires_per_day = (60 if minutes == ["*"] else len(minutes)) * (
        24 if hours == ["*"] else len(hours)
    )
    prev = clock.get_next(dt.datetime)
    smallest: dt.timedelta | None = None
    for _ in range(max(samples, 2 * fires_per_day)):
        nxt = clock.get_next(dt.datetime)
        gap = nxt - prev
        if smallest is None or gap < smallest:
            smallest = gap
        if smallest <= dt.timedelta(minutes=1):
            break  # Five-field cron cannot fire more frequently.
        prev = nxt
    return smallest
