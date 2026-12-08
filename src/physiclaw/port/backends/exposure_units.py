"""Convert manual exposure settings to the units used by USB cameras."""


def ticks_from_log2_seconds(exposure: int) -> int:
    """Convert log2 seconds to the nearest 100-microsecond tick, with a minimum of one."""
    return max(1, round((2.0**exposure) * 10_000))
