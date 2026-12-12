"""Validate numeric data shared by JSON readers and runtime contracts."""

import sys
from typing import TypeGuard


def is_finite_number(value: object) -> TypeGuard[int | float]:
    """Accept integers and floats in the finite float range, excluding booleans."""
    # math.isfinite can raise OverflowError on large integers.
    return (type(value) is int or type(value) is float) and (
        -sys.float_info.max <= value <= sys.float_info.max
    )
