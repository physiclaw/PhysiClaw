"""Shared JSON number checks for deadlines, counters and elapsed time."""

import math
import sys

import pytest
from hypothesis import given
from hypothesis import strategies as st

from physiclaw.common.numbers import is_finite_number


@given(st.floats())
def test_float_acceptance_matches_finiteness(value: float) -> None:
    assert is_finite_number(value) == math.isfinite(value)


@pytest.mark.parametrize("sign", [-1, 1])
def test_integer_range_ends_at_largest_finite_float(sign: int) -> None:
    limit = int(sys.float_info.max)

    assert is_finite_number(sign * limit)
    assert not is_finite_number(sign * (limit + 1))
    assert not is_finite_number(sign * 10**1000)


@pytest.mark.parametrize("value", [True, False, None, "0", [], {}])
def test_non_numbers_are_not_coerced(value: object) -> None:
    assert not is_finite_number(value)
