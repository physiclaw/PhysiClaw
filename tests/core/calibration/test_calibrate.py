"""The calibration facade exports the steps used by setup and warm start."""

from __future__ import annotations

import pytest

from physiclaw.core.calibration import (
    arm_cal,
    at_verify,
    calibrate,
    camera_frame,
    camera_map,
    validate,
    viewport,
)

_EXPECTED_HOME = {
    "TILT_ALIGNED_THRESHOLD": arm_cal,
    "calibrate_arm": arm_cal,
    "calibrate_camera_frame": camera_frame,
    "compute_camera_mapping": camera_map,
    "measure_viewport_shift": viewport,
    "trace_screen_edge": validate,
    "validate_calibration": validate,
    "verify_assistive_touch": at_verify,
}


def test_facade_all_matches_expected_surface() -> None:
    assert sorted(calibrate.__all__) == sorted(_EXPECTED_HOME)


@pytest.mark.parametrize("name", sorted(_EXPECTED_HOME))
def test_facade_reexports_alias_the_implementation(name: str) -> None:
    assert getattr(calibrate, name) is getattr(_EXPECTED_HOME[name], name)
