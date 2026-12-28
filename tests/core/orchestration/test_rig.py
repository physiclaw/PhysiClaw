"""Tests for `physiclaw.core.orchestration.rig` — HardwareRig.

Devices, calibration, the busy lock, lifecycle, and primitive
positioning moves. Gesture dispatch and the observation bracket are
covered in `test_orchestrator.py`; detectors in `test_perception.py`.
Hardware doubles come from this directory's conftest.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from physiclaw.core.hardware.camera import NATIVE_CAMERA
from physiclaw.core.hardware.grbl import NATIVE_SERIAL
from physiclaw.core.orchestration import rig as rig_mod
from physiclaw.core.orchestration.rig import HardwareRig

# ---------- Fixtures ----------


@pytest.fixture
def rig(at_double) -> HardwareRig:
    """Construct a HardwareRig and pre-mock the assistive_touch."""
    r = HardwareRig()
    r._assistive_touch = at_double()
    return r


# ---------- Construction / wiring ----------


def test_init_default_state() -> None:
    r = HardwareRig()

    assert r._arm is None
    assert r._cam is None
    assert r._bridge is None
    assert r._ready is False
    assert r.calibration is not None
    assert r._lock is not None


def test_attach_bridge(bridge_double) -> None:
    r = HardwareRig()
    bridge = bridge_double()

    r.attach_bridge(bridge)

    assert r.bridge is bridge


def test_bridge_property_none_before_assembly() -> None:
    assert HardwareRig().bridge is None


# ---------- ready / hardware_ready ----------


def test_ready_false_until_marked_and_hardware_up(rig, wire_rig) -> None:
    wire_rig(rig)
    rig.mark_ready()

    assert rig.ready is True


def test_ready_false_when_marked_but_hardware_down() -> None:
    r = HardwareRig()
    r.mark_ready()

    assert r.ready is False


def test_ready_false_when_work_frame_is_no_longer_pinned(rig, wire_rig) -> None:
    wire_rig(rig)
    rig.mark_ready()

    rig._origin_pinned = False

    assert rig.ready is False
    assert rig.status()["ready"] is False
    assert rig.status()["calibrated"] is False


def test_unvalidated_mappings_cannot_enable_gestures_or_skip_setup(rig, wire_rig):
    wire_rig(rig)
    rig.mark_ready()
    rig.calibration.validated = False

    assert not rig.ready
    assert not rig.status()["calibrated"]
    with pytest.raises(RuntimeError, match="Hardware not set up"), rig.engaged():
        pytest.fail("gesture ran before calibration passed validation")


def test_hardware_ready_requires_arm_cam_and_transforms(
    rig, arm_double, cam_double
) -> None:
    rig.calibration = MagicMock()
    rig.calibration.transforms_ready = False
    rig._arm = arm_double()
    rig._cam = cam_double()

    assert rig.hardware_ready is False


# ---------- spec'd doubles ----------


def test_arm_double_rejects_nonexistent_methods(rig, wire_rig) -> None:
    # Pins the drift guarantee this suite relies on: the hardware doubles
    # are spec'd, so production code calling a method StylusArm doesn't
    # have (the `frombuffer` rot) fails loudly instead of passing silently.
    wire_rig(rig)

    with pytest.raises(AttributeError):
        rig._arm.frombuffer(b"\x00")


def test_status_includes_calibration_summary(rig, wire_rig) -> None:
    wire_rig(rig)
    rig._arm.MOVE_DIRECTIONS = None  # alignment not set
    rig._assistive_touch.ready = False

    out = rig.status()

    assert out["arm"] is True
    assert out["camera"] is True
    assert out["bridge"] is False  # no bridge attached
    assert out["calibrated"] is True
    assert out["steps"] == {"step1": "OK"}


def test_status_includes_alignment_when_arm_aligned(rig, wire_rig) -> None:
    wire_rig(rig)
    rig._assistive_touch.ready = False

    out = rig.status()

    assert out["steps"]["alignment"] == "OK"


def test_status_includes_assistive_touch_when_ready(rig, wire_rig) -> None:
    wire_rig(rig)

    out = rig.status()

    assert "assistive_touch" in out["steps"]
    assert "0.050" in out["steps"]["assistive_touch"]


def test_status_includes_bridge_connected(rig, bridge_double) -> None:
    bridge = bridge_double()
    bridge.connected = True
    rig.attach_bridge(bridge)

    out = rig.status()

    assert out["bridge"] is True


def test_status_reports_layout_learned(rig, mocker) -> None:
    mocker.patch(
        "physiclaw.core.orchestration.rig._layout_learned",
        return_value=True,
    )

    assert rig.status()["layout_learned"] is True


def test_status_reports_layout_not_learned(rig, mocker) -> None:
    mocker.patch(
        "physiclaw.core.orchestration.rig._layout_learned",
        return_value=False,
    )

    assert rig.status()["layout_learned"] is False


# ---------- _layout_learned (reads the marker agent.layout writes) ----------


def _write_layout(physiclaw_home, payload: str) -> None:
    from physiclaw.common import paths

    paths.screen_layout_dir().mkdir(parents=True, exist_ok=True)
    paths.screen_layout_json().write_text(payload, encoding="utf-8")


def test_layout_learned_false_when_file_missing(physiclaw_home) -> None:
    assert rig_mod._layout_learned() is False


def test_layout_learned_true_when_marker_set(physiclaw_home) -> None:
    _write_layout(physiclaw_home, '{"layout_learned": true}')

    assert rig_mod._layout_learned() is True


def test_layout_learned_false_when_marker_unset(physiclaw_home) -> None:
    _write_layout(physiclaw_home, '{"send": [0, 0, 1, 1], "layout_learned": false}')

    assert rig_mod._layout_learned() is False


@pytest.mark.parametrize("value", ['"false"', "1", "[" * 257 + "0" + "]" * 257])
def test_status_rejects_malformed_layout_markers(physiclaw_home, rig, value):
    _write_layout(physiclaw_home, '{"layout_learned": ' + value + "}")

    assert rig.status()["layout_learned"] is False


def test_layout_learned_false_when_marker_absent(physiclaw_home) -> None:
    _write_layout(physiclaw_home, '{"send": [0, 0, 1, 1]}')

    assert rig_mod._layout_learned() is False


def test_layout_learned_false_on_malformed_json(physiclaw_home) -> None:
    _write_layout(physiclaw_home, "{ not json")

    assert rig_mod._layout_learned() is False


def test_layout_learned_round_trips_with_screen_layout_record(physiclaw_home) -> None:
    # The agent-side writer and the core-side reader must agree: once
    # `record()` captures the final box, the rig sees learned=True.
    from physiclaw.agent import layout

    assert rig_mod._layout_learned() is False
    for page, field, bbox in [
        ("spotlight", "spotlight_input", [0.1, 0.55, 0.9, 0.65]),
        ("spotlight", "spotlight_paste", [0.3, 0.45, 0.5, 0.5]),
        ("spotlight", "backspace", [0.85, 0.85, 0.95, 0.92]),
        ("spotlight", "return", [0.85, 0.85, 0.95, 0.92]),
        ("spotlight", "space", [0.3, 0.85, 0.7, 0.95]),
        ("chat-no-keyboard", "chat_input_kb_hidden", [0.1, 0.9, 0.7, 0.96]),
        ("chat-keyboard", "chat_input_kb_visible", [0.1, 0.55, 0.7, 0.65]),
        ("chat-keyboard", "send", [0.85, 0.55, 0.98, 0.65]),
        ("chat-keyboard", "chat_paste", [0.3, 0.45, 0.5, 0.5]),
    ]:
        layout.record(page, field, bbox, app="wechat")

    assert rig_mod._layout_learned() is True


def test_require_hardware_raises_when_not_ready() -> None:
    r = HardwareRig()

    with pytest.raises(RuntimeError, match="Hardware not set up"):
        r.require_hardware()


def test_require_hardware_passes_when_ready(rig, wire_rig) -> None:
    wire_rig(rig)

    rig.require_hardware()


def test_require_arm_and_cam_raise_before_setup() -> None:
    r = HardwareRig()

    with pytest.raises(RuntimeError, match="Arm not connected"):
        r.require_arm()
    with pytest.raises(RuntimeError, match="Camera not connected"):
        r.require_cam()


def test_require_arm_and_cam_return_connected_hardware(rig, wire_rig) -> None:
    wire_rig(rig)

    assert rig.require_arm() is rig.arm
    assert rig.require_cam() is rig.cam


def test_require_assistive_touch_raises_when_not_ready(rig) -> None:
    rig._assistive_touch.ready = False

    with pytest.raises(RuntimeError, match="AssistiveTouch not calibrated"):
        rig.require_assistive_touch()


def test_require_assistive_touch_returns_calibrated(rig, wire_rig) -> None:
    wire_rig(rig)
    assert rig.require_assistive_touch() is rig._assistive_touch


# ---------- AssistiveTouch operations ----------


def test_take_screenshot_wires_at_with_rig_devices(rig, wire_rig) -> None:
    wire_rig(rig)
    rig._bridge = MagicMock()
    rig._assistive_touch.take_screenshot.return_value = b"PNG"

    rig.acquire()  # AT operations require the hardware lock
    out = rig.take_screenshot(timeout=7.0)
    rig.release()

    assert out == b"PNG"
    rig._assistive_touch.take_screenshot.assert_called_once_with(
        rig._arm, rig._bridge, rig.transforms.pct_to_grbl, timeout=7.0
    )


def test_at_long_press_wires_at_with_rig_devices(rig, wire_rig) -> None:
    wire_rig(rig)

    rig.acquire()
    rig.at_long_press()
    rig.release()

    rig._assistive_touch.long_press.assert_called_once_with(
        rig._arm, rig.transforms.pct_to_grbl
    )


def test_sync_clipboard_timeout_defers_to_expire_text(
    rig, wire_rig, bridge_double
) -> None:
    # The timeout path must NOT clear_text() directly: a late Shortcut
    # fetching between the wait timing out and the clear would receive
    # the text while we report it didn't. expire_text decides under the
    # bridge lock — and "already fetched" counts as a late success.
    wire_rig(rig)
    bridge = bridge_double()
    bridge.wait_clipboard.return_value = False
    bridge.expire_text.return_value = True
    rig.attach_bridge(bridge)

    rig.acquire()
    try:
        assert rig.sync_clipboard("x", timeout=0.01) is True
    finally:
        rig.release()

    bridge.expire_text.assert_called_once_with()
    bridge.clear_text.assert_not_called()


def test_sync_clipboard_timeout_without_fetch_returns_false(
    rig, wire_rig, bridge_double
) -> None:
    wire_rig(rig)
    bridge = bridge_double()
    bridge.wait_clipboard.return_value = False
    bridge.expire_text.return_value = False
    rig.attach_bridge(bridge)

    rig.acquire()
    try:
        assert rig.sync_clipboard("x", timeout=0.01) is False
    finally:
        rig.release()

    bridge.expire_text.assert_called_once_with()


def test_assert_locked_raises_when_lock_not_held(rig, wire_rig) -> None:
    """Caller-must-hold-lock methods fail loudly instead of silently
    touching hardware unserialized."""
    wire_rig(rig)

    with pytest.raises(RuntimeError, match="hardware lock not held"):
        rig.move_to_bbox_center([0.0, 0.0, 1.0, 1.0])
    with pytest.raises(RuntimeError, match="hardware lock not held"):
        rig.take_screenshot()
    with pytest.raises(RuntimeError, match="hardware lock not held"):
        rig.at_long_press()
    rig._arm.rapid_to.assert_not_called()
    rig._assistive_touch.take_screenshot.assert_not_called()
    rig._assistive_touch.long_press.assert_not_called()


# ---------- acquire / release / locked / engaged ----------


def test_acquire_raises_when_already_held(rig) -> None:
    rig.acquire()
    try:
        with pytest.raises(RuntimeError, match="busy"):
            rig.acquire()
    finally:
        rig.release()


def test_locked_acquires_and_releases_without_parking(rig, wire_rig) -> None:
    # The primitive holds the lock only — no auto-park (that's engaged()'s job,
    # and setup/warm-start callers must not move the arm on exit).
    wire_rig(rig)

    with rig.locked():
        pass

    rig._arm.rapid_to.assert_not_called()  # did NOT park
    # Lock released — re-acquire should succeed.
    rig.acquire()
    rig.release()


def test_locked_does_not_require_hardware() -> None:
    # Unlike engaged(), the primitive skips the require_hardware() gate — the
    # connect/warm-start callers acquire it before hardware is even connected.
    r = HardwareRig()  # nothing wired: hardware_ready is False

    with r.locked():  # no raise (engaged() would raise "Hardware not set up")
        pass

    r.acquire()  # lock was released on exit
    r.release()


def test_rig_revision_tracks_even_failed_operations_at_the_same_timestamp(rig, mocker):
    mocker.patch.object(rig_mod, "time").time.return_value = 123.0
    rig.acquire()
    rig.release()
    first = rig.revision

    with pytest.raises(RuntimeError, match="failed"), rig.locked():
        raise RuntimeError("failed")

    assert rig.revision.number == first.number + 1
    assert first.finished_at == rig.revision.finished_at == 123.0
    assert not rig.busy


def test_rejected_precondition_does_not_move_or_retire_current_targets(rig, wire_rig):
    arm, _ = wire_rig(rig)
    before = rig.revision

    def reject():
        rig.assert_locked()
        raise ValueError("stale")

    with pytest.raises(ValueError, match="stale"), rig.engaged(check=reject):
        pytest.fail("rejected action ran")

    arm.rapid_to.assert_not_called()
    assert rig.revision == before
    assert not rig.busy


def test_engaged_acquires_and_parks_on_exit(rig, wire_rig) -> None:
    wire_rig(rig)
    rig.calibration.pct_to_grbl_mm.return_value = (5.0, 6.0)

    with rig.engaged():
        pass

    rig._arm.rapid_to.assert_called_once_with(5.0, 6.0)
    # Lock released — re-acquire should succeed.
    rig.acquire()
    rig.release()


def test_engaged_swallows_park_exception(rig, wire_rig) -> None:
    wire_rig(rig)
    rig._arm.rapid_to.side_effect = RuntimeError("arm jammed")

    # park() exception inside engaged() must not surface.
    with rig.engaged():
        pass
    rig.acquire()  # lock should have been released anyway
    rig.release()


def test_required_park_preserves_the_action_error_and_releases_rig(rig, wire_rig):
    arm, _ = wire_rig(rig)
    arm.rapid_to.side_effect = RuntimeError("arm jammed")
    with pytest.raises(ValueError, match="blocked"), rig.engaged(require_park=True):
        raise ValueError("blocked")
    arm.rapid_to.assert_called_once()
    rig.acquire()
    rig.release()


# ---------- connect_arm / connect_camera ----------


def test_connect_arm_logs_reported_firmware(mocker, rig, arm_double, caplog) -> None:
    firmware = "Paw 1.2.3-rc.1+build.2"
    arm = arm_double()
    arm.setup.return_value = firmware
    mocker.patch.object(rig_mod, "StylusArm", return_value=arm)

    with caplog.at_level("INFO", logger=rig_mod.__name__):
        rig.connect_arm()

    (ready,) = [r for r in caplog.records if getattr(r, "console", False)]
    assert ready.console_message == f"Arm ready — {firmware}"


def test_connect_arm_closes_existing(mocker, rig, arm_double) -> None:
    old = arm_double()
    rig._arm = old
    new = arm_double()
    new.MOVE_DIRECTIONS = None
    mocker.patch.object(rig_mod, "StylusArm", return_value=new)

    rig.connect_arm()

    old.close.assert_called_once()
    new.setup.assert_called_once()
    assert rig._arm is new


def test_connect_arm_applies_cached_mapping(
    mocker, arm_double, diag_10_20_affine
) -> None:
    r = HardwareRig()
    r.calibration.pct_to_grbl = diag_10_20_affine
    new = arm_double()
    mocker.patch.object(rig_mod, "StylusArm", return_value=new)

    r.connect_arm()

    new.set_direction_mapping.assert_called_once_with((10.0, 0.0), (0.0, 20.0))


def test_restore_park_origin_repins_from_park_spot(
    rig, arm_double, diag_10_20_affine
) -> None:
    # diag(10, 20) affine → park (-0.1, -0.05) maps to GRBL (-1.0, -1.0).
    rig._arm = arm_double()
    rig.calibration.pct_to_grbl = diag_10_20_affine

    assert rig.restore_park_origin() is True
    rig._arm.set_work_position.assert_called_once_with(-1.0, -1.0)


def test_restore_park_origin_noop_without_arm(diag_10_20_affine) -> None:
    r = HardwareRig()
    r.calibration.pct_to_grbl = diag_10_20_affine

    assert r.restore_park_origin() is False  # arm not connected


def test_restore_park_origin_noop_without_calibration(rig, arm_double) -> None:
    rig._arm = arm_double()
    # pct_to_grbl is None on a fresh bundle → no target to re-pin.

    assert rig.restore_park_origin() is False
    rig._arm.set_work_position.assert_not_called()


def test_connect_camera_closes_existing(mocker, cam_double) -> None:
    r = HardwareRig()
    old = cam_double()
    r._cam = old
    new = cam_double()
    mocker.patch.object(rig_mod, "Camera", return_value=new)

    r.connect_camera(2)

    old.close.assert_called_once()
    assert r._cam is new


def test_connect_camera_propagates_rotation(mocker, cam_double) -> None:
    r = HardwareRig()
    r.calibration.cam_rotation = 90
    new = cam_double()
    mocker.patch.object(rig_mod, "Camera", return_value=new)

    r.connect_camera(0)

    assert new.rotation == 90


def test_connect_camera_clears_ready_to_force_a_re_settle(mocker, cam_double) -> None:
    # A fresh Camera (live AF, default exposure) must not inherit the old
    # camera's "ready" — the next become_ready has to re-settle it.
    r = HardwareRig()
    r.mark_ready()
    mocker.patch.object(rig_mod, "Camera", return_value=cam_double())

    r.connect_camera(0)

    assert r._ready is False


def test_disconnect_camera_clears_ready(cam_double) -> None:
    r = HardwareRig()
    r._cam = cam_double()
    r.mark_ready()

    r.disconnect_camera()

    assert r._ready is False


def test_apply_bundle_to_arm_noop_when_no_arm() -> None:
    r = HardwareRig()
    r._apply_bundle_to_arm()


def test_park_noop_when_arm_none() -> None:
    r = HardwareRig()
    r.park()


def test_park_noop_when_pct_to_grbl_unset(rig, wire_rig) -> None:
    wire_rig(rig)
    rig.calibration.pct_to_grbl_mm.return_value = None

    rig.park()

    rig._arm.rapid_to.assert_not_called()


def test_park_moves_arm_to_off_screen(rig, wire_rig) -> None:
    wire_rig(rig)

    rig.park()

    rig._arm.rapid_to.assert_called_once_with(5.0, 6.0)
    rig._arm.wait_idle.assert_called_once()


def test_move_to_bbox_center_raises_when_uncalibrated() -> None:
    r = HardwareRig()

    r.acquire()
    with pytest.raises(RuntimeError, match="Screen calibration not done"):
        r.move_to_bbox_center([0.1, 0.1, 0.2, 0.2])
    r.release()


def test_move_to_bbox_center_dispatches(rig, wire_rig) -> None:
    wire_rig(rig)

    rig.acquire()
    rig.move_to_bbox_center([0.0, 0.0, 1.0, 1.0])
    rig.release()

    rig._arm.rapid_to.assert_called_once()


def test_move_to_bbox_center_requires_arm(rig, wire_rig) -> None:
    # Calibrated transforms but no arm — the honest accessor must raise,
    # not AttributeError on None.
    wire_rig(rig)
    rig._arm = None

    rig.acquire()
    with pytest.raises(RuntimeError, match="Arm not connected"):
        rig.move_to_bbox_center([0.0, 0.0, 1.0, 1.0])
    rig.release()


# ---------- accessor properties ----------


def test_arm_and_assistive_touch_properties(rig, arm_double) -> None:
    rig._arm = arm_double()

    assert rig.arm is rig._arm
    assert rig.assistive_touch is rig._assistive_touch


def test_shutdown_closes_arm_and_camera(rig, arm_double, cam_double) -> None:
    # Uncalibrated fixture (pct_to_grbl is None) → park has no target, so
    # teardown falls back to homing.
    rig._arm = arm_double()
    rig._cam = cam_double()

    arm, cam = rig.arm, rig.cam
    rig.shutdown()

    arm.lift_stylus.assert_called_once()
    arm.return_to_origin.assert_called_once()
    arm.close.assert_called_once()
    cam.close.assert_called_once()


def test_shutdown_parks_off_screen_when_calibrated_and_pinned(
    rig, arm_double, cam_double
) -> None:
    # With calibration loaded AND the frame pinned, teardown rests the tip
    # at the same off-screen park spot used between taps — not the machine
    # origin — so the phone stays clear for placement / removal.
    rig._arm = arm_double()
    rig._cam = cam_double()
    rig.calibration.pct_to_grbl = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rig.restore_park_origin()

    arm, cam = rig.arm, rig.cam
    rig.shutdown()

    arm.lift_stylus.assert_called_once()
    arm.return_to_origin.assert_not_called()
    # park() drives a fast move to the calibrated park coordinate.
    arm.rapid_to.assert_called_once_with(-0.1, -0.05)
    arm.close.assert_called_once()
    cam.close.assert_called_once()


def test_shutdown_never_moves_the_arm_in_an_unpinned_frame(
    rig, arm_double, cam_double
) -> None:
    # The interrupted-resume window: affine loaded, frame never re-pinned.
    rig._arm = arm_double()
    rig._cam = cam_double()
    rig.calibration.pct_to_grbl = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    arm, cam = rig.arm, rig.cam
    rig.shutdown()

    arm.rapid_to.assert_not_called()
    arm.return_to_origin.assert_not_called()
    arm.close.assert_called_once()  # handles still released
    cam.close.assert_called_once()


def test_park_refuses_an_unpinned_frame(rig, arm_double) -> None:
    # The gate lives on park() itself, so engaged()'s auto-park, the
    # wizard's failure park, and teardown all inherit it.
    rig._arm = arm_double()
    rig.calibration.pct_to_grbl = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    rig.park()
    rig._arm.rapid_to.assert_not_called()

    rig.restore_park_origin()
    rig.park()
    rig._arm.rapid_to.assert_called_once_with(-0.1, -0.05)


def test_connect_arm_unpins_the_frame(rig, mocker, arm_double) -> None:
    # Every arm.setup() re-zeroes the frame at the resting position, so a
    # reconnect must invalidate the previous pin.
    rig.calibration.pct_to_grbl = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rig._arm = arm_double()
    rig.restore_park_origin()
    mocker.patch(
        "physiclaw.core.orchestration.rig.StylusArm", return_value=arm_double()
    )

    rig.connect_arm()
    arm = rig.arm
    rig.shutdown()

    assert rig.origin_pinned is False
    arm.rapid_to.assert_not_called()


def test_install_arm_calibration_pins_and_wires_the_arm(rig, arm_double) -> None:
    # The one way a probe-confirmed affine lands: affine set, direction mapping
    # propagated, frame trusted — three facts one call can't split.
    rig._arm = arm_double()

    rig.install_arm_calibration(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

    assert rig.origin_pinned is True
    rig._arm.set_direction_mapping.assert_called_once_with((1.0, 0.0), (0.0, 1.0))
    rig.park()
    rig._arm.rapid_to.assert_called_once_with(-0.1, -0.05)


def test_borrow_arm_calibration_seats_affine_without_pin(rig, arm_double) -> None:
    # The provisional door: the affine lands so from_park can reach the
    # screen, but no pin (that comes from restore_park_origin at the
    # physical park spot) and no direction-mapping propagation — nothing
    # claims a probe confirmed it.
    rig._arm = arm_double()
    rig._origin_pinned = True
    rig.calibration.validated = True

    rig.borrow_arm_calibration(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

    assert rig.calibration.pct_to_grbl is not None
    assert rig.origin_pinned is False
    assert not rig.calibration.validated
    rig._arm.set_direction_mapping.assert_not_called()


def test_uninstall_arm_calibration_drops_affine_and_pin(rig, arm_double) -> None:
    # install's undo, for the failed from_park probe: mapping_a must not
    # read OK off a borrowed affine, and a pin without an affine models
    # nothing — the two drop together, and park goes back to refusing.
    rig._arm = arm_double()
    rig.install_arm_calibration(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

    rig.uninstall_arm_calibration()

    assert rig.calibration.pct_to_grbl is None
    assert rig.origin_pinned is False
    rig._arm.reset_mock()
    rig.park()  # defensive: nothing to model, no motion
    rig._arm.rapid_to.assert_not_called()


def test_shutdown_waits_briefly_for_a_held_lock_then_proceeds(rig, arm_double) -> None:
    # An atexit shutdown must not hang behind a stuck lock holder — after
    # the bounded wait it closes handles and NOTHING else: even a pinned
    # frame can't be trusted from outside the lock (the holder may be
    # mutating it right now), so the timeout teardown is motion-free.
    rig._arm = arm_double()
    rig.calibration.pct_to_grbl = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rig.restore_park_origin()  # pinned — and still no move on timeout
    rig._arm.reset_mock()
    rig._lock.acquire()
    rig._lock_owner = 12345  # held by another thread

    arm = rig.arm
    rig.shutdown(lock_timeout=0.05)  # returns despite the held lock

    arm.rapid_to.assert_not_called()
    arm.return_to_origin.assert_not_called()
    arm.lift_stylus.assert_not_called()  # coil handled by close()
    arm.close.assert_called_once()
    assert rig._lock.locked()  # shutdown did not steal or release it


def test_require_hardware_rejects_an_unpinned_frame(rig, wire_rig) -> None:
    # A mid-session arm reconnect that never re-pinned would land every
    # gesture off by the park vector — fail loudly, not tap a stale frame.
    wire_rig(rig)
    rig.calibration.pct_to_grbl = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rig._origin_pinned = False

    with pytest.raises(RuntimeError, match="not pinned"):
        rig.require_hardware()


def test_status_reports_origin_pinned(rig, wire_rig) -> None:
    wire_rig(rig)
    rig._assistive_touch.ready = False

    assert rig.status()["origin_pinned"] is True
    rig._origin_pinned = False
    assert rig.status()["origin_pinned"] is False


def test_shutdown_handles_no_hardware() -> None:
    r = HardwareRig()

    r.shutdown()


def test_shutdown_continues_when_coil_release_fails(
    rig, arm_double, cam_double
) -> None:
    # With the spring release unconfirmed, close both devices without dragging
    # the tip across the screen.
    rig._arm = arm_double()
    rig._arm.lift_stylus.side_effect = RuntimeError("serial timeout")
    rig._cam = cam_double()

    arm, cam = rig.arm, rig.cam
    rig.shutdown()  # swallows the error

    arm.return_to_origin.assert_not_called()
    arm.rapid_to.assert_not_called()
    arm.close.assert_called_once()
    cam.close.assert_called_once()


def test_shutdown_continues_when_arm_close_fails(rig, arm_double, cam_double) -> None:
    # Camera must still close even if the arm teardown raises.
    rig._arm = arm_double()
    rig._arm.return_to_origin.side_effect = RuntimeError("GRBL alarm")
    rig._arm.close.side_effect = RuntimeError("port gone")
    rig._cam = cam_double()

    arm, cam = rig.arm, rig.cam
    rig.shutdown()

    arm.close.assert_called_once()  # attempted despite the prior failure
    cam.close.assert_called_once()


def test_shutdown_swallows_camera_close_failure(rig, cam_double) -> None:
    rig._cam = cam_double()
    rig._cam.close.side_effect = RuntimeError("camera busy")

    rig.shutdown()


def test_connect_camera_seeds_bundle_focus_into_the_camera(mocker, cam_double) -> None:
    # The lens position is a calibration constant — seeded at
    # construction so the first open is already pinned (see
    # hardware/focus.py).
    r = HardwareRig()
    r.calibration.cam_focus = 137.0
    ctor = mocker.patch.object(rig_mod, "Camera", return_value=cam_double())

    r.connect_camera(0)

    ctor.assert_called_once_with(0, focus_value=137.0, backend=NATIVE_CAMERA)


def test_connect_camera_seeds_no_focus_without_a_bundle_value(
    mocker, cam_double
) -> None:
    # Fresh setup: the mapping step hasn't pinned the lens yet.
    r = HardwareRig()
    ctor = mocker.patch.object(rig_mod, "Camera", return_value=cam_double())

    r.connect_camera(0)

    ctor.assert_called_once_with(0, focus_value=None, backend=NATIVE_CAMERA)


def test_acquire_with_wait_outlasts_short_contention(rig) -> None:
    # The TOOL path waits out background contention (exposure retune,
    # watchdog frame) instead of dying busy — the immediate form still
    # raises, so background work keeps failing open.
    from concurrent.futures import ThreadPoolExecutor

    from tests.timing_helpers import WAIT_TIMEOUT, ObservedLock

    rig._lock = ObservedLock(rig._lock)
    rig.acquire()
    with pytest.raises(RuntimeError, match="busy"):
        rig.acquire()
    rig._lock.contended.clear()

    def acquire_and_release():
        rig.acquire(wait_seconds=WAIT_TIMEOUT)
        rig.release()

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(acquire_and_release)
        try:
            assert rig._lock.contended.wait(WAIT_TIMEOUT)
        finally:
            rig.release()
        waiter.result(timeout=WAIT_TIMEOUT)


def test_engaged_waits_for_the_lock(rig, mocker) -> None:
    # The TOOL sites pass a wait; fail-open callers keep the immediate
    # default (engaged() with no wait still raises busy instantly).
    from concurrent.futures import ThreadPoolExecutor

    from tests.timing_helpers import WAIT_TIMEOUT, ObservedLock

    mocker.patch.object(rig, "require_hardware")
    mocker.patch.object(rig, "park")
    rig._lock = ObservedLock(rig._lock)
    rig.acquire()

    def engage():
        with rig.engaged(wait_seconds=WAIT_TIMEOUT):
            pass

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(engage)
        try:
            assert rig._lock.contended.wait(WAIT_TIMEOUT)
        finally:
            rig.release()
        waiter.result(timeout=WAIT_TIMEOUT)


def test_regression_shutdown_reports_disconnected_and_rejects_further_work(
    rig, wire_rig
):
    wire_rig(rig)
    rig.mark_ready()

    rig.shutdown()

    assert rig.arm is None
    assert rig.cam is None
    assert not rig.ready
    assert not rig.origin_pinned
    with pytest.raises(RuntimeError, match="shut down"):
        rig.acquire()


def test_regression_shutdown_closes_camera_that_finishes_connecting_late(
    mocker, cam_double
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tests.timing_helpers import WAIT_TIMEOUT

    rig = HardwareRig()
    opening, finish = threading.Event(), threading.Event()
    camera = cam_double()

    def open_camera(*args, **kwargs):
        opening.set()
        assert finish.wait(WAIT_TIMEOUT)
        return camera

    def connect():
        with rig.locked():
            rig.connect_camera(0)

    mocker.patch.object(rig_mod, "Camera", side_effect=open_camera)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(connect)
        try:
            assert opening.wait(WAIT_TIMEOUT)
            rig.shutdown(lock_timeout=0)
        finally:
            finish.set()
        with pytest.raises(RuntimeError, match="shut down"):
            future.result(timeout=WAIT_TIMEOUT)

    assert rig.cam is None
    camera.close.assert_called_once()


def test_regression_engaged_rechecks_devices_after_waiting_for_lock(rig, wire_rig):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tests.timing_helpers import WAIT_TIMEOUT

    wire_rig(rig)
    checked = threading.Event()
    original = rig.calibration

    class CalibrationDuringWait:
        pct_to_grbl = None
        validated = True

        @property
        def transforms_ready(self):
            checked.set()
            return True

        def pct_to_grbl_mm(self, *args):
            return original.pct_to_grbl_mm(*args)

    def gesture():
        with rig.engaged(wait_seconds=WAIT_TIMEOUT):
            return "entered"

    rig.calibration = CalibrationDuringWait()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with rig.locked():
            future = pool.submit(gesture)
            assert checked.wait(WAIT_TIMEOUT)
            rig.disconnect_camera()
        with pytest.raises(RuntimeError, match="Hardware not set up"):
            future.result(timeout=WAIT_TIMEOUT)

    rig.arm.rapid_to.assert_not_called()


@pytest.mark.parametrize("stage", ["gesture", "wait"])
def test_regression_cancelled_clipboard_sync_retires_queued_text(
    rig, wire_rig, mocker, stage
):
    from physiclaw.core.bridge import BridgeState

    wire_rig(rig)
    bridge = BridgeState()
    rig.attach_bridge(bridge)
    failures = {"gesture": rig.assistive_touch, "wait": bridge}
    methods = {"gesture": "long_press", "wait": "wait_clipboard"}
    mocker.patch.object(failures[stage], methods[stage], side_effect=KeyboardInterrupt)

    with rig.locked(), pytest.raises(KeyboardInterrupt):
        rig.sync_clipboard("cancelled fixture", timeout=0)

    assert bridge.current_text() is None
    assert bridge.fetch_text() is None


def test_regression_failed_arm_reconnect_drops_old_origin_pin(mocker, rig, wire_rig):
    wire_rig(rig)
    rig.mark_ready()
    mocker.patch.object(rig_mod, "StylusArm", side_effect=RuntimeError("unplugged"))

    with pytest.raises(RuntimeError, match="unplugged"):
        rig.connect_arm()

    assert rig.arm is None
    assert not rig.origin_pinned
    assert not rig.ready


def test_regression_camera_close_failure_does_not_keep_closed_device_live(
    rig, wire_rig
):
    wire_rig(rig)
    rig.mark_ready()
    rig.cam.close.side_effect = RuntimeError("close failed")

    with pytest.raises(RuntimeError, match="close failed"):
        rig.disconnect_camera()

    assert rig.cam is None
    assert not rig.ready


@pytest.mark.parametrize("stage", ["lift_stylus", "return_to_origin", "close"])
def test_regression_shutdown_interrupt_still_closes_every_device(
    rig, arm_double, cam_double, stage
):
    arm, cam = arm_double(), cam_double()
    rig._arm, rig._cam = arm, cam
    getattr(arm, stage).side_effect = KeyboardInterrupt

    rig.shutdown()
    rig.shutdown()

    arm.close.assert_called_once()
    cam.close.assert_called_once()
    assert rig.arm is None
    assert rig.cam is None


def test_shutdown_late_ready_completion_does_not_revive_rig(rig, wire_rig):
    wire_rig(rig)
    rig.shutdown()

    rig.mark_ready()

    assert not rig.ready
    assert not rig.hardware_ready


def test_connect_arm_setup_failure_closes_unpublished_device(mocker, arm_double):
    rig = HardwareRig()
    arm = arm_double()
    arm.setup.side_effect = RuntimeError("setup failed")
    mocker.patch.object(rig_mod, "StylusArm", return_value=arm)

    with pytest.raises(RuntimeError, match="setup failed"):
        rig.connect_arm()

    arm.close.assert_called_once()
    assert rig.arm is None
    assert not rig.origin_pinned


def test_regression_late_arm_open_closes_without_running_setup(mocker, arm_double):
    rig = HardwareRig()
    arm = arm_double()

    def open_arm(*, backend):
        assert backend is NATIVE_SERIAL
        rig.shutdown(lock_timeout=0)
        return arm

    mocker.patch.object(rig_mod, "StylusArm", side_effect=open_arm)

    with rig.locked(), pytest.raises(RuntimeError, match="shut down"):
        rig.connect_arm()

    arm.setup.assert_not_called()
    arm.close.assert_called_once()
    assert rig.arm is None


@pytest.mark.parametrize("stage", ["gesture", "wait"])
def test_regression_cancelled_clipboard_sync_retires_already_fetched_text(
    rig, wire_rig, mocker, stage
):
    from physiclaw.core.bridge import BridgeState

    wire_rig(rig)
    bridge = BridgeState()
    rig.attach_bridge(bridge)
    failures = {"gesture": rig.assistive_touch, "wait": bridge}
    methods = {"gesture": "long_press", "wait": "wait_clipboard"}

    def fetch_then_cancel(*args, **kwargs):
        assert bridge.fetch_text() == "cancelled fixture"
        raise KeyboardInterrupt

    mocker.patch.object(failures[stage], methods[stage], side_effect=fetch_then_cancel)

    with rig.locked(), pytest.raises(KeyboardInterrupt):
        rig.sync_clipboard("cancelled fixture", timeout=0)

    assert bridge.current_text() is None
    assert bridge.fetch_text() is None


def test_regression_shutdown_handles_camera_detached_between_reads(
    rig, arm_double, cam_double
):
    arm, cam = arm_double(), cam_double()

    # Force a disconnect in the old check-then-read window. Real lock
    # holders can detach a camera while timeout teardown runs.
    class ConcurrentCamera:
        def __bool__(self):
            rig.disconnect_camera()
            return True

        def close(self):
            cam.close()

    rig._arm, rig._cam = arm, ConcurrentCamera()
    rig._origin_pinned = True
    rig._lock.acquire()

    try:
        rig.shutdown(lock_timeout=0)
    finally:
        rig._lock.release()

    arm.close.assert_called_once()
    cam.close.assert_called_once()
    assert rig.arm is None
    assert rig.cam is None
    assert not rig.origin_pinned


def test_acquire_shutdown_during_wait_releases_lock_before_rejecting(rig):
    import threading

    lock = threading.Lock()

    class ShutdownDuringAcquire:
        def acquire(self, timeout):
            acquired = lock.acquire(timeout=timeout)
            if acquired:
                rig.shutdown(lock_timeout=0)
            return acquired

        def release(self):
            lock.release()

    rig._lock = ShutdownDuringAcquire()

    with pytest.raises(RuntimeError, match="shut down"):
        rig.acquire()

    assert not lock.locked()


def test_connect_arm_shutdown_during_setup_closes_unpublished_device(
    mocker, arm_double
):
    rig = HardwareRig()
    arm = arm_double()
    arm.setup.side_effect = rig.shutdown
    mocker.patch.object(rig_mod, "StylusArm", return_value=arm)

    with rig.locked(), pytest.raises(RuntimeError, match="shut down"):
        rig.connect_arm()

    arm.close.assert_called_once()
    assert rig.arm is None


@pytest.mark.parametrize("device", ["arm", "camera"])
def test_connect_late_device_preserves_shutdown_error_when_close_also_fails(
    rig, mocker, arm_double, cam_double, device, caplog
):
    handles = {"arm": arm_double(), "camera": cam_double()}
    constructors = {"arm": "StylusArm", "camera": "Camera"}
    connects = {"arm": rig.connect_arm, "camera": lambda: rig.connect_camera(0)}
    handle = handles[device]
    handle.close.side_effect = OSError("unplugged during close")

    def open_after_shutdown(*args, **kwargs):
        rig.shutdown()
        return handle

    mocker.patch.object(rig_mod, constructors[device], side_effect=open_after_shutdown)

    with rig.locked(), pytest.raises(RuntimeError, match="shut down"):
        connects[device]()

    handle.close.assert_called_once()
    assert "close after failed setup also failed" in caplog.text
    assert rig.arm is None
    assert rig.cam is None
