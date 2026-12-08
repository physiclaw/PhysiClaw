"""Verify calibration restoration, startup ordering and failure recovery with simulated devices."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from physiclaw.core.bridge import CalibrationState
from physiclaw.core.calibration import state
from physiclaw.core.geometry import ViewportShift
from physiclaw.core.hardware.iphone import AssistiveTouch
from physiclaw.core.server import net, warm_start
from tests.core.conftest import wire_locked

# ---------- wait_for_port re-export ----------


def test_wait_for_port_is_re_exported_from_net() -> None:
    # Callers still do `warm_start.wait_for_port` / `from ...warm_start import
    # wait_for_port`; keep that pointing at the real implementation in net.
    assert warm_start.wait_for_port is net.wait_for_port


# ---------- try_resume: early-return branches ----------


def test_try_resume_returns_false_when_no_bundle(
    mocker, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    mocker.patch("physiclaw.core.calibration.state.Calibration.load", return_value=None)

    with caplog.at_level(logging.ERROR, logger="physiclaw.core.server.warm_start"):
        result = warm_start.try_resume(
            cam_index_override=None,
            physiclaw=MagicMock(),
            calib=MagicMock(),
            phone=MagicMock(),
        )

    assert result is False
    assert any(
        "no calibration bundle on disk" in r.getMessage() for r in caplog.records
    )


def test_try_resume_returns_false_when_bundle_incomplete(
    mocker, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    fake_cal = MagicMock()
    fake_cal.complete = False
    fake_cal.viewport_shift = None
    fake_cal.screen_dimension = None
    fake_cal.cam_rotation = 0
    mocker.patch(
        "physiclaw.core.calibration.state.Calibration.load",
        return_value=fake_cal,
    )
    fake_app = MagicMock()

    with caplog.at_level(logging.ERROR, logger="physiclaw.core.server.warm_start"):
        result = warm_start.try_resume(
            cam_index_override=None,
            physiclaw=fake_app,
            calib=MagicMock(),
            phone=MagicMock(),
        )

    assert result is False
    assert any("bundle on disk is incomplete" in r.getMessage() for r in caplog.records)


def test_try_resume_returns_false_when_hardware_connect_raises(
    mocker, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    fake_cal = MagicMock()
    fake_cal.complete = True
    fake_cal.viewport_shift = None
    fake_cal.screen_dimension = None
    fake_cal.cam_index = 0
    fake_cal.cam_rotation = 0
    mocker.patch(
        "physiclaw.core.calibration.state.Calibration.load",
        return_value=fake_cal,
    )
    fake_app = MagicMock()
    fake_app.rig.connect_arm.side_effect = RuntimeError("port unavailable")

    with caplog.at_level(logging.ERROR, logger="physiclaw.core.server.warm_start"):
        result = warm_start.try_resume(
            cam_index_override=None,
            physiclaw=fake_app,
            calib=MagicMock(),
            phone=MagicMock(),
        )

    assert result is False
    assert any(
        "hardware reconnect failed: port unavailable" in r.getMessage()
        for r in caplog.records
    )


# ---------- try_resume: post-connect flow ----------


def _ready_bundle() -> MagicMock:
    """A complete-and-loaded Calibration mock."""
    cal = MagicMock()
    cal.complete = True
    cal.validated = True
    cal.assistive_touch_verified = True
    cal.viewport_shift = MagicMock()
    cal.screen_dimension = {"viewport_width": 390, "viewport_height": 844}
    cal.cam_index = 1
    cal.cam_rotation = 0
    cal.pct_to_grbl = MagicMock()
    cal.pct_to_cam = MagicMock()
    cal.cam_size = (1920, 1080)
    cal.effective_rotation.return_value = 0
    return cal


def _ready_app(cal) -> MagicMock:
    app = MagicMock()
    # try_resume holds the lock via `with rig.locked()`; wire the mock so the
    # acquire→release bracket is recorded for the lock-ordering assertions.
    wire_locked(app.rig)
    app.rig.calibration = cal
    app.rig.assistive_touch = MagicMock()
    app.rig.restore_park_origin.return_value = True
    # try_resume reaches the bridge via require_bridge(); alias it to the
    # same mock the tests pin as `app.rig.bridge`.
    app.rig.require_bridge.return_value = app.rig.bridge
    # A rotated live frame whose (w, h) matches the bundle's cam_size, so
    # the resolution reconcile step sees "same size" on the clean path.
    app.rig.cam.peek.return_value = np.zeros((1080, 1920, 3), dtype=np.uint8)
    return app


def _patch_resume_env(mocker, cal, *, sanity: bool = True) -> MagicMock:
    """Load the supplied bundle and stub the non-interactive verification."""
    mocker.patch(
        "physiclaw.core.calibration.state.Calibration.load",
        return_value=cal,
    )
    mocker.patch.object(warm_start.sys.stdin, "isatty", return_value=False)
    return mocker.patch.object(warm_start, "_sanity", return_value=sanity)


def _resume(app, cam_index_override=None, calib=None, **kwargs) -> bool:
    """Call try_resume with the fake assembly's state objects."""
    return warm_start.try_resume(
        cam_index_override=cam_index_override,
        physiclaw=app,
        calib=calib if calib is not None else CalibrationState(),
        phone=MagicMock(),
        **kwargs,
    )


def test_try_resume_succeeds_on_clean_path(mocker) -> None:
    cal = _ready_bundle()
    app = _ready_app(cal)
    _patch_resume_env(mocker, cal)
    fake_calib_state = CalibrationState()

    result = _resume(app, calib=fake_calib_state)

    assert result is True
    # Bundle replaced into the app + viewport_shift mirrored to bridge state.
    assert app.rig.calibration is cal
    assert fake_calib_state.viewport_shift is cal.viewport_shift
    assert fake_calib_state.screen_dimension == cal.screen_dimension
    app.rig.assistive_touch.compute_at_screen_pos.assert_called_once_with(
        cal.viewport_shift,
    )
    app.rig.connect_arm.assert_called_once()
    app.rig.connect_camera.assert_called_once_with(1)
    # Origin re-pinned from the park spot so the bundle's affine stays valid.
    app.rig.restore_park_origin.assert_called_once()
    app.return_home_for_setup.assert_called_once_with()
    # become_ready owns the settle-then-mark order (camera settle between
    # home — dark scene showing — and the ready flip).
    app.become_ready.assert_called_once()


def test_try_resume_uses_cam_index_override(mocker) -> None:
    cal = _ready_bundle()
    app = _ready_app(cal)
    _patch_resume_env(mocker, cal)

    _resume(app, cam_index_override=3)

    app.rig.connect_camera.assert_called_once_with(3)


def test_try_resume_falls_back_to_cam_index_zero(mocker) -> None:
    cal = _ready_bundle()
    cal.cam_index = None
    app = _ready_app(cal)
    _patch_resume_env(mocker, cal)

    _resume(app)

    app.rig.connect_camera.assert_called_once_with(0)


def test_try_resume_returns_false_when_bridge_never_connects(
    mocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    cal = _ready_bundle()
    app = _ready_app(cal)
    app.rig.bridge.wait_for_connection.return_value = False
    mocker.patch(
        "physiclaw.core.calibration.state.Calibration.load",
        return_value=cal,
    )
    mocker.patch.object(warm_start.sys.stdin, "isatty", return_value=True)

    with caplog.at_level(logging.ERROR, logger="physiclaw.core.server.warm_start"):
        result = _resume(app)

    assert result is False
    assert any("/bridge page not polling" in r.getMessage() for r in caplog.records)


def test_try_resume_returns_false_when_sanity_fails(mocker) -> None:
    cal = _ready_bundle()
    app = _ready_app(cal)
    mocker.patch(
        "physiclaw.core.calibration.state.Calibration.load",
        return_value=cal,
    )
    mocker.patch.object(warm_start, "_sanity", return_value=False)
    mocker.patch.object(warm_start.sys.stdin, "isatty", return_value=False)

    result = _resume(app)

    assert result is False
    assert app.rig.calibration.validated is False
    app.become_ready.assert_not_called()


def test_try_resume_no_verify_skips_everything_that_touches_the_phone(
    mocker,
) -> None:
    # --hot-start: even on an interactive tty there is no bridge wait, no
    # target checks, and no home-screen swipe — hardware reconnects, the origin
    # is re-pinned from the park spot, and ready flips immediately.
    cal = _ready_bundle()
    app = _ready_app(cal)
    sanity = _patch_resume_env(mocker, cal)
    mocker.patch.object(warm_start.sys.stdin, "isatty", return_value=True)

    result = _resume(app, verify=False)

    assert result is True
    assert cal.validated is True
    assert cal.assistive_touch_verified is True
    sanity.assert_not_called()
    app.rig.bridge.wait_for_connection.assert_not_called()
    app.return_home_for_setup.assert_not_called()
    app.rig.restore_park_origin.assert_called_once()
    app.become_ready.assert_called_once()


def test_try_resume_no_verify_still_requires_a_complete_bundle(
    mocker, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    cal = _ready_bundle()
    cal.complete = False
    app = _ready_app(cal)
    _patch_resume_env(mocker, cal)

    with caplog.at_level(logging.ERROR, logger="physiclaw.core.server.warm_start"):
        result = _resume(app, verify=False)

    assert result is False
    app.become_ready.assert_not_called()
    assert any(
        "--hot-start: bundle on disk is incomplete" in r.getMessage()
        for r in caplog.records
    )


def _verified_calibration() -> state.Calibration:
    return state.Calibration(
        viewport_shift=ViewportShift(0, 0, 1, 100, 200),
        cam_rotation=-1,
        pct_to_grbl=np.eye(2, 3),
        pct_to_cam=np.array([[0.5, 0.02, 0.2], [-0.01, 0.6, 0.2], [-0.02, 0.03, 1]]),
        cam_size=(100, 200),
        cam_focus=100,
        screen_dimension={
            "width": 100,
            "height": 200,
            "viewport_width": 100,
            "viewport_height": 200,
        },
        validated=True,
        assistive_touch_verified=True,
    )


@pytest.mark.parametrize("verify", [True, False])
def test_resume_accepts_verified_v1_homography(tmp_path, mocker, verify):
    path = tmp_path / "bundle.json"
    mocker.patch.object(state, "BUNDLE_PATH", path)
    calibration = _verified_calibration()
    calibration.save(path)
    original = path.read_bytes()
    assert json.loads(original)["version"] == 1

    restored = warm_start._load_resume_calibration(verify)

    assert restored is not None
    np.testing.assert_array_equal(restored.pct_to_cam, calibration.pct_to_cam)
    np.testing.assert_array_equal(restored.pct_to_grbl, calibration.pct_to_grbl)
    assert path.read_bytes() == original


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize(
    "field, value",
    [
        ("version", None),
        ("version", 0),
        ("version", 99),
        ("pct_to_cam", np.eye(2, 3).tolist()),
        ("pct_to_cam", [[True, 0, 0], [0, 1, 0], [0, 0, 1]]),
        ("pct_to_grbl", [["1", 0, 0], [0, 1, 0]]),
        ("cam_focus_version", None),
        ("cam_focus_version", 0),
        ("validated", None),
        ("assistive_touch_verified", None),
    ],
)
def test_resume_requires_current_verified_bundle_on_disk(
    tmp_path, mocker, caplog, verify, field, value
):
    path = tmp_path / "bundle.json"
    mocker.patch.object(state, "BUNDLE_PATH", path)
    payload = _verified_calibration().to_dict()
    if value is None:
        del payload[field]
    else:
        payload[field] = value
    original = json.dumps(payload)
    path.write_text(original, encoding="utf-8")
    app = _ready_app(None)
    calib = CalibrationState()

    assert not _resume(app, verify=verify, calib=calib)
    assert "physiclaw setup hardware" in caplog.text
    if field in {"version", "pct_to_cam", "pct_to_grbl"}:
        assert any(
            "Run `physiclaw` without startup flags" in getattr(r, "console_message", "")
            for r in caplog.records
        )
    assert app.rig.calibration is None
    assert calib.viewport_shift is None and calib.screen_dimension is None
    app.rig.connect_arm.assert_not_called()
    app.rig.connect_camera.assert_not_called()
    app.become_ready.assert_not_called()
    assert path.read_text(encoding="utf-8") == original


def test_unvalidated_saved_geometry_is_rejected_before_hot_start(mocker) -> None:
    cal = _ready_bundle()
    cal.validated = False
    app = _ready_app(cal)
    _patch_resume_env(mocker, cal)

    assert not _resume(app, verify=False)
    app.rig.connect_arm.assert_not_called()
    app.become_ready.assert_not_called()


@pytest.mark.parametrize("verify", [True, False])
def test_saved_pending_shortcut_verification_cannot_resume(mocker, verify):
    cal = _ready_bundle()
    cal.assistive_touch_verified = False
    app = _ready_app(cal)
    _patch_resume_env(mocker, cal)
    assert not _resume(app, verify=verify)
    app.rig.connect_arm.assert_not_called()


@pytest.mark.parametrize("verify", [True, False])
def test_resume_rejects_offscreen_shortcut_before_connecting(mocker, verify):
    saved = _ready_bundle()
    saved.viewport_shift = ViewportShift(-150, 0, 3, 1170, 2532)
    app = _ready_app(saved)
    app.rig.assistive_touch = AssistiveTouch()
    _patch_resume_env(mocker, saved)

    assert not _resume(app, verify=verify)
    app.rig.connect_arm.assert_not_called()
    app.rig.restore_park_origin.assert_not_called()


@pytest.mark.parametrize("verify", [True, False], ids=["warm", "hot"])
def test_resume_stops_when_arm_origin_cannot_be_restored(mocker, verify):
    saved = _ready_bundle()
    app = _ready_app(saved)
    app.rig.restore_park_origin.return_value = False
    sanity = _patch_resume_env(mocker, saved)

    assert not _resume(app, verify=verify)

    sanity.assert_not_called()
    saved.save_validated.assert_not_called()
    assert not saved.validated
    app.return_home_for_setup.assert_not_called()
    app.become_ready.assert_not_called()
    app.rig.release.assert_called_once_with()


@pytest.fixture
def saved_bundle(tmp_path, monkeypatch):
    """Exercise the real persisted verdict in an isolated bundle."""
    path = tmp_path / "bundle.json"
    load, save = state.Calibration.load, state.Calibration.save
    monkeypatch.setattr(state, "BUNDLE_PATH", path)
    monkeypatch.setattr(
        state.Calibration, "load", classmethod(lambda cls, path=path: load(path))
    )
    monkeypatch.setattr(state.Calibration, "save", lambda self: save(self, path))
    _verified_calibration().save()
    return path


def test_bridge_timeout_and_failed_park_invalidate_saved_calibration(
    mocker, saved_bundle
):
    app = _ready_app(None)
    app.rig.cam.peek.return_value = np.zeros((200, 100, 3), dtype=np.uint8)
    mocker.patch.object(warm_start.sys.stdin, "isatty", return_value=True)
    app.rig.bridge.wait_for_connection.return_value = False
    app.rig.park.side_effect = OSError("position unknown")

    assert not _resume(app)

    assert not state.Calibration.load(saved_bundle).validated
    assert not _resume(app, verify=False)
    app.rig.connect_arm.assert_called_once_with()
    app.become_ready.assert_not_called()


def test_bridge_timeout_with_successful_park_preserves_saved_calibration(
    mocker, saved_bundle
):
    app = _ready_app(None)
    app.rig.cam.peek.return_value = np.zeros((200, 100, 3), dtype=np.uint8)
    mocker.patch.object(warm_start.sys.stdin, "isatty", return_value=True)
    app.rig.bridge.wait_for_connection.return_value = False
    original = saved_bundle.read_bytes()

    assert not _resume(app)

    app.rig.park.assert_called_once_with()
    assert saved_bundle.read_bytes() == original
    assert _resume(app, verify=False)


def test_interrupted_hot_start_park_invalidates_saved_calibration(saved_bundle):
    app = _ready_app(None)
    app.rig.cam.peek.return_value = np.zeros((200, 100, 3), dtype=np.uint8)
    app.rig.park.side_effect = KeyboardInterrupt("interrupted while parking")

    with pytest.raises(KeyboardInterrupt, match="interrupted while parking"):
        _resume(app, verify=False)

    assert not state.Calibration.load(saved_bundle).validated
    app.become_ready.assert_not_called()
    app.rig.release.assert_called_once_with()


def test_resume_park_failure_keeps_restored_calibration_unpublished(mocker):
    cal = _ready_bundle()
    app = _ready_app(cal)
    _patch_resume_env(mocker, cal)
    app.rig.park.side_effect = OSError("disconnected")
    assert not _resume(app)
    assert not cal.validated and not cal.assistive_touch_verified
    app.return_home_for_setup.assert_not_called()
    app.become_ready.assert_not_called()


def test_try_resume_reconciles_live_resolution_with_bundle(mocker) -> None:
    # The camera negotiated 4K but the bundle was calibrated at 1080p —
    # try_resume must offer the live ROTATED (w, h) to the bundle's
    # reconcile before running sanity.
    cal = _ready_bundle()
    app = _ready_app(cal)
    app.rig.cam.peek.return_value = np.zeros((2160, 3840, 3), dtype=np.uint8)
    _patch_resume_env(mocker, cal)

    result = _resume(app)

    assert result is True
    cal.reconcile_cam_size.assert_called_once_with((3840, 2160))


@pytest.mark.parametrize("verify", [True, False])
def test_resume_preserves_phone_report_and_rejects_changed_viewport(mocker, verify):
    saved = _ready_bundle()
    app = _ready_app(_ready_bundle())
    _patch_resume_env(mocker, saved)
    state = CalibrationState()
    reported = {"viewport_width": 844, "viewport_height": 390}
    state.screen_dimension = reported

    assert not _resume(app, calib=state, verify=verify)
    assert state.screen_dimension is reported and state.viewport_shift is None
    app.rig.connect_arm.assert_not_called()
    assert saved.validated and saved.assistive_touch_verified


def test_resume_keeps_extra_fields_reported_by_current_phone(mocker):
    saved = _ready_bundle()
    app = _ready_app(saved)
    _patch_resume_env(mocker, saved)
    state = CalibrationState()
    reported = {**saved.screen_dimension, "width": 390, "height": 844}
    state.screen_dimension = reported

    assert _resume(app, calib=state, verify=False)
    assert state.screen_dimension is reported


def test_resize_during_sanity_cannot_publish_readiness(mocker):
    saved = _ready_bundle()
    app = _ready_app(saved)
    state = CalibrationState()
    sanity = _patch_resume_env(mocker, saved)

    def resize_phone(*args):
        state.screen_dimension = {"viewport_width": 844, "viewport_height": 390}
        return True

    sanity.side_effect = resize_phone
    assert not _resume(app, calib=state)
    saved.save_validated.assert_not_called()
    app.become_ready.assert_not_called()


def test_try_resume_returns_false_when_aspect_changed(mocker) -> None:
    cal = _ready_bundle()
    cal.reconcile_cam_size.return_value = False
    app = _ready_app(cal)
    sanity = _patch_resume_env(mocker, cal)

    result = _resume(app)

    assert result is False
    sanity.assert_not_called()
    app.become_ready.assert_not_called()


def test_try_resume_returns_false_when_camera_has_no_frame(mocker) -> None:
    cal = _ready_bundle()
    app = _ready_app(cal)
    app.rig.cam.peek.return_value = None
    _patch_resume_env(mocker, cal)

    result = _resume(app)

    assert result is False
    app.become_ready.assert_not_called()


# ---------- try_resume: lock ordering ----------


def test_try_resume_holds_lock_from_connect_through_origin_repin(mocker) -> None:
    # hardware_ready flips inside connect_arm/connect_camera while the MCP
    # plane is already serving — the lock must be held BEFORE that flip and
    # until restore_park_origin, or a concurrent tool call could pass
    # require_hardware() and drive the arm in the mis-pinned G92 frame.
    cal = _ready_bundle()
    app = _ready_app(cal)
    _patch_resume_env(mocker, cal)

    assert _resume(app, verify=False) is True

    names = [name for name, *_ in app.rig.mock_calls]
    assert names.index("acquire") < names.index("connect_arm")
    assert names.index("restore_park_origin") < names.index("release")


def test_regression_resume_busy_leaves_live_calibration_untouched(mocker):
    old_cal = _ready_bundle()
    loaded = _ready_bundle()
    app = _ready_app(old_cal)
    app.rig.acquire.side_effect = RuntimeError("busy")
    _patch_resume_env(mocker, loaded)
    calib = MagicMock()
    old_shift = calib.viewport_shift

    with pytest.raises(RuntimeError, match="busy"):
        _resume(app, calib=calib, verify=False)

    assert app.rig.calibration is old_cal
    assert calib.viewport_shift is old_shift
    app.rig.assistive_touch.compute_at_screen_pos.assert_not_called()


@pytest.mark.parametrize("verify", [True, False])
def test_resume_reads_shortcut_verdict_after_acquiring_lock(mocker, verify):
    app = _ready_app(_ready_bundle())
    pending = _ready_bundle()
    pending.assistive_touch_verified = False
    load = mocker.patch(
        "physiclaw.core.calibration.state.Calibration.load",
        return_value=_ready_bundle(),
    )

    def finish_setup_step():
        # A shortcut recheck retired the saved proof just before lock acquisition.
        load.return_value = pending

    app.rig.acquire.side_effect = finish_setup_step
    assert not _resume(app, verify=verify)
    app.rig.connect_arm.assert_not_called()
    app.become_ready.assert_not_called()


def test_try_resume_auto_parks_before_release_even_on_early_failure(
    mocker,
) -> None:
    # Failure before the re-pin (camera gave no frame): the bracket still
    # calls park() unconditionally — park() itself refuses a frame that
    # was never re-pinned (pinned by test_rig), so on a real rig this is
    # a no-op rather than a move in the mis-pinned frame.
    cal = _ready_bundle()
    app = _ready_app(cal)
    app.rig.cam.peek.return_value = None
    _patch_resume_env(mocker, cal)

    assert _resume(app) is False

    app.rig.release.assert_called_once()
    app.rig.park.assert_called_once()


def test_try_resume_parks_before_release_once_repinned(mocker) -> None:
    # Sanity failed AFTER the re-pin — the resume still restores the
    # resting spot (engaged()-style auto-park) before releasing the lock.
    cal = _ready_bundle()
    app = _ready_app(cal)
    _patch_resume_env(mocker, cal, sanity=False)

    assert _resume(app) is False

    names = [name for name, *_ in app.rig.mock_calls]
    assert (
        names.index("restore_park_origin")
        < names.index("park")
        < names.index("release")
    )


def test_sanity_passes_when_all_taps_within_tolerance(mocker) -> None:
    fake_validate = mocker.patch(
        "physiclaw.core.calibration.calibrate.validate_calibration",
        return_value=[
            {"passed": True, "error": 0.005},
            {"passed": True, "error": 0.006},
        ],
    )
    pl = MagicMock()
    pl.rig.calibration = _ready_bundle()
    phone = MagicMock()

    out = warm_start._sanity(pl, MagicMock(), phone)

    assert out is True
    fake_validate.assert_called_once()
    assert fake_validate.call_args.kwargs["num_tests"] == 2
    # Bridge mode restored on success.
    assert phone.set_mode.call_args_list[-1].args == ("bridge",)


def test_regression_resume_does_not_report_success_when_readiness_skips(mocker, caplog):
    cal = _ready_bundle()
    app = _ready_app(cal)
    app.become_ready.return_value = False
    _patch_resume_env(mocker, cal)

    result = _resume(app, verify=False)

    assert result is False
    assert "MCP tools ready" not in caplog.text


def test_sanity_rejects_incomplete_results(mocker):
    mocker.patch(
        "physiclaw.core.calibration.calibrate.validate_calibration",
        return_value=[{"passed": True, "error": 0.003}],
    )
    pl = MagicMock()
    pl.rig.calibration = _ready_bundle()
    assert not warm_start._sanity(pl, MagicMock(), MagicMock())


def test_sanity_fails_when_no_taps_received(
    mocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    mocker.patch(
        "physiclaw.core.calibration.calibrate.validate_calibration",
        return_value=[
            {"passed": False, "error": 999},
            {"passed": False, "error": 999},
        ],
    )
    pl = MagicMock()
    pl.rig.calibration = _ready_bundle()

    with caplog.at_level(logging.ERROR, logger="physiclaw.core.server.warm_start"):
        out = warm_start._sanity(pl, MagicMock(), MagicMock())

    assert out is False
    assert any("no taps registered" in r.getMessage() for r in caplog.records)


def test_sanity_fails_when_taps_received_but_off(
    mocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    mocker.patch(
        "physiclaw.core.calibration.calibrate.validate_calibration",
        return_value=[
            {"passed": False, "error": 0.025},
            {"passed": True, "error": 0.010},
        ],
    )
    pl = MagicMock()
    pl.rig.calibration = _ready_bundle()

    with caplog.at_level(logging.ERROR, logger="physiclaw.core.server.warm_start"):
        out = warm_start._sanity(pl, MagicMock(), MagicMock())

    assert out is False
    record = next(r for r in caplog.records if "looks stale" in r.getMessage())
    assert record.console_message == (
        "Calibration check failed. Run `physiclaw setup hardware`."
    )


def test_sanity_reports_a_camera_miss_when_the_touch_landed(mocker, caplog):
    mocker.patch(
        "physiclaw.core.calibration.calibrate.validate_calibration",
        return_value=[
            {"passed": False, "error": 0.003, "camera_observed": False},
            {"passed": True, "error": 0.003, "camera_observed": True},
        ],
    )
    pl = MagicMock()
    pl.rig.calibration = _ready_bundle()
    assert not warm_start._sanity(pl, MagicMock(), MagicMock())
    record = next(
        r for r in caplog.records if "camera could not locate" in r.getMessage()
    )
    assert "Check the bridge page" in record.console_message
    assert "1/2" not in record.console_message
    assert "looks stale" not in caplog.text


def test_sanity_restores_bridge_mode_on_validate_exception(mocker) -> None:
    mocker.patch(
        "physiclaw.core.calibration.calibrate.validate_calibration",
        side_effect=RuntimeError("hardware down"),
    )
    pl = MagicMock()
    pl.rig.calibration = _ready_bundle()
    phone = MagicMock()

    with pytest.raises(RuntimeError):
        warm_start._sanity(pl, MagicMock(), phone)

    # Phone goes calibrate → bridge even on exception.
    assert phone.set_mode.call_args_list[-1].args == ("bridge",)
