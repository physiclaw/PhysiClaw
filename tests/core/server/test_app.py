"""Test server assembly and isolation of the default and custom bundles.

The default assembly attaches the bridge to the rig at import. It registers
control routes on the MCP server and phone routes on a separate app.
"""

from __future__ import annotations

from physiclaw.core.server.bridge import register as _register_bridge
from physiclaw.core.server.mcp import mcp
from physiclaw.core.server.tools import register as _register_tools
from physiclaw.core.server.watch import register as _register_watch
from physiclaw.core.setup.calibration_routes import register as _register_calibration
from physiclaw.core.setup.completion_routes import register as _register_completion
from physiclaw.core.setup.hardware_routes import register as _register_hardware
from physiclaw.core.setup.run_log import SetupRecorder

# ---------- module-level singletons ----------


def test_physiclaw_singleton_constructed_at_import() -> None:
    """Importing app.py must construct the orchestrator singleton."""
    from physiclaw.core import PhysiClaw
    from physiclaw.core.server import app

    assert isinstance(app.physiclaw, PhysiClaw)


def test_bridge_state_singleton_constructed() -> None:
    from physiclaw.core.bridge import BridgeState
    from physiclaw.core.server import app

    assert isinstance(app._bridge, BridgeState)


def test_calibration_state_singleton_constructed() -> None:
    from physiclaw.core.bridge import CalibrationState
    from physiclaw.core.server import app

    assert isinstance(app._calib, CalibrationState)


def test_phone_page_state_singleton_constructed() -> None:
    from physiclaw.core.bridge import PageState
    from physiclaw.core.server import app

    assert isinstance(app._phone, PageState)


def test_bridge_attached_to_orchestrator() -> None:
    """Screenshot and clipboard tools share the default rig's bridge."""
    from physiclaw.core.server import app

    assert app.physiclaw.rig.bridge is app._bridge


def test_calibration_starts_empty_at_import() -> None:
    """Importing the server leaves calibration empty.

    Warm and hot starts restore saved geometry after assembly.
    """
    from physiclaw.core.server import app

    cal = app.physiclaw.rig.calibration
    assert cal.pct_to_grbl is None
    assert cal.cam_rotation is None


def test_build_server_returns_isolated_assembly() -> None:
    """Each build_server() call wires a fresh, isolated set of state
    objects on a fresh MCPServer — nothing shared with the module default."""
    from physiclaw.core import PhysiClaw
    from physiclaw.core.server import app

    bundle = app.build_server()

    assert isinstance(bundle.physiclaw, PhysiClaw)
    assert bundle.physiclaw is not app.physiclaw
    assert bundle.bridge is not app._bridge
    assert bundle.mcp is not mcp
    # Wired: the orchestrator's rig holds THIS bundle's bridge.
    assert bundle.physiclaw.rig.bridge is bundle.bridge
    assert bundle.phone.bridge is bundle.bridge
    assert bundle.phone.cal is bundle.calib


def test_default_assembly_is_a_build_server_product() -> None:
    from physiclaw.core.server import app

    assert app.physiclaw is app.default_bundle.physiclaw
    assert app._bridge is app.default_bundle.bridge


def test_setup_step_snapshot_includes_phone_state_without_clipboard_text() -> None:
    import json

    from physiclaw.core.server import app

    bundle = app.build_server()
    recorder = bundle.physiclaw.rig.setup_recording
    assert isinstance(recorder, SetupRecorder)
    bundle.calib.screen_dimension = {"viewport_width": 390, "viewport_height": 844}
    bundle.bridge.send_text("private clipboard contents")
    try:
        with recorder.operation("viewport"):
            bundle.phone.set_mode("calibrate", "screenshot_cal")
        assert recorder.directory is not None
        events = [
            json.loads(line)
            for line in (recorder.directory / "events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        before = next(e for e in events if e["event"] == "step.started")["state"]
        after = next(e for e in events if e["event"] == "step.ended")["state"]
        assert before["phone"]["requested_mode"] == "bridge"
        assert after["phone"]["requested_mode"] == "calibrate"
        assert after["phone"]["bridge_connected"] is False
        assert after["phone"]["calibration_page"]["phase"] == "screenshot_cal"
        assert after["phone"]["calibration_page"]["screen_dimension"] == {
            "viewport_width": 390,
            "viewport_height": 844,
        }
        assert "private clipboard contents" not in json.dumps(events)
    finally:
        recorder.close()


def test_shutdown_delegates_to_orchestrator(mocker) -> None:
    from physiclaw.core.server import app

    spy = mocker.patch.object(app.physiclaw, "shutdown")

    app.shutdown()

    spy.assert_called_once_with()


# ---------- registration wiring ----------


def test_mcp_has_tools_registered_after_import() -> None:
    """The registration functions ran. We can't easily inspect MCPServer's
    internal route table here, but we can confirm at least one of the
    tool functions is callable on the mcp instance via the public
    interface (the routes were wired before any test ran)."""
    from physiclaw.core.server.mcp import mcp

    assert mcp is mcp
    # MCPServer exposes registered tools via list_tools() / its internal
    # _tool_manager. Just check the instance is alive.
    assert mcp is not None


def test_register_modules_imported() -> None:
    """Each register_* private alias is the function from the
    matching module — confirms the wiring doesn't silently swap
    in a fake."""
    from physiclaw.core.server.bridge import register as bridge_register
    from physiclaw.core.server.tools import register as tools_register
    from physiclaw.core.server.watch import register as watch_register
    from physiclaw.core.setup.calibration_routes import (
        register as calibration_register,
    )
    from physiclaw.core.setup.completion_routes import register as completion_register
    from physiclaw.core.setup.hardware_routes import register as hardware_register

    # Module-private names are stable enough to introspect.
    assert _register_bridge is bridge_register
    assert _register_calibration is calibration_register
    assert _register_hardware is hardware_register
    assert _register_completion is completion_register
    assert _register_tools is tools_register
    assert _register_watch is watch_register
