"""``physiclaw setup hardware`` — interactive arm + camera calibration.

Talks to a running ``physiclaw server`` over HTTP.
"""

import base64
import contextlib
import logging
import sys
import tempfile
import time
import webbrowser
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypeGuard, overload
from urllib.parse import urlsplit

import typer

from physiclaw import port as platform
from physiclaw.cli import _http
from physiclaw.cli._format import step_fail, step_ok, step_warn
from physiclaw.common import config, paths
from physiclaw.common.ready import STATUS_PATH, ready_from_status

BASE = config.server_url().rstrip("/")


# Discovery, calibration, and error responses have different fields.
type _Response = dict[str, Any]
type _FailureMessage = str | Callable[[_Response | None], str]


def api(
    method: str, path: str, body: object = None, timeout: float = 60
) -> _Response | None:
    """Call this wizard's server; return a JSON object or None on failure."""
    response = _http.api(BASE, method, path, body=body, timeout=timeout)
    return response if isinstance(response, dict) else None


def _base_port() -> int:
    """Control port from BASE. urlsplit, not rsplit(":") — BASE may omit
    the port entirely (e.g. PHYSICLAW_SERVER=http://myhost)."""
    return urlsplit(BASE).port or 8048


def ok(r: object) -> TypeGuard[_Response]:
    return isinstance(r, dict) and r.get("status") == "ok"


def _msg(r: _Response | None, fallback: str = "no response") -> str:
    """Server error string from a response, with a fallback when absent."""
    return str((r or {}).get("message") or (r or {}).get("error") or fallback)


def lan_ip() -> str:
    from physiclaw.core.bridge.lan import get_lan_ip

    return get_lan_ip()


def wait(msg: str) -> None:
    input(f"  {msg} [Enter] ")


def _camera_aim_adjust(prompt: str) -> None:
    """Release the server's camera, open the OS camera-preview app for
    aim, wait for the user, then quit the aim app so the next
    ``/api/connect-camera`` can reacquire. Platform-specific app
    choices live in ``physiclaw.port``.

    Used by the camera-calibration step to re-aim before reading the
    frame. The leading disconnect releases the camera the server has
    held since the connect-camera step — Windows Media Foundation
    enforces exclusive access, so without it the OS Camera app shows
    "another app is using the camera". It's idempotent if no camera is
    connected (the server returns ``released=False``)."""
    response = api("POST", "/api/disconnect-camera")
    if not ok(response):
        sys.exit(f"Couldn't release the camera: {_msg(response)}")
    try:
        platform.open_camera_aim_app()
        # Some backends offer manual instructions when no preview app exists.
        aim_hint = platform.camera_aim_hint()
        if aim_hint:
            print(f"  {aim_hint}")
        wait(prompt)
    finally:
        platform.quit_camera_aim_app()


def ask(msg: str, auto: bool) -> bool:
    # Prompt label matches `wait()`'s `[Enter]` for visual consistency.
    # `q` quits the whole wizard — every ask() gates a mandatory step, so
    # declining one and continuing would only print a false "OK".
    if auto:
        return True
    if input(f"  {msg} [Enter] ").strip().lower() == "q":
        print("Setup aborted.")
        sys.exit(1)
    return True


def calibrate(step: str, timeout: float = 60, body: object = None) -> _Response | None:
    return api("POST", f"/api/calibrate/{step}", body=body, timeout=timeout)


@overload
def calibrate_retry(
    step: str,
    fail_msg: _FailureMessage,
    retry_prompt: str,
    auto: bool,
    predicate: Callable[[_Response | None], TypeGuard[_Response]] | None = None,
    timeout: float = 30,
    body: object = None,
) -> _Response: ...


@overload
def calibrate_retry(
    step: str,
    fail_msg: _FailureMessage,
    retry_prompt: str,
    auto: bool,
    predicate: Callable[[_Response | None], object],
    timeout: float = 30,
    body: object = None,
) -> _Response | None: ...


def calibrate_retry(
    step: str,
    fail_msg: _FailureMessage,
    retry_prompt: str,
    auto: bool,
    predicate: Callable[[_Response | None], object] | None = None,
    timeout: float = 30,
    body: object = None,
) -> _Response | None:
    """Prompt to retry failed calibration, or exit in automatic mode."""
    if predicate is None:
        predicate = ok
    while True:
        r = calibrate(step, timeout, body=body)
        if predicate(r):
            return r
        msg = fail_msg(r) if callable(fail_msg) else fail_msg
        _fail(msg)
        if auto:
            sys.exit(1)
        ask(retry_prompt, auto=False)


def _done(msg: str = "OK") -> None:
    print(step_ok(msg))


def _fail(msg: str) -> None:
    print(step_fail(msg))


def _warn(msg: str) -> None:
    print(step_warn(msg))


def _poll_bridge(seconds: float = 15.0) -> bool:
    """Re-poll /api/status until the phone bridge reports connected, up
    to `seconds`. The wizard must verify, not assume — a checkmark on a
    stale status surfaces as a confusing failure steps later."""
    deadline = time.monotonic() + seconds
    while (remaining := deadline - time.monotonic()) > 0:
        status = api("GET", STATUS_PATH, timeout=min(5, remaining)) or {}
        if status.get("bridge") is True:
            return True
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    return False


def _step_connect_phone(status: _Response, auto: bool) -> None:
    print("\n── 1. Connect phone ──")
    if status.get("bridge") is True:
        _done("Phone connected")
        return
    from physiclaw.core.bridge.lan import bridge_port

    lan_port = bridge_port(_base_port())
    phone_url = f"http://{lan_ip()}:{lan_port}/bridge"
    print(f"  Phone URL: {phone_url}")
    while True:
        if not auto:
            webbrowser.open(f"{BASE}/api/bridge/qr")
            wait("Scan the QR on your phone — the page should say 'PhysiClaw'")
        if _poll_bridge():
            _done("Phone connected")
            return
        if auto:
            sys.exit(f"Phone not connected — keep {phone_url} open and foregrounded")
        ask("Phone not seen yet — retry after opening the page?", auto=False)


def _step_position_rig(auto: bool) -> None:
    print("\n── 2. Position the rig ──")
    print("  1. Connect the control board — USB to the computer, plus 12 V power.")
    print("  2. Connect the camera to the computer over USB.")
    print(
        "  3. Seat the phone in the holder, top-left corner against the holder's corner;"
    )
    print("     keep the screen level and facing straight up.")
    print("  4. Keep the phone unlocked, with the bridge page in the foreground.")
    if not auto:
        wait("Everything in place?")
    _done("Rig in place")


def _step_connect_arm(auto: bool) -> None:
    print("\n── 3. Connect the arm ──")
    print("  Connect the control board over USB and turn on its 12 V power.")
    print("  PhysiClaw scans the serial ports for a board running Paw.")
    ask("Ready?", auto)
    response = api("POST", "/api/connect-arm")
    if not ok(response):
        if (response or {}).get("code") in ("firmware_mismatch", "profile_mismatch"):
            _fail("Run physiclaw flash again.")
        else:
            _fail(f"Couldn't connect the arm — {_msg(response)}")
        sys.exit(1)
    _done("Arm connected")


def _step_connect_camera(auto: bool) -> int:
    """Connect a camera and return its index for calibration. Exit if neither
    automatic selection nor the fallback connection succeeds.
    """
    print("\n── 4. Connect the camera ──")
    print("  Camera directly above the phone. PhysiClaw draws colored corner markers")
    print("  on the bridge page, then scans the cameras and picks the one that sees")
    print("  them (keep /bridge open + awake).")
    r = api("POST", "/api/connect-camera", {"index": "auto"}, timeout=60)
    if ok(r):
        cam: int = r.get("index", 0)
        _done(f"Camera {cam} connected")
    else:
        cam = 0 if auto else _choose_camera()
        if not ok(api("POST", "/api/connect-camera", {"index": cam})):
            _fail("Couldn't find the camera — make sure /bridge is open and awake")
            sys.exit(1)
        _done(f"Camera {cam} connected")
    return cam


def _choose_camera() -> int:
    """Keep manual previews private to this setup attempt, until selection ends."""
    with tempfile.TemporaryDirectory(prefix="physiclaw-cameras-") as directory:
        previews: list[str] = []
        for index in range(4):
            response = api(
                "GET", f"/api/camera-preview/{index}?watermark=1", timeout=10
            )
            if not response or not response.get("image"):
                continue
            path = Path(directory) / f"camera{index}.jpg"
            try:
                path.write_bytes(base64.b64decode(response["image"], validate=True))
            except (OSError, ValueError, TypeError) as e:
                _warn(f"Camera {index} preview unavailable: {e}")
                continue
            previews.append(str(path))
        platform.open_image_files(previews)
        try:
            return int(
                input(
                    "  Couldn't auto-detect. Which camera? [0-3, default=0]: "
                ).strip()
            )
        except ValueError:
            return 0


def _step_locate_screen(auto: bool) -> None:
    print("\n── 5. Locate the screen ──")
    print("  Lines up where PhysiClaw draws with the real screen, so taps land right.")
    vp_cache = paths.viewport_cache()
    cached = vp_cache.is_file()
    if auto and cached:
        print(
            f"  Using cached screenshot: {vp_cache} "
            "(run interactive setup to re-measure)"
        )
    else:
        if cached:
            print(
                f"  Cached screenshot at {vp_cache} ignored (interactive: fresh measurement)."
            )
        print("  The phone shows an orange square.")
        print("  Tap AssistiveTouch once to capture and upload a screenshot.")
    calibrate_retry(
        "viewport-shift",
        "Couldn't read the screenshot",
        "Tap AssistiveTouch once to capture and upload. Retry?",
        auto,
        timeout=35,
        body={"fresh": not auto},
    )
    _done("Screen located")


def _step_calibrate_arm(auto: bool) -> None:
    # Position stylus, then tap 18 points.
    print("\n── 6. Calibrate the arm ──")
    r = api("POST", "/api/bridge/switch", {"mode": "calibrate", "phase": "center"})
    if not r or r.get("ok") is not True:
        _fail("Couldn't show the center circle — is the bridge page open and awake?")
        sys.exit(1)
    time.sleep(0.5)
    print("  The phone shows an orange circle at screen center.")
    if not auto:
        wait("Move the stylus tip over the orange circle, then continue")
    print("  The arm taps 18 points to learn how its motion lines up with the screen.")
    ask("Don't touch the rig. Ready?", auto)

    def _arm_fail(resp: _Response | None) -> str:
        return (
            "Couldn't calibrate: "
            f"{_msg(resp)} — "
            "make sure the stylus tip is over the center circle"
        )

    # Unattended setup assumes the stylus starts at park. Manual setup has
    # already asked the operator to place the tip over the center marker.
    r = calibrate_retry(
        "arm",
        _arm_fail,
        "Retry?",
        auto,
        timeout=120,
        body={"from_park": True} if auto else None,
    )
    tilt = r.get("tilt_ratio", 0)
    if not r.get("aligned"):
        _warn(
            f"Phone looks slightly rotated relative to the arm ({tilt * 100:.1f}%) — "
            "straighten it and rerun if validation fails later"
        )
    _done(f"Arm calibrated — mapped {r.get('pairs')} points")


def _step_calibrate_camera(auto: bool, cam: int) -> None:
    # Rotation/coverage check, then focus pin (checkerboard) + 15-dot mapping.
    print("\n── 7. Calibrate the camera ──")
    print("  Keep the whole screen in view, evenly lit and free of glare.")
    print("  The phone shows blue and red markers, then a checkerboard and 15 dots.")
    # Interactive only: aiming with the OS camera app releases the device, so
    # reopen it afterwards. In auto mode the camera stays connected from step 4
    # — mirror the browser wizard, which calibrates the still-connected camera
    # with no reopen (calibrateCamera in static/setup/setup-hardware.html).
    if not auto:
        _camera_aim_adjust("Adjust the camera angle/distance if needed")
        r_conn = api("POST", "/api/connect-camera", {"index": cam})
        if not ok(r_conn):
            _fail(
                f"Couldn't reopen the camera: {_msg(r_conn)}. "
                "Another app (Photo Booth / Camera / Zoom / FaceTime) may still be holding it."
            )
            sys.exit(1)
    r = calibrate("camera", 20)
    if not ok(r):
        _fail(f"Camera alignment check failed — {_msg(r)}")
        sys.exit(1)
    for issue in r.get("issues") or []:
        _warn(issue)
    print(f"  rotation {r.get('rotation_name')}, coverage {r.get('coverage'):.0%}")
    m = calibrate_retry(
        "camera-mapping",
        lambda r: f"Couldn't map the dots: {_msg(r)}",
        "Reduce glare / fix lighting. Retry?",
        auto,
        timeout=150,  # Focus verification can be followed by grid exposure recovery.
    )
    _done(f"Camera calibrated — found all {m.get('dots', 15)} dots")


def _step_validate(auto: bool) -> None:
    print("\n── 8. Check calibration ──")
    print("  The camera locates each target and the arm taps it.")
    print(
        "  PhysiClaw saves the calibration automatically once the camera and tap "
        "checks pass."
    )
    ask("Ready?", auto)
    r = calibrate("validate", 60)
    if not (ok(r) and r.get("calibrated") is True):
        _fail(
            "Calibration check failed. Check for glare and uneven lighting, "
            "then try again. If it still fails, recalibrate the arm or camera."
        )
        sys.exit(1)
    _done("Calibration check passed. Calibration saved.")


def _step_verify_assistive_touch(auto: bool) -> None:
    print("\n── 9. Verify AssistiveTouch ──")
    print("  Confirms the screenshot + clipboard pipeline works.")
    response = calibrate("assistive-touch/show")
    if not ok(response):
        sys.exit(f"Couldn't show the AssistiveTouch target: {_msg(response)}")
    if not auto:
        wait("Drag the AssistiveTouch button over the orange circle")

    def _at_fail(resp: _Response | None) -> str:
        msg = (
            "Couldn't verify — re-position the AssistiveTouch button over the circle "
            "and check the iOS Shortcuts"
        )
        clip = (resp or {}).get("clipboard") or {}
        if clip.get("fetched"):
            msg += f" (clipboard fetched: {clip.get('text')!r})"
        return msg

    def _passed(resp: _Response | None) -> TypeGuard[_Response]:
        return resp is not None and resp.get("passed") is True

    r = calibrate_retry(
        "assistive-touch/verify",
        _at_fail,
        "Adjust AT position. Retry?",
        auto,
        predicate=_passed,
        timeout=60,
    )
    if r.get("clipboard", {}).get("fetched"):
        print(f"  Clipboard text: {r['clipboard'].get('text')}")
        if not auto:
            wait("Paste in Notes to verify it matches")
    _done("Screenshot + clipboard verified")


def _step_edge_trace(auto: bool) -> None:
    # Optional (--trace); unnumbered in both surfaces.
    print("\n── Edge trace ──")
    print("  Arm traces phone screen border clockwise, pausing at 8 points.")
    ask("Watch for accuracy. Ready?", auto)
    response = calibrate("trace-edge", 60)
    if not ok(response):
        sys.exit(f"Edge trace failed: {_msg(response)}")
    _done("Edge trace complete")


def _mark_ready_and_wait(timeout: float = 45.0) -> None:
    """POST /api/ready, then poll status until the flag flips.

    The ready flip is deliberately asynchronous server-side: become_ready
    settles the camera (exposure tune, a few seconds) BEFORE
    marking ready, so a script that chains `setup hardware` into an agent
    command would otherwise race the settle window. Stop setup on failure
    or timeout so callers only report success after readiness is confirmed.
    """
    deadline = time.monotonic() + timeout
    response = api("POST", "/api/ready", timeout=min(5, timeout))
    if response and response.get("ok") is True:
        while (remaining := deadline - time.monotonic()) > 0:
            status = api("GET", STATUS_PATH, timeout=min(5, remaining))
            if status is None:
                break
            if ready_from_status(status):
                return
            time.sleep(min(1, max(0, deadline - time.monotonic())))
    sys.exit(
        "Readiness was not confirmed. Check the server and retry setup "
        "once hardware is idle."
    )


def _return_home_and_ready() -> None:
    """Reach the home-screen scene before exposure settling and readiness."""
    response = api("POST", "/api/phone/home")
    if not response or response.get("ok") is not True:
        sys.exit(f"Couldn't return the phone home: {_msg(response)}")
    time.sleep(3)
    _mark_ready_and_wait()


def _step_finish(t0: float) -> None:
    print("\n── 10. Finish ──")
    _return_home_and_ready()

    elapsed = time.time() - t0
    mins, secs = int(elapsed // 60), int(elapsed % 60)
    print(f"\n{'=' * 40}")
    _done(f"PhysiClaw is ready — set up in {mins}m {secs}s.")
    print("  The arm, camera, and screen are calibrated and working together.")
    print("  All MCP tools are now available.")
    print(f"{'=' * 40}")


def run(auto: bool = False, trace: bool = False) -> None:
    # Step names + wording mirror the browser wizard
    # (static/setup/setup-hardware.html) so the two surfaces stay consistent.
    t0 = time.time()

    status = api("GET", STATUS_PATH)
    if not status:
        sys.exit("Server not running. Start: physiclaw server")
    if ready_from_status(status):
        print("PhysiClaw is already ready.")
        if trace:
            _step_edge_trace(auto)
        return
    response = api("POST", "/api/setup/begin")
    if not ok(response):
        sys.exit(f"Couldn't begin setup: {_msg(response)}")
    if status.get("calibrated") is True:
        print("Already calibrated.")
        if "assistive_touch" not in (status.get("steps") or {}):
            _step_connect_phone(status, auto)
            _step_verify_assistive_touch(auto)
        if trace:
            _step_edge_trace(auto)
        _return_home_and_ready()
        _done("PhysiClaw is ready")
        return

    _step_connect_phone(status, auto)
    _step_position_rig(auto)
    _step_connect_arm(auto)
    cam = _step_connect_camera(auto)
    _step_locate_screen(auto)
    _step_calibrate_arm(auto)
    _step_calibrate_camera(auto, cam)
    _step_validate(auto)
    _step_verify_assistive_touch(auto)
    if trace:
        _step_edge_trace(auto)
    _step_finish(t0)


def await_bridge_and_calibrate(host: str, port: int) -> None:
    """Wait for the server, then for the phone bridge to open, then run the
    calibration wizard unattended — the engine behind ``physiclaw auto``.

    Runs in a daemon thread off the MCP event loop and drives ``run(auto=True)``
    over HTTP against this server, with the wizard's ``print()`` output
    re-tagged as ``[setup wizard]`` (via :class:`LineLogStream`) so it joins
    the tagged log stream instead of clashing with it. No desktop wizard is
    opened; the operator just opens ``/bridge`` on the phone.
    """
    global BASE
    log = logging.getLogger(__name__)
    # Lazy: importing anything under core.server builds the app singletons,
    # which the plain `physiclaw setup hardware` process must not trigger —
    # this worker only ever runs inside the server process.
    from physiclaw.core.server.net import wait_for_port

    if not wait_for_port(host, port):
        log.error(
            "auto: server never started accepting connections; "
            "skipping auto-calibration."
        )
        return

    BASE = f"http://{config.url_host(host)}:{port}"
    response = api("POST", "/api/setup/begin")
    if not ok(response):
        log.error("auto: couldn't begin setup: %s", _msg(response))
        return
    log.info(
        "auto: waiting for the phone bridge to connect…",
        extra={
            "console": True,
            "console_message": "Connect your phone to begin calibration",
        },
    )
    while True:
        status = api("GET", STATUS_PATH)
        if status and (
            status.get("bridge") is True
            or (
                status.get("calibrated") is True
                and "assistive_touch" in (status.get("steps") or {})
            )
            or ready_from_status(status)
        ):
            break
        time.sleep(1.0)

    log.info(
        "auto: starting hardware setup.",
        extra={
            "console": True,
            "console_message": "Starting hardware setup",
        },
    )
    from physiclaw.common.logger import LineLogStream, make_tagged_logger

    wizard_log = make_tagged_logger("physiclaw.setup_wizard", "setup wizard")
    try:
        with contextlib.redirect_stdout(LineLogStream(wizard_log)):
            run(auto=True)
    except SystemExit as e:
        log.error("auto-calibration stopped: %s", e)
    except Exception:
        # A failed setup should be diagnosed without stopping the server.
        log.exception("auto-calibration failed")


def hardware(
    auto: Annotated[
        bool,
        typer.Option("-a", "--auto", help="Auto mode: skip prompts."),
    ] = False,
    trace: Annotated[
        bool,
        typer.Option("--trace", help="Run the optional edge-trace step."),
    ] = False,
    server_url: Annotated[
        str,
        typer.Option(
            "--server-url",
            help="Running MCP server URL. Defaults to $PHYSICLAW_SERVER, "
            "else [server] host/port from config.toml.",
        ),
    ] = BASE,
) -> None:
    """Calibrate the robotic arm + camera (server must be running)."""
    global BASE
    BASE = server_url.rstrip("/")
    run(auto=auto, trace=trace)
