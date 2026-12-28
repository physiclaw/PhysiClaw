"""Exercise Phone Control through the registered MCP tools on a simulated rig."""

import asyncio
import base64
import threading
import time
from collections.abc import AsyncIterator
from itertools import count
from types import SimpleNamespace
from unittest.mock import PropertyMock

import httpx
import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult
from sse_starlette.sse import AppStatus

from physiclaw.common import verdict
from physiclaw.common.assets import STATIC_DIR
from physiclaw.common.gesture_vocab import SWIPE_DISTANCES
from physiclaw.common.listing import KINDS, LISTING_HEADER
from physiclaw.core.hardware import frame_reader
from physiclaw.core.hardware.frame_reader import PublishedFrame
from physiclaw.core.orchestration import gestures, perception
from physiclaw.core.orchestration import rig as rig_mod
from physiclaw.core.server import app, control, video
from physiclaw.core.vision.util import decode_image
from tests.timing_helpers import WAIT_TIMEOUT, ObservedLock, wait_for

STATUS = "/api/control/status"
FRAME = "/api/control/frame"
STREAM = "/api/control/stream"
ACTION = "/api/control/action"
BOX = [0.1, 0.2, 0.3, 0.4]
PIXELS = np.zeros((80, 40, 3), np.uint8)


def _capture(**kwargs) -> PublishedFrame:
    return PublishedFrame(PIXELS, time.time())


@pytest.fixture
def bundle(request, mocker, wired_mcp_server):
    # Advance 1 ms per read so the camera fakes in this module and the rig
    # get distinct timestamps even on coarse Windows clocks.
    milliseconds = count(100_000)
    clock = SimpleNamespace(
        time=lambda: next(milliseconds) / 1000, monotonic=time.monotonic
    )
    for module in (request.module, rig_mod, frame_reader, control):
        mocker.patch.object(module, "time", clock)

    pl = wired_mcp_server.physiclaw
    pl._observer.GRAB_BLUR_THRESHOLD = pl._observer.PEEK_BLUR_THRESHOLD = 0
    mocker.patch.object(pl.perception, "cropped_snapshot", side_effect=_capture)
    mocker.patch.object(pl.perception, "detect", return_value=(LISTING_HEADER, PIXELS))
    mocker.patch.object(
        perception, "rectify_phone_screen", side_effect=lambda frame, *_: frame
    )
    pl.rig.cam.preview_with_time.side_effect = _capture
    return wired_mcp_server


@pytest.fixture
async def http(bundle):
    desktop, _ = app.build_apps(bundle=bundle)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=desktop), base_url="http://127.0.0.1:8048"
    ) as client:
        yield client


async def _frame(http):
    return (await http.get(FRAME)).headers["X-Frame-Id"]


async def _payload(http, action, **args):
    return {"frame": await _frame(http), "action": action, **args}


def _assert_display_only(response):
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["X-Frame-Busy"] == "1"
    assert int(response.headers["X-Frame-Age-Ms"]) >= 0
    assert "X-Frame-Id" not in response.headers
    assert "X-Frame-Generation" not in response.headers
    assert np.array_equal(decode_image(response.content), PIXELS)


def _jpeg_part(part: bytes) -> tuple[httpx.Headers, bytes]:
    header, payload = part.removeprefix(b"--physiclaw").split(b"\r\n\r\n", 1)
    assert payload.endswith(b"\r\n")
    jpeg = payload[:-2]
    lines = header.splitlines()
    assert lines[:3] == [
        b"",
        b"Content-Type: image/jpeg",
        f"Content-Length: {len(jpeg)}".encode(),
    ]
    headers = httpx.Headers()
    for line in lines[1:]:
        name, value = line.decode("ascii").split(": ", 1)
        headers[name] = value
    return headers, jpeg


async def test_page_and_api_use_the_existing_control_gate(http, bundle):
    page = await http.get("/control")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert page.headers["cache-control"] == "no-store"
    assert page.content == (STATIC_DIR / "control" / "control.html").read_bytes()
    for path in (FRAME, STREAM):
        assert (
            await http.get(path, headers={"Sec-Fetch-Site": "cross-site"})
        ).status_code == 403
    assert (
        await http.post(ACTION, headers={"Origin": "http://localhost:7000"})
    ).status_code == 403
    assert (await http.get(STATUS)).json() == {
        "stream": (await bundle.mcp.call_tool("stream", {})).structured_content,
        "ready": True,
        "busy": False,
        "frame_max_age_ms": 2000,
        "clipboard_max_chars": 10_000,
        "swipe_sizes": SWIPE_DISTANCES,
        "navigation_swipes": {
            "home_screen": {
                "bbox": gestures.BOTTOM_EDGE,
                "direction": "up",
                "size": "xl",
            },
            "go_back": {
                "bbox": gestures.LEFT_EDGE,
                "direction": "right",
                "size": "xxl",
            },
        },
    }
    _, phone = app.build_apps(bundle=bundle)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=phone), base_url="http://phone"
    ) as client:
        for path in ("/control", FRAME, STREAM, ACTION, STATUS):
            assert (await client.get(path)).status_code == 404


async def test_preview_is_clean_and_does_not_move_the_arm(http, bundle, mocker):
    pl = bundle.physiclaw
    park = mocker.patch.object(pl.rig, "park")
    response = await http.get(FRAME)
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["cache-control"] == "no-store"
    assert int(response.headers["X-Frame-Age-Ms"]) >= 0
    assert response.headers["X-Frame-Id"]
    assert "X-Frame-Busy" not in response.headers
    assert np.array_equal(decode_image(response.content), PIXELS)
    park.assert_not_called()
    pl.perception.detect.assert_not_called()
    pl.rig.cam.preview_with_time.side_effect = RuntimeError("no camera")
    assert (await http.get(FRAME)).json()["code"] == "failed"


@pytest.mark.parametrize("path", [FRAME, STREAM])
async def test_failed_jpeg_encoding_does_not_publish_a_frame(http, mocker, path):
    mocker.patch(
        "physiclaw.core.vision.util.cv2.imencode",
        return_value=(False, np.empty(0, np.uint8)),
    )

    response = await http.head(path)

    assert response.status_code == 503
    assert "X-Frame-Id" not in response.headers


async def test_background_rig_work_keeps_the_view_live_but_retires_input(http, bundle):
    payload = await _payload(http, "home_screen")
    with bundle.physiclaw.rig.locked():
        assert (await http.get(STATUS)).json()["busy"]
        _assert_display_only(await http.get(FRAME))
        assert (await http.post(ACTION, json=payload)).json()["code"] == "busy"
    assert not (await http.get(STATUS)).json()["busy"]
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    assert await _frame(http) != payload["frame"]


@pytest.mark.parametrize(
    "action,args", [("tap", {"bbox": BOX}), ("send_to_clipboard", {"text": "test"})]
)
async def test_browser_never_queues_if_rig_becomes_busy_after_admission(
    http, bundle, mocker, action, args
):
    pl = bundle.physiclaw
    payload = await _payload(http, action, **args)
    # Simulate losing the race between the idle check and acquiring the lock.
    mocker.patch.object(
        type(pl.rig), "busy", new_callable=PropertyMock, return_value=False
    )
    with pl.rig.locked():
        acquire = mocker.spy(pl.rig, "acquire")
        async with asyncio.timeout(WAIT_TIMEOUT):
            response = await http.post(ACTION, json=payload)
    assert response.status_code == 409 and response.json()["code"] == "busy"
    assert acquire.call_args.args == (0,)


async def test_rectified_stream_reads_each_publication_once_without_moving_the_arm(
    http, bundle, mocker
):
    pl = bundle.physiclaw
    encode = mocker.spy(perception, "encode_view_jpeg")
    park = mocker.patch.object(pl.rig, "park")
    first = PublishedFrame(PIXELS, time.time() - 0.1)
    second = PublishedFrame(255 - PIXELS, time.time())
    camera = pl.rig.cam.preview_with_time
    camera.side_effect = [first, second, RuntimeError("camera lost")]
    async with asyncio.timeout(WAIT_TIMEOUT):
        with pl.rig.locked():
            response = await http.get(STREAM)
    assert response.status_code == 200
    assert (
        response.headers["content-type"]
        == "multipart/x-mixed-replace; boundary=physiclaw"
    )
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"
    assert [call.kwargs["previous_at"] for call in camera.call_args_list] == [
        None,
        first.published_at,
        second.published_at,
    ]
    assert encode.call_count == 2
    start, a, b, end = response.content.split(b"--physiclaw")
    assert start == b"" and end == b"--\r\n"
    for part, sample in [(a, first), (b, second)]:
        headers, jpeg = _jpeg_part(part)
        assert headers["X-Frame-Busy"] == "1"
        assert int(headers["X-Frame-Age-Ms"]) >= 0
        assert "X-Frame-Id" not in headers
        assert "X-Frame-Generation" not in headers
        assert np.array_equal(decode_image(jpeg), sample.frame)
    pl.perception.cropped_snapshot.assert_not_called()
    park.assert_not_called()
    pl.perception.detect.assert_not_called()


async def test_stream_checks_camera_before_returning_success(http, bundle):
    preview = bundle.physiclaw.rig.cam.preview_with_time
    preview.side_effect = [
        RuntimeError("no camera"),
        PublishedFrame(PIXELS, time.time() - 3),
    ]
    for code, status in [("failed", 503), ("stale", 409)]:
        response = await http.get(STREAM)
        assert response.status_code == status
        assert response.json()["code"] == code


async def test_video_viewers_share_encoding_and_do_not_displace_action_ids(
    http, bundle, mocker
):
    pl = bundle.physiclaw
    payload = await _payload(http, "home_screen")
    home = mocker.spy(pl, "home_screen")
    clock = mocker.patch.object(video, "time")
    clock.monotonic.return_value = 0.0
    encode = mocker.spy(perception, "encode_view_jpeg")

    async def view():
        response = await http.head(STREAM)
        # Stagger requests across capture intervals.
        clock.monotonic.return_value += 1.0
        return response

    async with asyncio.timeout(WAIT_TIMEOUT):
        viewers = await asyncio.gather(*(view() for _ in range(70)))
    assert all(v.status_code == 200 and not v.content for v in viewers)
    assert encode.call_count == 1
    assert (await http.post(ACTION, json=payload)).json() == {"ok": True}
    home.assert_called_once()


@pytest.mark.parametrize("disconnect", [False, True])
async def test_slow_video_capture_is_shared_across_viewers(mocker, disconnect):
    clock = mocker.patch.object(video, "time")
    clock.monotonic.return_value = 0.0
    started = threading.Event()
    release = threading.Event()

    def capture(previous):
        started.set()
        assert release.wait(WAIT_TIMEOUT)
        return perception.Preview(b"frame", 1.0)

    read = mocker.Mock(side_effect=capture)
    stream = video.VideoStream(read)
    first = asyncio.create_task(stream.latest())
    try:
        assert await asyncio.to_thread(started.wait, WAIT_TIMEOUT)
        if disconnect:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first

        # More viewers arrive several ticks apart during the same capture.
        joined = asyncio.Event()

        async def join():
            clock.monotonic.return_value += 1
            joined.set()
            return await stream.latest()

        viewers = []
        for _ in range(3):
            joined.clear()
            viewers.append(asyncio.create_task(join()))
            await joined.wait()
    finally:
        release.set()
    frames = await asyncio.gather(*viewers)
    if not disconnect:
        assert await first is frames[0]
    assert all(frame is frames[0] for frame in frames)
    read.assert_called_once_with(None)


async def test_reader_joins_the_next_capture_without_waiting_an_extra_tick(mocker):
    clock = mocker.patch.object(video, "time")
    clock.monotonic.return_value = 0.0
    first = perception.Preview(b"first", 1.0)
    second = perception.Preview(b"second", 2.0)
    capture = mocker.Mock(side_effect=[first, second])
    stream = video.VideoStream(capture)
    reader = stream.frames(await stream.latest())
    assert await anext(reader) is first

    # Another viewer starts the next capture while this reader is sending.
    clock.monotonic.return_value = 1.0
    other = asyncio.create_task(stream.latest())
    await asyncio.sleep(0)
    sleep = mocker.spy(asyncio, "sleep")
    received = await anext(reader)

    assert received is second
    assert await other is second
    sleep.assert_not_awaited()


async def test_stream_stops_when_control_service_drains(http, bundle, mocker):
    mocker.patch.object(AppStatus, "should_exit", False)
    preview = bundle.physiclaw.rig.cam.preview_with_time

    def capture(**kwargs):
        if preview.call_count == 2:
            AppStatus.should_exit = True
        return _capture()

    preview.side_effect = capture
    async with asyncio.timeout(WAIT_TIMEOUT):
        response = await http.get(STREAM)
    assert response.content.count(b"Content-Type: image/jpeg") == 1
    assert response.content.endswith(b"--physiclaw--\r\n")


async def test_lost_readiness_retires_frames_and_blocks_gestures(http, bundle, mocker):
    before = (await http.get(FRAME)).headers
    payload = {"frame": before["X-Frame-Id"], "action": "home_screen"}
    pl = bundle.physiclaw
    home = mocker.patch.object(pl, "home_screen")
    pl.rig.unmark_ready()
    assert (await http.get(STATUS)).json()["ready"] is False
    assert (await http.get(FRAME)).json()["code"] == "not_ready"
    assert (await http.get(STREAM)).json()["code"] == "not_ready"
    assert (await http.post(ACTION, json=payload)).json()["code"] == "not_ready"
    assert pl.rig.cam.preview_with_time.call_count == 1
    pl.rig.mark_ready()
    after = (await http.get(FRAME)).headers
    assert before["X-Frame-Generation"] != after["X-Frame-Generation"]
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    home.assert_not_called()


@pytest.mark.parametrize(
    "action,args,expected",
    [
        ("tap", {"bbox": BOX}, (BOX,)),
        ("double_tap", {"bbox": BOX}, (BOX,)),
        ("long_press", {"bbox": BOX}, (BOX,)),
        ("go_back", {}, ()),
        ("home_screen", {}, ()),
        ("swipe", {"bbox": BOX, "direction": "left"}, (BOX, "left", "m", "medium")),
        (
            "swipe",
            {"bbox": BOX, "direction": "up", "size": "xl", "speed": "fast"},
            (BOX, "up", "xl", "fast"),
        ),
        ("send_to_clipboard", {"text": "phone text"}, ("phone text",)),
    ],
)
async def test_control_invokes_the_same_mcp_gestures_without_observation(
    http, bundle, mocker, action, args, expected
):
    call = mocker.spy(bundle.mcp, "call_tool")
    pl = bundle.physiclaw
    method = mocker.spy(pl, action)
    if action == "send_to_clipboard":
        execute = mocker.patch.object(pl.rig, "sync_clipboard", return_value=True)
    else:
        execute = mocker.spy(pl, "_execute")
    payload = await _payload(http, action, **args)
    await _frame(http)  # A newer frame alone leaves the target valid.
    response = await http.post(ACTION, json=payload)
    assert response.json() == {"ok": True}
    options = {} if action == "send_to_clipboard" else {"observe": "none"}
    call.assert_awaited_once_with(action, {**args, **options})
    method.assert_called_once_with(*expected, **options)
    pl.perception.cropped_snapshot.assert_not_called()
    pl.perception.detect.assert_not_called()
    execute.assert_called_once()
    generation = response.headers["X-Frame-Generation"]
    assert (await http.get(FRAME)).headers["X-Frame-Generation"] == generation
    await bundle.mcp.call_tool(action, args)
    assert (await http.get(FRAME)).headers["X-Frame-Generation"] != generation
    assert method.call_count == 2
    if options:
        method.assert_called_with(*expected, observe="peek")
        pl.perception.detect.assert_called_once()
    first, second = execute.call_args_list
    assert first == second


async def test_live_gesture_meters_the_next_preview_without_blocking_on_a_view(
    http, bundle, mocker
):
    pl = bundle.physiclaw
    pl.rig.cam.exposure_tunable = True
    park = mocker.spy(pl.rig, "park")
    fix = mocker.patch.object(pl.perception, "needs_inline_fix", return_value=True)
    tune = mocker.patch.object(pl.perception, "tune_now")
    schedule = mocker.patch.object(pl.perception, "_schedule_retune")
    save = mocker.patch("physiclaw.common.dumps.save_tool_call")
    payload = await _payload(http, "tap", bbox=BOX)
    before = time.time()
    assert (await http.post(ACTION, json=payload)).json() == {"ok": True}
    assert park.call_count == 2
    pl.perception.cropped_snapshot.assert_not_called()
    pl.rig.cam.preview_with_time.assert_called_once()
    pl.perception.detect.assert_not_called()
    save.assert_not_called()
    fix.assert_not_called()

    # Only frames strictly newer than the release can trigger an adjustment.
    preview = pl.rig.cam.preview_with_time
    for stamp in (before, pl.rig.revision.finished_at):
        preview.side_effect = [PublishedFrame(PIXELS, stamp)]
        _assert_display_only(await http.get(FRAME))
    schedule.assert_not_called()
    preview.side_effect = _capture
    await _frame(http)
    await _frame(http)
    schedule.assert_called_once()
    tune.assert_not_called()

    fix.return_value = False
    reply = await bundle.mcp.call_tool("tap", {"bbox": BOX})
    assert pl.perception.cropped_snapshot.call_count == 2
    pl.perception.detect.assert_called_once_with(PIXELS, KINDS)
    save.assert_called_once()
    assert [block.type for block in reply.content] == ["text", "image", "text"]


@pytest.mark.parametrize("change", ["delay", "operation"])
async def test_an_unrelated_preview_does_not_meter_a_past_gesture(
    http, bundle, mocker, change
):
    pl = bundle.physiclaw
    meter = mocker.spy(pl.perception, "check_preview_exposure")
    payload = await _payload(http, "tap", bbox=BOX)
    assert (await http.post(ACTION, json=payload)).json() == {"ok": True}
    if change == "delay":
        later = time.time() + control.MAX_FRAME_AGE + 1
        mocker.patch.object(control, "time").time.return_value = later
        pl.rig.cam.preview_with_time.side_effect = lambda **kwargs: PublishedFrame(
            PIXELS, later
        )
    else:
        with pl.rig.locked():
            pass
    await _frame(http)
    meter.assert_not_called()


@pytest.mark.parametrize("observe", ["peek", "frame", "none"])
async def test_failed_initial_park_prevents_motion(bundle, observe):
    arm = bundle.physiclaw.rig.arm
    arm.rapid_to.side_effect = [RuntimeError("park jammed"), None]

    with pytest.raises(ToolError, match="park jammed"):
        await bundle.mcp.call_tool("tap", {"bbox": BOX, "observe": observe})
    arm.tap.assert_not_called()
    assert bundle.physiclaw.rig.ready


@pytest.mark.parametrize("observe", ["peek", "frame", "none"])
async def test_failed_final_park_blocks_further_motion(http, bundle, observe):
    phone = bundle.physiclaw

    def jam_after_tap():
        phone.rig.arm.rapid_to.side_effect = RuntimeError("arm jammed")

    phone.rig.arm.tap.side_effect = jam_after_tap

    args = {"bbox": BOX, "observe": observe}
    if observe == "peek":
        reply = await bundle.mcp.call_tool("tap", args)
        assert "auto-view unavailable" in reply.content[0].text
    else:
        with pytest.raises(ToolError, match="action ran but the arm could not park"):
            await bundle.mcp.call_tool("tap", args)
    assert (await http.get(FRAME)).json()["code"] == "not_ready"
    with pytest.raises(ToolError, match="park"):
        await bundle.mcp.call_tool("tap", args)
    phone.rig.arm.tap.assert_called_once()
    assert not phone.rig.ready
    assert not phone.rig.busy


@pytest.mark.parametrize("observe", ["frame", "none"])
@pytest.mark.parametrize("jam", [False, True])
async def test_lightweight_sequence_preserves_step_results_without_a_verdict(
    bundle, observe, jam
):
    rig = bundle.physiclaw.rig
    tap = {"tool_name": "tap", "arg": BOX}
    bad = {
        "tool_name": "swipe",
        "arg": {"bbox": BOX, "direction": verdict.SCREEN_CHANGED},
    }
    args = {"actions": [tap, bad, tap], "observe": observe}
    if jam:
        rig.arm.rapid_to.side_effect = [None, None, RuntimeError("jammed")]
        with pytest.raises(ToolError, match="could not park") as error:
            await bundle.mcp.call_tool("sequence", args)
        receipt = str(error.value)
    else:
        reply = await bundle.mcp.call_tool("sequence", args)
        receipt = reply.content[0].text
    assert "1 tap ok" in receipt
    assert "2 swipe FAIL" in receipt
    assert "3 tap" not in receipt
    assert verdict.parse(receipt) is None
    rig.arm.tap.assert_called_once()
    rig.arm.swipe_to.assert_not_called()


async def test_park_error_after_invalid_first_step_does_not_claim_a_tap_ran(bundle):
    arm = bundle.physiclaw.rig.arm
    arm.rapid_to.side_effect = [None, RuntimeError("jammed")]
    steps = [{"tool_name": "tap", "arg": []}, {"tool_name": "tap", "arg": BOX}]

    with pytest.raises(ToolError, match="could not park") as error:
        await bundle.mcp.call_tool("sequence", {"actions": steps, "observe": "none"})

    assert "1 tap FAIL" in str(error.value)
    assert "action ran" not in str(error.value)
    arm.tap.assert_not_called()


async def test_confirmed_clipboard_transfer_survives_cleanup_failure(
    bundle, mocker, caplog
):
    rig = bundle.physiclaw.rig
    copy = mocker.patch.object(rig, "sync_clipboard", return_value=True)
    rig.arm.rapid_to.side_effect = RuntimeError("arm jammed")

    reply = await bundle.mcp.call_tool("send_to_clipboard", {"text": "test"})

    copy.assert_called_once()
    assert "auto-park failed" in caplog.text
    assert not reply.is_error
    assert reply.content[0].text.startswith("Copied 4 chars to phone clipboard")
    assert not rig.ready and not rig.busy


@pytest.mark.parametrize("action", ["tap", "send_to_clipboard"])
async def test_browser_reports_final_park_failure(http, bundle, mocker, action):
    pl = bundle.physiclaw
    jam = RuntimeError("arm jammed")
    args: dict[str, object]
    if action == "tap":
        args = {"bbox": BOX}
        run = mocker.patch.object(pl, "_execute", return_value="Tapped")
        park = mocker.patch.object(pl.rig, "park", side_effect=[None, jam])
    else:
        args = {"text": "test"}
        run = mocker.patch.object(pl, "_send_to_clipboard", return_value="Copied")
        park = mocker.patch.object(pl.rig, "park", side_effect=jam)

    payload = await _payload(http, action, **args)
    response = await http.post(ACTION, json=payload)
    assert response.status_code == 503 and response.json()["code"] == "park_failed"
    assert "arm could not park" in response.json()["error"]
    run.assert_called_once()
    assert not pl.rig.ready
    assert (await http.get(FRAME)).json()["code"] == "not_ready"
    assert (await http.post(ACTION, json=payload)).json()["code"] == "not_ready"
    mocker.stop(park)
    assert pl.become_ready()
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"


@pytest.mark.parametrize(
    "action,args,detail,code",
    [
        ("tap", {"bbox": BOX}, "overlaps AssistiveTouch", "blocked"),
        (
            "swipe",
            {"bbox": BOX, "direction": "up"},
            "crosses AssistiveTouch",
            "blocked",
        ),
        (
            "send_to_clipboard",
            {"text": "test"},
            "clipboard sync FAILED",
            "clipboard_unconfirmed",
        ),
    ],
)
async def test_browser_returns_localizable_errors_and_mcp_keeps_details(
    http, bundle, mocker, action, args, detail, code
):
    rig = bundle.physiclaw.rig
    rig.assistive_touch.overlaps_at.return_value = True
    rig.assistive_touch.swipe_crosses_at.return_value = True
    mocker.patch.object(rig, "sync_clipboard", return_value=False)
    payload = await _payload(http, action, **args)

    response = await http.post(ACTION, json=payload)

    assert response.json()["code"] == code
    assert detail in response.json()["error"]
    with pytest.raises(ToolError, match=detail):
        await bundle.mcp.call_tool(action, args)
    rig.arm.tap.assert_not_called()
    rig.arm.swipe_to.assert_not_called()


async def test_rejects_invalid_and_unsupported_gestures(http, bundle, mocker):
    payload = {"frame": await _frame(http)}
    tap = mocker.patch.object(bundle.physiclaw, "tap")
    for data in (
        {"action": "sequence", "actions": []},
        {"action": "unlock_phone"},
        {"action": "force_quit"},
        {"action": "tap", "bbox": [True, 0, 1, 1]},
        {"action": "tap", "bbox": [0, 0, 0, 1]},
        {"action": "tap", "bbox": BOX, "text": "oops"},
        {"action": "tap", "bbox": BOX, "observe": "peek"},
        {"action": "swipe", "bbox": BOX, "direction": "diagonal"},
        {"action": "send_to_clipboard", "text": ""},
        {"action": "send_to_clipboard", "text": "x" * 10_001},
    ):
        rejected = await http.post(ACTION, json={**payload, **data})
        assert rejected.status_code == 400
        assert rejected.json()["code"] == "invalid"
    tap.assert_not_called()
    for body in (b"{", b"null", b"[]", b"{}"):
        assert (await http.post(ACTION, content=body)).status_code == 400
    assert (await http.post(ACTION, content=b" " * 67000)).status_code == 413
    assert (await http.post(ACTION, json={"action": "home_screen"})).status_code == 400


async def test_intervening_mcp_tool_retires_all_browser_frames(http, bundle, mocker):
    first = (await http.get(FRAME)).headers
    second = (await http.get(FRAME)).headers
    assert first["X-Frame-Generation"] == second["X-Frame-Generation"]
    assert first["X-Frame-Id"] != second["X-Frame-Id"]
    home = mocker.spy(bundle.physiclaw, "home_screen")
    await bundle.mcp.call_tool("home_screen", {})
    for frame in (first["X-Frame-Id"], second["X-Frame-Id"]):
        response = await http.post(
            ACTION, json={"frame": frame, "action": "home_screen"}
        )
        assert response.status_code == 409
        assert response.json()["code"] == "stale"
    home.assert_called_once_with(observe="peek")
    after = (await http.get(FRAME)).headers
    assert first["X-Frame-Generation"] != after["X-Frame-Generation"]
    payload = {"frame": after["X-Frame-Id"], "action": "home_screen"}
    assert (await http.post(ACTION, json=payload)).json() == {"ok": True}
    assert home.call_count == 2


async def test_requires_fresh_camera_frames_even_on_failed_actions(
    http, bundle, mocker
):
    pl = bundle.physiclaw
    home = mocker.patch.object(pl, "_execute", side_effect=RuntimeError("arm offline"))
    payload = await _payload(http, "home_screen")
    for key in ("not-issued", ""):
        assert (await http.post(ACTION, json={**payload, "frame": key})).json()[
            "code"
        ] == "stale"
    home.assert_not_called()
    stamp = time.time()
    failed = await http.post(ACTION, json=payload)
    assert failed.json()["code"] == "failed" and "arm offline" in failed.json()["error"]
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    preview = pl.rig.cam.preview_with_time
    preview.side_effect = [PublishedFrame(PIXELS, stamp), _capture()]
    _assert_display_only(await http.get(FRAME))
    payload["frame"] = await _frame(http)
    mocker.patch.object(control, "MAX_FRAME_AGE", 0)
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    home.assert_called_once()


async def test_gesture_during_preview_retires_the_in_flight_image(http, bundle, mocker):
    pl = bundle.physiclaw
    payload = await _payload(http, "home_screen")
    mocker.spy(pl, "home_screen")
    entered, finish = threading.Event(), threading.Event()

    def capture(**kwargs):
        frame = _capture()
        entered.set()
        assert finish.wait(WAIT_TIMEOUT)
        return frame

    pl.rig.cam.preview_with_time.side_effect = capture
    preview = asyncio.create_task(http.get(FRAME))
    try:
        assert await asyncio.to_thread(entered.wait, WAIT_TIMEOUT)
        assert (await http.post(ACTION, json=payload)).json() == {"ok": True}
    finally:
        finish.set()
    _assert_display_only(await preview)
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    pl.home_screen.assert_called_once()
    payload["frame"] = await _frame(http)
    assert (await http.post(ACTION, json=payload)).json() == {"ok": True}


@pytest.fixture
def blocked_tap(bundle):
    rig = bundle.physiclaw.rig
    rig._lock = ObservedLock(rig._lock)
    entered, finish = threading.Event(), threading.Event()

    def tap():
        rig.assert_locked()
        entered.set()
        assert finish.wait(WAIT_TIMEOUT)

    rig.arm.tap.side_effect = tap
    return entered, finish


async def test_failed_park_blocks_queued_and_new_gestures_until_setup_recovers(
    http, bundle, blocked_tap
):
    phone = bundle.physiclaw
    rig = phone.rig
    entered, finish = blocked_tap
    payload = await _payload(http, "tap", bbox=BOX)
    live = asyncio.create_task(http.post(ACTION, json=payload))
    try:
        assert await asyncio.to_thread(entered.wait, WAIT_TIMEOUT)
        queued = asyncio.create_task(bundle.mcp.call_tool("go_back", {}))
        assert await asyncio.to_thread(rig._lock.contended.wait, WAIT_TIMEOUT)

        def jam_at_park(x, y):
            if (x, y) == rig.calibration.pct_to_grbl_mm.return_value:
                raise RuntimeError("park jammed")

        rig.arm.rapid_to.side_effect = jam_at_park
    finally:
        finish.set()
    assert (await live).json()["code"] == "park_failed"
    revision = rig.revision
    with pytest.raises(ToolError, match="park"):
        await wait_for(queued)
    with pytest.raises(ToolError, match="park"):
        await bundle.mcp.call_tool("tap", {"bbox": BOX})
    assert rig.revision == revision
    assert not rig.ready
    # Setup must park successfully before attempting its Home swipe.
    assert (await http.post("/api/phone/home")).status_code == 503
    assert not phone.become_ready()
    rig.arm.tap.assert_called_once()
    rig.arm.swipe_to.assert_not_called()

    rig.arm.rapid_to.side_effect = None
    assert (await http.post("/api/phone/home")).status_code == 200
    assert phone.become_ready()
    rig.arm.swipe_to.assert_called_once()
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    assert not (await bundle.mcp.call_tool("tap", {"bbox": BOX})).is_error
    assert rig.arm.tap.call_count == 2


@pytest.mark.parametrize("disconnect", [False, True])
async def test_mcp_waits_for_live_motion_even_if_the_client_disconnects(
    http, bundle, disconnect, blocked_tap
):
    pl = bundle.physiclaw
    entered, finish = blocked_tap
    payload = await _payload(http, "tap", bbox=BOX)
    pending = asyncio.create_task(http.post(ACTION, json=payload))
    try:
        assert await asyncio.to_thread(entered.wait, WAIT_TIMEOUT)
        assert (await http.get(STATUS)).json()["busy"]
        assert (await http.post(ACTION, json=payload)).json()["code"] == "busy"
        _assert_display_only(await http.get(FRAME))
        if disconnect:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        # An ordinary MCP caller still waits on the hardware and gets a full view.
        agent = asyncio.create_task(bundle.mcp.call_tool("go_back", {}))
        assert await asyncio.to_thread(pl.rig._lock.contended.wait, WAIT_TIMEOUT)
        assert not agent.done()
        assert (await http.get(STATUS)).json()["busy"]
        pl.rig.arm.swipe_to.assert_not_called()
    finally:
        finish.set()
    if not disconnect:
        assert (await pending).json() == {"ok": True}
    async with asyncio.timeout(WAIT_TIMEOUT):
        reply = await agent
    assert [part.type for part in reply.content] == ["text", "image", "text"]
    pl.rig.arm.tap.assert_called_once()
    pl.rig.arm.swipe_to.assert_called_once()
    assert not (await http.get(STATUS)).json()["busy"]
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    assert await _frame(http) != payload["frame"]


async def test_mcp_in_flight_blocks_browser_only(http, bundle, blocked_tap):
    payload = await _payload(http, "home_screen")
    entered, finish = blocked_tap
    pl = bundle.physiclaw

    pending = asyncio.create_task(bundle.mcp.call_tool("tap", {"bbox": BOX}))
    try:
        assert await asyncio.to_thread(entered.wait, WAIT_TIMEOUT)
        assert (await http.get(STATUS)).json()["busy"]
        assert (await http.post(ACTION, json=payload)).json()["code"] == "busy"
        _assert_display_only(await http.get(FRAME))
        pl.rig.cam.preview_with_time.side_effect = lambda **kwargs: PublishedFrame(
            PIXELS, time.time() - 3
        )
        assert (await http.get(FRAME)).json()["code"] == "stale"
    finally:
        finish.set()
        await pending
    assert not (await http.get(STATUS)).json()["busy"]
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    pl.rig.arm.swipe_to.assert_not_called()


async def test_setup_between_polls_retires_input_but_watch_does_not(http, bundle):
    pl = bundle.physiclaw
    before = (await http.get(FRAME)).headers
    # A passive poll can overlap a streamed frame. It must not cancel a drag.
    with pl.rig.locked(read_only=True):
        during = (await http.get(FRAME)).headers
        assert during["X-Frame-Generation"] == before["X-Frame-Generation"]
        assert "X-Frame-Busy" not in during
    pl.rig.cam.rotated_frame.return_value = None
    assert (await http.get("/api/phone/watch")).status_code == 200
    watched = (await http.get(FRAME)).headers
    assert watched["X-Frame-Generation"] == before["X-Frame-Generation"]
    switched = await http.post(
        "/api/bridge/switch", json={"mode": "calibrate", "phase": "dot"}
    )
    assert switched.status_code == 200
    payload = {"frame": before["X-Frame-Id"], "action": "tap", "bbox": BOX}
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    pl.rig.arm.rapid_to.assert_not_called()
    after = (await http.get(FRAME)).headers
    assert after["X-Frame-Generation"] != before["X-Frame-Generation"]


async def test_slow_watch_does_not_block_a_tap_or_report_it_as_a_wake(
    http, bundle, mocker
):
    phone = bundle.physiclaw
    payload = await _payload(http, "tap", bbox=BOX)
    poll = mocker.spy(phone.perception._watchdog, "poll")
    entered, finish = threading.Event(), threading.Event()

    def capture():
        entered.set()
        assert finish.wait(WAIT_TIMEOUT)
        return PIXELS

    phone.rig.cam.rotated_frame.side_effect = capture

    watch = asyncio.create_task(http.get("/api/phone/watch"))
    try:
        assert await asyncio.to_thread(entered.wait, WAIT_TIMEOUT)
        result = await http.post(ACTION, json=payload)
    finally:
        finish.set()

    assert (await watch).json() == {"wake": False, "reason": ""}
    assert result.json() == {"ok": True}
    phone.rig.arm.tap.assert_called_once()
    poll.assert_not_called()


@pytest.mark.parametrize("change", ["operation", "expiry", "readiness"])
async def test_target_is_rechecked_under_lock_before_even_parking(
    http, bundle, mocker, change
):
    pl = bundle.physiclaw
    payload = await _payload(http, "tap", bbox=BOX)
    started, resume = asyncio.Event(), asyncio.Event()
    original = bundle.mcp.call_tool

    async def delayed_call(action, args):
        started.set()
        await wait_for(resume.wait())
        return await original(action, args)

    mocker.patch.object(bundle.mcp, "call_tool", side_effect=delayed_call)
    pending = asyncio.create_task(http.post(ACTION, json=payload))
    try:
        # Invalidate the displayed frame between HTTP validation and worker dispatch.
        await wait_for(started.wait())
        if change == "operation":
            with pl.rig.locked():
                pass
        elif change == "expiry":
            clock = mocker.patch.object(control, "time")
            clock.time.return_value = time.time() + control.MAX_FRAME_AGE + 1
        else:
            pl.rig.unmark_ready()
    finally:
        resume.set()
    response = await wait_for(pending)

    assert response.json()["code"] == (
        "not_ready" if change == "readiness" else "stale"
    )
    pl.rig.arm.rapid_to.assert_not_called()
    pl.rig.arm.tap.assert_not_called()
    assert not pl.rig.busy


async def test_mcp_video_endpoint_and_plain_frame_share_pixels_without_detection(
    http, bundle, mocker
):
    phone = bundle.physiclaw
    preview = phone.rig.cam.preview_with_time
    descriptor = (await bundle.mcp.call_tool("stream", {})).structured_content
    assert descriptor == {
        "url": STREAM,
        "media_type": "multipart/x-mixed-replace; boundary=physiclaw",
        "max_fps": 15,
    }
    preview.assert_not_called()
    sample = _capture()
    preview.side_effect = [sample, sample, RuntimeError("lost camera")]
    park = mocker.spy(phone.rig, "park")
    [image] = (await bundle.mcp.call_tool("frame", {})).content
    async with asyncio.timeout(WAIT_TIMEOUT):
        response = await http.get(descriptor["url"])
    assert response.headers["content-type"] == descriptor["media_type"]
    _, part, _ = response.content.split(b"--physiclaw")
    headers, jpeg = _jpeg_part(part)
    assert headers["X-Frame-Generation"]
    assert jpeg == base64.b64decode(image.data)
    park.assert_not_called()
    phone.perception.cropped_snapshot.assert_not_called()
    phone.perception.detect.assert_not_called()

    # Use the frame ID from the displayed MJPEG part.
    call = mocker.spy(bundle.mcp, "call_tool")
    payload = {"frame": headers["X-Frame-Id"], "action": "tap", "bbox": BOX}
    assert (await http.post(ACTION, json=payload)).json() == {"ok": True}
    call.assert_awaited_once_with("tap", {"bbox": BOX, "observe": "none"})
    assert (await http.post(ACTION, json=payload)).json()["code"] == "stale"
    phone.rig.arm.tap.assert_called_once()
    phone.perception.detect.assert_not_called()
    phone.perception.cropped_snapshot.assert_not_called()
    assert preview.call_count == 3


async def test_live_stream_shares_ids_and_rejects_motion_without_an_extra_grab(
    bundle, mocker
):
    phone = bundle.physiclaw
    live = control.PhoneControl(bundle.mcp, phone)
    preview = phone.rig.cam.preview_with_time
    clock = mocker.patch.object(video, "time")
    clock.monotonic.return_value = 0.0
    meter = mocker.spy(phone.perception, "check_preview_exposure")

    async def reader() -> AsyncIterator[httpx.Headers]:
        response = await live.stream(head=False)
        assert isinstance(response, video.VideoResponse)
        async for data in response.body_iterator:
            assert isinstance(data, bytes)
            headers, _ = _jpeg_part(data)
            yield headers

    parts = [reader() for _ in range(70)]
    headers = await asyncio.gather(*(anext(r) for r in parts))
    assert preview.call_count == 1
    assert len({h["X-Frame-Id"] for h in headers}) == 1
    meter.assert_not_called()

    first = headers[0]
    args: dict[str, object] = {
        "action": "tap",
        "bbox": BOX,
        "frame": first["X-Frame-Id"],
    }
    await live.dispatch(args)
    assert preview.call_count == 1
    assert (await anext(reader()))["X-Frame-Busy"] == "1"
    # Advance the shared capture clock. A slow reader skips the busy part.
    clock.monotonic.return_value = 1.0
    with phone.rig.locked():
        busy = await anext(parts[0])
        assert busy["X-Frame-Busy"] == "1"
        assert "X-Frame-Id" not in busy
    meter.assert_not_called()
    clock.monotonic.return_value = 2.0
    idle = await anext(parts[0])
    assert idle["X-Frame-Generation"] != first["X-Frame-Generation"]
    assert (await wait_for(anext(parts[1])))["X-Frame-Id"] == idle["X-Frame-Id"]
    assert preview.call_count == 3
    # The intervening operation superseded the tap's exposure check.
    meter.assert_not_called()
    phone.perception.detect.assert_not_called()
    with pytest.raises(ToolError, match="Refresh"):
        await live.dispatch(args)


async def test_stalled_video_writer_has_a_deadline(mocker):
    mocker.patch.object(video, "_SEND_TIMEOUT", 0)

    async def stalled(message):
        if message["type"] == "http.response.body":
            await asyncio.Event().wait()

    async def parts():
        yield b"jpeg"

    with pytest.raises(TimeoutError):
        await video.VideoResponse(parts()).stream_response(stalled)


async def test_connection_discovers_video_once_and_handles_tool_failures(
    http, bundle, mocker
):
    call = mocker.spy(bundle.mcp, "call_tool")
    response = await http.get(STATUS)
    assert response.json()["stream"]["url"] == STREAM
    call.assert_awaited_once_with("stream", {})
    bundle.physiclaw.rig.cam.preview_with_time.assert_not_called()

    mocker.patch.object(
        bundle.mcp, "call_tool", return_value=CallToolResult(content=[], is_error=True)
    )
    failed = await http.get(STATUS)
    assert failed.status_code == 503
    assert failed.json()["code"] == "failed"
    action = await http.post(ACTION, json=await _payload(http, "home_screen"))
    assert action.status_code == 503
    assert "ok" not in action.json()


async def test_stream_ends_when_the_camera_stops_publishing(http, bundle, mocker):
    reader = frame_reader.FrameReader(mocker.Mock(), mocker.Mock())
    reader.publish(PIXELS)
    mocker.patch.object(reader, "FRAME_WAIT_SECONDS", 0)
    preview = bundle.physiclaw.rig.cam.preview_with_time
    preview.side_effect = reader.fresh_frame

    async with asyncio.timeout(WAIT_TIMEOUT):
        response = await http.get(STREAM)

    assert response.content.count(b"X-Frame-Id: ") == 1
    assert response.content.endswith(video.MJPEG_END)
    assert preview.call_count == 2
