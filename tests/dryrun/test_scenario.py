"""Check the scripted provider contract with real fixture images."""

import base64
import io
import json
import time

import cv2
import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Route

from physiclaw.agent import layout
from physiclaw.agent.engine import skill
from physiclaw.common.listing import Element, format_elements
from physiclaw.core.orchestration.rig import HardwareRig
from physiclaw.core.vision.util import encode_view_jpeg
from physiclaw.dryrun import DAILY_ACTIONS, KEY, MODEL, DryRunError
from physiclaw.dryrun.devices import SerialDevice
from physiclaw.dryrun.runner import _seed_learned_layout
from physiclaw.dryrun.scenario import (
    DAILY_RESULT,
    JOB_DESCRIPTION,
    JOB_ID,
    JOB_SOURCE,
    LOG_ENTRY,
    MESSAGE,
    PARKED,
    REPLY,
    SCREEN_MM,
    SCREEN_ORIGIN,
    SCREEN_SIZE,
    ModelStub,
    Phone,
    _InputMessage,
    _ModelRequest,
    _reply_actions,
    _tool_receipt,
    _verify_image,
    calibration,
)

_BOX = (0.25, 0.55, 0.75, 0.65)
_LAMP_LABELS = ("Power on", "Warm selected", "Low brightness")


@pytest.fixture
async def provider():
    _seed_learned_layout()
    skills = layout.fill_builtin_boxes(skill.discover_builtin_skills())
    system = {"role": "system", "content": [_text(skill.render_builtin(skills))]}
    model = ModelStub()
    app = Starlette(routes=[Route("/v1/responses", model.respond, methods=["POST"])])
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://fixture",
        headers={"Authorization": f"Bearer {KEY}"},
    ) as client:

        async def reply(*content):
            return await client.post(
                "/v1/responses",
                json={
                    "model": MODEL,
                    "text": {"format": {"name": "turn_output"}},
                    "input": [system, {"role": "user", "content": list(content)}],
                },
            )

        yield reply, model


def _wake(source="phone", description="notification"):
    return _text(f"[Current wake — act on this]\n[2026-11-23] {source}: {description}")


def _text(text):
    return {"type": "input_text", "text": text}


def test_im_recipe_reports_which_step_is_missing_its_argument():
    prompt = '\n### im\nsequence(actions=[{"tool_name": "tap"}])'
    body: _ModelRequest = {"input": [{"role": "system", "content": [_text(prompt)]}]}

    with pytest.raises(DryRunError, match="IM send sequence step 1.*arg"):
        _reply_actions(body)


def _receipt(tool, *details):
    return [
        _text(text)
        for text in (
            "Structured output result:",
            f"{tool}: ok",
            "executed: True",
            *details,
        )
    ]


def _view(phone, *labels):
    listing = format_elements(
        Element(i, "text", label, _BOX, 1.0) for i, label in enumerate(labels)
    )
    frame = cv2.rotate(phone.frame(), cv2.ROTATE_90_CLOCKWISE)
    x, y = SCREEN_ORIGIN
    width, height = SCREEN_SIZE
    jpeg = encode_view_jpeg(frame[y : y + height, x : x + width])
    return [
        _text(listing),
        {
            "type": "input_image",
            "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode(),
        },
    ]


def test_back_gesture_rejects_stale_sent_image():
    phone = Phone()
    phone.screen = "sent"
    phone.sent_reply = REPLY
    image = _view(phone, "Chats")[1]["image_url"]

    with pytest.raises(DryRunError, match="did not show the chats"):
        _verify_image(image, "chats")


async def _action(reply, expected, *content):
    response = await reply(*content)
    assert response.status_code == 200, response.text
    text = response.json()["output"][0]["content"][0]["text"]
    action = json.loads(text)["action"]
    assert list(action) == [expected]
    return action[expected]


async def test_provider_follows_the_lamp_workflow(provider):
    reply, model = provider
    phone = Phone()
    steps = [
        ("peek", "notification", [_wake()], ()),
        ("tap", "notification", _receipt("peek"), ("Open message",)),
        ("update_progress", "message", _receipt("tap"), MESSAGE),
        ("tap", "message", _receipt("update_progress"), ("Open controls",)),
        ("create_job", "controls", _receipt("tap"), ()),
        (
            "sequence",
            "controls",
            _receipt("create_job"),
            ("Power off", "Warm", "Brightness"),
        ),
        ("append_log", "done", _receipt("sequence"), _LAMP_LABELS),
        ("read_logs", "done", _receipt("append_log"), ()),
        ("tap", "done", _receipt("read_logs", LOG_ENTRY), ("Reply to Sam",)),
        ("sequence", "chat", _receipt("tap"), ("Sam", "Message")),
        ("go_back", "sent", _receipt("sequence"), ("Sam", REPLY)),
        ("home_screen", "chats", _receipt("go_back"), ("Chats",)),
        ("update_progress", "home", _receipt("home_screen"), ("Desk lamp",)),
        ("end_session", "done", _receipt("update_progress"), ()),
    ]

    action = None
    for expected, screen, receipt, labels in steps:
        phone.screen = screen
        view = _view(phone, *labels) if labels else []
        action = await _action(reply, expected, *receipt, *view)

    assert action is not None and action["status"] == "DONE"
    assert model.turns == len(steps)
    extra = await reply()
    assert extra.status_code == 422
    assert "extra request" in extra.json()["error"]


async def test_daily_session_logs_the_observation_and_finishes_the_job(provider):
    reply, model = provider
    model.actions = DAILY_ACTIONS
    phone = Phone()
    phone.screen = "home"
    home = _view(phone, "Desk lamp")
    phone.screen = "done"
    lamp = _view(phone, *_LAMP_LABELS)

    await _action(reply, "peek", _wake(JOB_SOURCE, JOB_DESCRIPTION))
    await _action(reply, "tap", *_receipt("peek"), *home)
    log = await _action(reply, "append_log", *_receipt("tap"), *lamp)
    await _action(reply, "home_screen", *_receipt("append_log"))
    job = await _action(reply, "finish_job", *_receipt("home_screen"), *home)
    close = await _action(reply, "end_session", *_receipt("finish_job"))

    assert model.turns == len(DAILY_ACTIONS)
    assert DAILY_RESULT in log["entry"]
    assert job == {"id": JOB_ID, "status": "done", "recap": DAILY_RESULT}
    assert close["status"] == "DONE"
    assert close["recap"] == DAILY_RESULT


@pytest.mark.parametrize(
    ("screen", "labels", "error"),
    [
        ("message", ("Open message",), "did not show the notification"),
        ("notification", ("Sam",), "Expected 'Open message'"),
    ],
)
async def test_provider_rejects_inconsistent_peek(provider, screen, labels, error):
    reply, model = provider
    phone = Phone()
    phone.screen = screen
    assert (await reply(_wake())).status_code == 200

    response = await reply(*_receipt("peek"), *_view(phone, *labels))

    assert response.status_code == 422
    assert error in response.json()["error"]
    assert model.turns == 1


@pytest.mark.parametrize("wake", ["phone", "cron:other-job"])
async def test_daily_session_rejects_unrelated_wake(provider, wake):
    reply, model = provider
    model.actions = DAILY_ACTIONS
    response = await reply(_wake(wake, JOB_DESCRIPTION))
    assert response.status_code == 422
    assert "wake context" in response.json()["error"]


def _touch(phone, start, end=None, duration=0.1):
    def point(x, y):
        return complex(
            x * SCREEN_MM[0] / SCREEN_SIZE[0], y * SCREEN_MM[1] / SCREEN_SIZE[1]
        )

    phone.touch(point(*start), point(*(end or start)), duration)


def test_lamp_settings_survive_returning_home_and_reopening_controls():
    phone = Phone()
    phone.screen = "controls"
    _touch(phone, (210, 500))
    _touch(phone, (210, 620))
    _touch(phone, (300, 720), (175, 720))
    assert phone.screen == "done"
    _touch(phone, (210, 790), (210, 400))
    assert phone.screen == "home"
    phone.notify()
    assert phone.screen == "home"
    _touch(phone, (210, 500))
    assert phone.failure is None
    assert phone.screen == "done"


@pytest.mark.parametrize(
    ("screen", "start", "end", "duration", "error"),
    [
        ("idle", (210, 500), None, 0.1, "Unexpected touch"),
        ("controls", (210, 500), None, 0.01, "ended after"),
        ("controls", (210, 500), (250, 500), 0.1, "tap moved"),
        ("warm", (300, 720), (350, 720), 0.3, "Brightness slider"),
        ("done", (210, 790), (210, 700), 0.3, "bottom-edge swipe"),
        ("sent", (10, 400), (100, 400), 0.3, "back swipe"),
        ("keyboard", (39, 260), None, 0.1, "clipboard shortcut"),
        ("keyboard", (170, 500), None, 0.1, "long press"),
        ("draft", (360, 730), None, 0.1, "composer was empty"),
    ],
)
def test_invalid_gesture_stops_the_virtual_phone(screen, start, end, duration, error):
    phone = Phone(lambda: REPLY)
    phone.screen = screen
    _touch(phone, start, end, duration)
    failure = phone.failure
    assert failure is not None
    assert error in failure

    _touch(phone, (210, 500))
    assert phone.screen == screen
    assert phone.failure == failure


def test_invalid_shortcut_gesture_cannot_reuse_a_previous_clipboard_fetch():
    phone = Phone(lambda: REPLY)
    phone.screen = "keyboard"
    _touch(phone, (39, 260), duration=1.2)
    assert phone.clipboard == REPLY

    _touch(phone, (39, 260), duration=0.1)

    assert phone.failure is not None and "clipboard" in phone.failure


def test_empty_clipboard_fetch_clears_stale_text_and_fails_the_shortcut():
    phone = Phone(lambda: "")
    phone.screen = "keyboard"
    phone.clipboard = REPLY

    _touch(phone, (39, 260), duration=1.2)

    assert phone.clipboard == ""
    assert phone.failure is not None and "clipboard" in phone.failure


def test_chat_reply_comes_from_the_fetched_and_pasted_text():
    phone = Phone(lambda: "Wrong reply")
    phone.screen = "chat"
    _touch(phone, (180, 760))
    _touch(phone, (39, 260), duration=1.2)
    _touch(phone, (170, 500), duration=1.2)
    _touch(phone, (90, 450))
    _touch(phone, (360, 730))
    assert phone.failure is None
    assert phone.screen == "sent"
    assert phone.sent_reply == "Wrong reply"
    assert phone.sent_reply != REPLY
    _touch(phone, (10, 400), (300, 400))
    assert phone.screen == "chats"
    _touch(phone, (210, 790), (210, 400))
    assert phone.failure is None
    assert phone.screen == "home"


@pytest.mark.parametrize(
    ("header", "status", "execution"),
    [
        (
            "Structured output result (error):",
            "update_progress: error",
            "executed: True",
        ),
        ("Structured output result:", "update_progress: ok", "executed: False"),
        ("Structured output result:", "append_log: ok", "executed: True"),
    ],
)
def test_model_requires_latest_expected_action_to_succeed(header, status, execution):
    earlier: _InputMessage = {
        "role": "user",
        "content": _receipt("update_progress", "progress updated"),
    }
    latest: _InputMessage = {
        "role": "user",
        "content": [_text(line) for line in (header, status, execution)],
    }

    with pytest.raises(DryRunError, match="successful update_progress receipt"):
        _tool_receipt({"input": [earlier, latest]}, "update_progress")


@pytest.mark.parametrize("x_scale, expected", [(68, "message"), (120, "notification")])
def test_virtual_touch_depends_on_real_arm_mapping(monkeypatch, x_scale, expected):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    phone = Phone()
    phone.notify()
    controller = SerialDevice(PARKED, phone.touch, io.StringIO())
    rig = HardwareRig(serial_backend=controller)
    rig.calibration = calibration()
    assert rig.calibration.pct_to_grbl is not None
    rig.calibration.pct_to_grbl[0, 0] = x_scale

    try:
        with rig.locked():
            rig.connect_arm()
            assert rig.restore_park_origin()
            rig.move_to_bbox_center([0.4, 0.60, 0.6, 0.63])
            rig.require_arm().tap()
    finally:
        rig.shutdown()

    assert phone.screen == expected
    assert (phone.failure is not None) == (expected == "notification")
