"""Tests for `physiclaw.contract.wire` — the reader half of the codec:
request messages as leaf blocks, texts, and persisted image refs."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from physiclaw.contract import wire
from tests.support.assertions import present


def test_image_ref_reads_both_scrubbed_shapes_only() -> None:
    assert (
        wire.image_ref({"type": "image_url", "image_url": {"url": "images/a.jpg"}})
        == "images/a.jpg"
    )
    assert (
        wire.image_ref(
            {"type": "image", "source": {"type": "ref", "ref": "images/b.jpg"}}
        )
        == "images/b.jpg"
    )
    # Unscrubbed data, a byte-count stub, and text are not refs.
    assert (
        wire.image_ref(
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,xx"}}
        )
        is None
    )
    assert (
        wire.image_ref({"type": "image", "source": {"type": "base64", "byte_count": 3}})
        is None
    )
    assert wire.image_ref({"type": "text", "text": "images/a.jpg"}) is None


def test_scrub_and_image_ref_round_trip() -> None:
    from physiclaw.contract.decision import freeze_mapping

    persisted = lambda mime, data: "images/x.jpg"  # noqa: E731
    for block in (
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aGk="}},
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": "aGk="},
        },
    ):
        scrubbed = wire.scrub_block(block, persisted)
        assert wire.image_ref(scrubbed) == "images/x.jpg"
        assert wire.image_ref(freeze_mapping(scrubbed)) == "images/x.jpg"


@pytest.mark.parametrize("bad_text", [None, [], {}, 42, False])
@pytest.mark.parametrize("kind", ["text", "input_text", "output_text"])
def test_leaf_blocks_excludes_malformed_text_from_replay(bad_text, kind):
    content = [{"type": kind, "text": bad_text}, {"type": kind, "text": "kept"}]

    blocks = list(wire.leaf_blocks(content))

    assert blocks == [{"type": "text", "text": "kept"}]


@pytest.mark.parametrize(
    "block",
    [
        {"type": "image_url", "image_url": []},
        {"type": "image_url", "image_url": "bad"},
        {"type": "image_url", "image_url": {"url": 7}},
        {"type": "image", "source": "bad"},
        {"type": "image", "source": {"type": "ref", "ref": []}},
        {"type": "image", "source": {"type": "ref", "ref": 7}},
    ],
)
def test_image_ref_returns_none_for_malformed_reference(block):
    ref = wire.image_ref(block)

    assert ref is None


def test_scrub_preserves_openai_image_detail_and_block_metadata():
    block = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,aGk=", "detail": "high"},
        "cache_control": {"type": "ephemeral"},
    }

    result = wire.scrub_block(block, lambda mime, data: "images/x.png")

    assert result == {
        "type": "image_url",
        "image_url": {"url": "images/x.png", "detail": "high"},
        "cache_control": {"type": "ephemeral"},
    }
    assert isinstance(block["image_url"], dict)
    assert block["image_url"]["url"] == "data:image/png;base64,aGk="


def test_scrub_preserves_anthropic_block_metadata():
    block = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
        "cache_control": {"type": "ephemeral"},
    }

    result = wire.scrub_block(block, lambda mime, data: "images/x.png")

    assert result == {
        "type": "image",
        "source": {"type": "ref", "ref": "images/x.png"},
        "cache_control": {"type": "ephemeral"},
    }
    assert isinstance(block["source"], dict)
    assert block["source"]["data"] == "aGk="


_nested_text = st.recursive(
    st.text().map(lambda text: ({"type": "text", "text": text}, [text])),
    lambda children: st.lists(children, max_size=4).map(
        lambda items: (
            {"type": "tool_result", "content": [item[0] for item in items]},
            [text for item in items for text in item[1]],
        )
    ),
    max_leaves=20,
)


@settings(max_examples=500, derandomize=True)
@given(_nested_text)
def test_nested_text_survives_scrubbing_and_json_roundtrip(case):
    block, expected = case
    messages = [{"role": "tool", "content": [block]}]
    original = deepcopy(messages)

    scrubbed = wire.scrub_messages(messages, lambda mime, data: "images/x.png")
    restored = json.loads(json.dumps(scrubbed))
    blocks = list(wire.leaf_blocks(restored[0]["content"]))

    assert [b["text"] for b in blocks] == expected
    assert messages == original


@pytest.mark.parametrize(
    "raw, expected",
    json.loads(
        (
            Path(__file__).resolve().parents[1] / "data/contract/reply_gist_cases.json"
        ).read_text(encoding="utf-8")
    ),
)
def test_reply_gist_normalizes_known_wire_shapes_and_leaves_unknown_raw(raw, expected):
    gist = wire.reply_gist(raw)

    assert gist == expected


def test_frozen_request_scrubs_nested_tool_result_images():
    from physiclaw.contract.decision import decision_json, freeze_mapping

    image = {"type": "image", "source": {"type": "base64", "data": "YWJj"}}
    result = {"type": "tool_result", "content": [image]}
    original = {"messages": [{"role": "user", "content": [result]}]}
    body = freeze_mapping(original)

    scrubbed = wire.scrub_request(body, lambda mime, data: "images/frame.jpg")

    assert "YWJj" not in json.dumps(scrubbed)
    assert decision_json(body) == original
    assert isinstance(scrubbed["messages"], list)
    block = scrubbed["messages"][0]["content"][0]["content"][0]
    assert wire.image_ref(block) == "images/frame.jpg"


def test_responses_trace_scrubs_images_reads_text_and_preserves_native_body():
    from copy import deepcopy

    block = {
        "type": "input_image",
        "image_url": "data:image/jpeg;base64,YWJj",
        "detail": "auto",
    }
    body = {
        "store": False,
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "listing"}, block],
            },
            {"type": "function_call_output", "call_id": "call-1", "output": [block]},
        ],
    }
    original = deepcopy(body)
    scrubbed = wire.scrub_request(body, lambda mime, data: "images/frame.jpg")
    assert body == original
    assert "messages" not in scrubbed
    assert "data:" not in json.dumps(scrubbed)
    assert isinstance(scrubbed["input"], list)
    for part in (scrubbed["input"][0]["content"][1], scrubbed["input"][1]["output"][0]):
        assert wire.image_ref(part) == "images/frame.jpg"
        assert part["detail"] == "auto"
    assert (
        list(wire.leaf_blocks(scrubbed["input"][0]["content"]))[0]["text"] == "listing"
    )


def test_responses_reply_gist_includes_refusal():
    refusal = {"type": "refusal", "refusal": "Declined"}
    raw = {"output": [{"type": "message", "content": [refusal]}]}

    assert present(wire.reply_gist(raw))["text"] == "Declined"


def test_responses_reply_gist_preserves_text_calls_and_summary():
    raw = {
        "output": [
            {
                "type": "reasoning",
                "encrypted_content": "opaque",
                "summary": [{"type": "summary_text", "text": "summary"}],
            },
            {"type": "message", "content": [{"type": "output_text", "text": "hello"}]},
            {"type": "function_call", "name": "peek", "arguments": "{}"},
        ]
    }
    assert wire.reply_gist(raw) == {
        "text": "hello",
        "calls": [{"name": "peek", "args": "{}"}],
        "thinking": "summary",
    }


@pytest.mark.parametrize("tag", [None, [], {}, 42])
def test_unknown_block_type_does_not_break_trace_reader(tag):
    block = {"type": tag, "text": "unknown"}
    assert list(wire.leaf_blocks([block])) == [block]
    assert wire.image_ref(block) is None
    assert wire.scrub_block(block, lambda mime, data: "images/x.jpg") == block
