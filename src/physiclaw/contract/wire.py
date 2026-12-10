"""Encode model exchanges for session logs and read the recorded content blocks.

Image payloads can be replaced with file references so the session can keep them
outside the JSON log.
"""

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, TypedDict

from physiclaw.contract.dto import ContentBlock, ImageBlock, TextBlock

# persist(mime, b64_data) -> path relative to the session dir, or "" on
# decode failure (the scrub falls back to a byte-count stub so the raw
# log still distinguishes an image from a tap result).
PersistImage = Callable[[str, str], str]


def content_record(
    content: str | Sequence[ContentBlock] | None,
) -> str | list[dict[str, object]]:
    """Encode DTO content for replayable logs, independently of any API adapter."""
    if isinstance(content, str):
        return content
    parts: list[dict[str, object]] = []
    for block in content or []:
        if isinstance(block, TextBlock):
            parts.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageBlock):
            parts.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": block.media_type,
                        "data": block.data_b64,
                    },
                }
            )
    return parts or ""


def scrub_request(body: Mapping[str, Any], persist: PersistImage) -> dict[str, object]:
    """Scrub images without changing the adapter's native request shape."""
    field = "input" if "input" in body else "messages"
    return {**body, field: scrub_messages(body.get(field, []), persist)}


def scrub_messages(
    messages: Iterable[Mapping[str, object]], persist: PersistImage
) -> list[dict[str, object]]:
    """Copy of `messages` with inline base64 image data replaced by a
    reference `persist` returns. `persist` is asked once per occurrence;
    whether a screen still in context maps to one file or a fresh one
    each request is the callback's policy (the session store keeps one
    file per frame).

    Handles image wire shapes (recognized at the block level, not the
    provider level):

      - OpenAI: `{"type": "image_url", "image_url": {"url": "data:..."}}`
      - Responses: `{"type": "input_image", "image_url": "data:..."}`
      - Anthropic: `{"type": "image", "source": {"type": "base64",
        "media_type": "...", "data": "..."}}`
    """
    out: list[dict[str, object]] = []
    for m in messages:
        field = "output" if m.get("type") == "function_call_output" else "content"
        c = m.get(field)
        if not isinstance(c, (list, tuple)):
            out.append(m if isinstance(m, dict) else dict(m))
            continue
        new_c: list[object] = []
        for b in c:
            if isinstance(b, Mapping):
                new_c.append(scrub_block(b, persist))
            else:
                new_c.append(b)
        out.append({**m, field: new_c})
    return out


def scrub_block(b: Mapping[str, Any], persist: PersistImage) -> dict[str, object]:
    """Scrub one content block; handles OpenAI `image_url`/`input_image`, Anthropic
    `image`, and Anthropic `tool_result` (whose nested `content` may
    itself contain image blocks). Pass-through for everything else
    (text, tool_use, …)."""
    if not isinstance(b, dict):
        b = dict(b)
    bt = b.get("type")
    if bt in ("image_url", "input_image"):
        url = (
            b.get("image_url", "")
            if bt == "input_image"
            else (b.get("image_url") or {}).get("url", "")
        )
        if not url.startswith("data:"):
            return b
        head, _, data = url.partition(",")
        mime = head[5:].partition(";")[0]
        rel = persist(mime, data) if data else ""
        scrubbed = rel or f"{head},<{len(data)}b unreadable>"
        return {
            **b,
            "image_url": scrubbed
            if bt == "input_image"
            else {**b["image_url"], "url": scrubbed},
        }
    if bt == "image":
        src = b.get("source") or {}
        if src.get("type") != "base64":
            return b
        data = src.get("data") or ""
        mime = src.get("media_type") or "image/jpeg"
        rel = persist(mime, data) if data else ""
        scrubbed_src = (
            {"type": "ref", "ref": rel}
            if rel
            else {"type": "base64", "byte_count": len(data)}
        )
        return {**b, "source": scrubbed_src}
    if bt == "tool_result":
        inner = b.get("content")
        if isinstance(inner, (list, tuple)):
            scrubbed_inner = [
                scrub_block(x, persist) if isinstance(x, Mapping) else x for x in inner
            ]
            return {**b, "content": scrubbed_inner}
        return b
    return b


def image_ref(block: Mapping[str, object]) -> str | None:
    """The persisted image path a scrubbed block carries (relative to
    the session dir), for either wire shape — the reader half of
    `scrub_block`. None for any other block, or an unscrubbed data URL."""
    bt = block.get("type")
    if bt in ("image_url", "input_image"):
        image = block.get("image_url")
        url = (
            image
            if bt == "input_image"
            else image.get("url")
            if isinstance(image, Mapping)
            else None
        )
        return (
            url
            if isinstance(url, str) and url and not url.startswith("data:")
            else None
        )
    if bt == "image":
        src = block.get("source")
        if isinstance(src, Mapping) and src.get("type") == "ref":
            ref = src.get("ref")
            return ref if isinstance(ref, str) and ref else None
    return None


def leaf_blocks(content: object) -> Iterator[dict[str, object]]:
    """A message's content as a flat run of typed blocks, whichever wire
    shape: Responses text becomes `text`, a bare string is one text block,
    and a `tool_result` opens into
    its own blocks. The one flattening every reader of the wire uses."""
    if isinstance(content, str):
        yield {"type": "text", "text": content}
        return
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_result":
            yield from leaf_blocks(block.get("content"))
        elif block.get("type") in ("text", "input_text", "output_text"):
            if isinstance(block.get("text"), str):
                yield {**block, "type": "text"}
        else:
            yield block


class ReplyGist(TypedDict):
    text: str
    calls: list[dict[str, object]]
    thinking: str


def reply_gist(raw: Mapping[str, Any]) -> ReplyGist | None:
    """What a raw provider reply said, in one shape whichever wire it
    came over: `text`, `calls` ([{name, args}]), `thinking`. None when
    the dict is neither the OpenAI nor the Anthropic shape — the caller
    shows it verbatim."""
    try:
        output = raw.get("output")
        if isinstance(output, list):
            items = [item for item in output if isinstance(item, dict)]
            parts = [
                part
                for item in items
                if item.get("type") == "message"
                for part in item.get("content", [])
                if isinstance(part, dict)
            ]
            return {
                "text": "".join(
                    part.get("refusal" if part["type"] == "refusal" else "text", "")
                    for part in parts
                    if part.get("type") in ("output_text", "refusal")
                ),
                "calls": [
                    {"name": item.get("name", "?"), "args": item.get("arguments", "")}
                    for item in items
                    if item.get("type") == "function_call"
                ],
                "thinking": "\n".join(
                    part.get("text", "")
                    for item in items
                    if item.get("type") == "reasoning"
                    for part in item.get("summary", [])
                ),
            }
        choices = raw.get("choices")
        if choices:  # the OpenAI shape
            msg = choices[0]["message"]
            content = msg.get("content")
            if not content:
                text = ""
            elif isinstance(content, str):
                text = content
            else:
                text = json.dumps(content, ensure_ascii=False)
            calls = [tc.get("function") or {} for tc in msg.get("tool_calls") or []]
            return {
                "text": text,
                "calls": [
                    {"name": fn.get("name", "?"), "args": fn.get("arguments", "")}
                    for fn in calls
                ],
                "thinking": str(msg.get("reasoning_content") or ""),
            }
        content = raw.get("content")
        if isinstance(content, list):  # the Anthropic shape
            blocks = [b for b in content if isinstance(b, dict)]
            return {
                "text": "\n".join(
                    str(b.get("text", "")) for b in blocks if b.get("type") == "text"
                ),
                "calls": [
                    {"name": b.get("name", "?"), "args": b.get("input")}
                    for b in blocks
                    if b.get("type") == "tool_use"
                ],
                "thinking": "\n".join(
                    str(b.get("thinking", ""))
                    for b in blocks
                    if b.get("type") == "thinking"
                ),
            }
    except (KeyError, IndexError, TypeError, AttributeError):
        pass
    return None
