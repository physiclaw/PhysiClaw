"""Pure DTO-to-wire history traversal and cache-marker placement.

Callers own conversation retention. Encoders and marker strategies own
native representation; this traversal preserves ordering without mutating
messages or performing I/O.
"""

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from itertools import chain

from physiclaw.contract.content import turn_metadata_message
from physiclaw.contract.dto import (
    ImageBlock,
    Message,
    OutputResultMessage,
    SystemMessage,
    ToolResultMessage,
)
from physiclaw.contract.turn import TurnMetadata

type EncodedMessage = dict[str, object] | list[dict[str, object]] | None

# Shared native cache marker; treat as immutable.
EPHEMERAL_CACHE_CONTROL = {"type": "ephemeral"}


class CacheMarkers:
    """Provider-owned marker shapes and retained stub count.

    History traversal supplies the system, superseded results and tail
    anchors. Providers mark only the placements their cache rewards.
    Hooks return shallow copies without mutating caller-owned entries;
    identity defaults disable marking for automatic-cache providers.
    """

    stub_count: int = 1

    def mark_system(self, entry: dict[str, object]) -> dict[str, object]:
        return entry

    def mark_stub(self, entry: dict[str, object]) -> dict[str, object]:
        return entry

    def mark_tail(self, entry: dict[str, object]) -> dict[str, object]:
        return entry


NO_CACHE_MARKERS = CacheMarkers()


def _has_image(content: object) -> bool:
    """True iff a tool result's DTO content carries an `ImageBlock` —
    i.e. it is (or was, until superseded) a live screen capture."""
    return isinstance(content, list) and any(isinstance(b, ImageBlock) for b in content)


def serialize_history(
    history: Sequence[Message],
    *,
    encode_message: Callable[[Message], EncodedMessage],
    markers: CacheMarkers,
    metadata: TurnMetadata | None = None,
) -> list[dict[str, object]]:
    """Serialize history and apply the provider's cache policy.

    Candidates are the leading system message, latest `stub_count`
    superseded results, and tail anchors around the live screen.
    Provider hooks choose which candidates to mark; volatile user
    tails and host metadata follow the anchors.

    Encoders may return one entry, several entries, or None to skip
    a message. Split results keep all receipts ahead of their image
    followups so parallel calls stay paired. Markers attach to the
    first entry; superseded results contain no images.
    """
    messages: Iterable[Message] = history
    if metadata is not None:
        # A fresh tail keeps producer metadata visible to the model without
        # mutating its conversation or importing another producer's context.
        messages = chain(history, (turn_metadata_message(metadata),))
    out: list[dict[str, object]] = []
    tool_followups: list[dict[str, object]] = []
    marked_stubs: deque[int] = deque(maxlen=markers.stub_count)
    before_image: int | None = None
    last_result: int | None = None
    for i, msg in enumerate(messages):
        is_result = isinstance(msg, (ToolResultMessage, OutputResultMessage))
        if not is_result and tool_followups:
            out.extend(tool_followups)
            tool_followups.clear()
        entries = encode_message(msg)
        if entries is None:
            continue
        if isinstance(entries, dict):
            entries = [entries]
        if not entries:
            continue
        if i == 0 and isinstance(msg, SystemMessage):
            out.append(markers.mark_system(entries[0]))
            out.extend(entries[1:])
        elif isinstance(msg, (ToolResultMessage, OutputResultMessage)):
            # Keep the result before the latest image stable when that image is superseded.
            if _has_image(msg.content):
                before_image = last_result
            last_result = len(out)
            if msg.is_superseded:
                marked_stubs.append(len(out))
            out.append(entries[0])
            if len(entries) > 1:
                tool_followups.extend(entries[1:])
        else:
            out.extend(entries)
    out.extend(tool_followups)
    for idx in marked_stubs:
        out[idx] = markers.mark_stub(out[idx])
    for anchor in (before_image, last_result):
        if anchor is not None and anchor not in marked_stubs:
            out[anchor] = markers.mark_tail(out[anchor])
    return out
