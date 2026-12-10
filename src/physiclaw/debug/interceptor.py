"""Substitute scripted thread observations for real playbook tool results.

The channel's open and send macros lead to the scripted conversation after a
successful full replay. A send appends its outgoing message to the script.
Other macros keep their real results. A subsequent playbook peek can recognize
the thread again. Model-authored calls keep their real results.
"""

import logging
from collections.abc import Mapping, Sequence
from functools import cached_property

from physiclaw.common import gesture_vocab, verdict
from physiclaw.common.bbox import Bbox
from physiclaw.common.listing import Screen
from physiclaw.common.mcp_blocks import McpBlock
from physiclaw.conductor.spec.conventions import CHANNEL_APP, OPEN_MACRO, SEND_MACRO
from physiclaw.conductor.spec.match import match_screen
from physiclaw.conductor.spec.pack import qualified_macro
from physiclaw.conductor.spec.pages import PagePrint
from physiclaw.contract.dto import ToolCall
from physiclaw.debug import thread as vthread
from physiclaw.debug import thread_view

log = logging.getLogger(__name__)

# Peeking and waiting leave the phone on its current screen.
_KEEP_STATE = frozenset({gesture_vocab.PEEK, "wait"})
_OPEN = qualified_macro(CHANNEL_APP, OPEN_MACRO)
_SEND = qualified_macro(CHANNEL_APP, SEND_MACRO)


def build() -> "FakeChannel":
    """Create a scripted channel interceptor for one debug session."""
    return FakeChannel()


class FakeChannel:
    """Supply scripted channel observations for one session after real tool calls."""

    def __init__(self) -> None:
        self._on_thread = False

    @cached_property
    def _view(self) -> tuple[PagePrint | None, Bbox]:
        return thread_view.channel_view()

    @property
    def incoming(self) -> Bbox:
        """Return the incoming bubble region in normalized screen coordinates."""
        return self._view[1]

    def intercept(
        self,
        call: ToolCall,
        producer_id: str | None,
        blocks: Sequence[Mapping[str, object]],
    ) -> list[McpBlock] | None:
        """Return replacement blocks, or None to keep the tool's real result.

        The host supplies the producer ID. If the interceptor fails, use the real
        observation and require the next peek to identify the thread again.
        """
        try:
            return self._intercept(call, producer_id, blocks)
        except Exception:
            self._on_thread = False
            log.exception("Debug interceptor failed — keeping the real result")
            return None

    def _render(self, bubbles: list[vthread.Bubble]) -> str:
        return thread_view.render_listing(bubbles, *self._view)

    def _intercept(
        self,
        call: ToolCall,
        producer_id: str | None,
        blocks: Sequence[Mapping[str, object]],
    ) -> list[McpBlock] | None:
        args = call.arguments or {}
        macro = str(args.get("name") or "")
        if (
            producer_id == "physiclaw.playbook"
            and call.name == gesture_vocab.RUN_MACRO
            and macro in (_OPEN, _SEND)
        ):
            metadata = blocks[0].get("_meta") if blocks else None
            if (
                not isinstance(metadata, dict)
                or metadata.get(verdict.MACRO_OK_META) is not True
                or metadata.get(verdict.MACRO_COMPLETE_META) is not True
            ):
                self._on_thread = False
                return None
            if macro == _SEND:
                message = str((args.get("inputs") or {}).get("message") or "")
                bubbles = vthread.record_send(message)
            else:
                bubbles = vthread.load(strict=True).bubbles
            action = f"debug: {macro} ran on the phone — showing the scripted thread"
            self._on_thread = True
            log.info("%s", action)
            return thread_view.gesture_blocks(
                verdict.attach(action, True), self._render(bubbles)
            )
        if producer_id == "physiclaw.playbook" and call.name == gesture_vocab.PEEK:
            if not self._on_thread and self._reads_as_thread(blocks):
                self._on_thread = True
                log.info("Debug peek recognized the thread on the phone")
            if self._on_thread:
                log.debug("Rendering the scripted thread for a playbook peek")
                return thread_view.view_blocks(self._render(vthread.peek_bubbles()))
        if call.name not in _KEEP_STATE:
            self._on_thread = False
        return None

    def _reads_as_thread(self, blocks: Sequence[Mapping[str, object]]) -> bool:
        """Return whether the real screen matches the channel's thread fingerprint."""
        fingerprint, _ = self._view
        if fingerprint is None:
            return False
        screen = Screen.read(verdict.screen_text(blocks))
        return match_screen(screen, [fingerprint]).matches(fingerprint.page_id)
