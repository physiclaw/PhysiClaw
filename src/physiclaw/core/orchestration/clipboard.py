"""Track clipboard confirmation timeouts across gestures on one rig.

The caller holds the rig lock when starting an attempt or recording its
outcome. A recent miss shortens the next wait. Consecutive misses add
troubleshooting guidance to the error message.
"""

import time
from collections.abc import Callable


class ClipboardSyncError(RuntimeError):
    """The bridge received no confirmation for the queued text.

    Raising this error stops a gesture sequence before a subsequent paste
    can insert the previous clipboard contents.
    """


class ClipboardSyncState:
    """Track consecutive delivery timeouts until a confirmation or a long idle interval."""

    # The first attempt allows time for the Shortcuts app to start.
    CONFIRM_SECONDS = 30.0
    RETRY_CONFIRM_SECONDS = 8.0
    # An old failure should not shorten the first wait of a later session.
    MISS_DECAY_SECONDS = 600.0

    def __init__(self, now: Callable[[], float] = time.monotonic) -> None:
        self._now = now
        self._misses = 0
        self._miss_at = 0.0  # clock reading of the last miss

    def begin(self) -> float:
        """Discard stale misses and return the confirmation timeout in seconds."""
        if self._misses and self._now() - self._miss_at > self.MISS_DECAY_SECONDS:
            self._misses = 0
        return self.CONFIRM_SECONDS if self._misses == 0 else self.RETRY_CONFIRM_SECONDS

    def confirm(self) -> None:
        """Clear the miss count after the bridge confirms delivery."""
        self._misses = 0

    def record_miss(self, connectivity_hint: str | None = None) -> str:
        """Count a timeout and return an error message with guidance for repeated misses."""
        self._misses += 1
        self._miss_at = self._now()
        msg = (
            "clipboard sync FAILED — AssistiveTouch long-pressed but the "
            "phone never fetched the text; its clipboard still holds the "
            "PREVIOUS content, so do NOT paste"
        )
        if connectivity_hint:
            msg += f" ({connectivity_hint})"
        if self._misses >= 2:
            msg += (
                f". Miss #{self._misses} in a row — the clipboard "
                "Shortcut is broken (moved AssistiveTouch button, a "
                "Shortcuts permission dialog, or the phone lost the LAN). "
                "STOP retrying this path: type with the keyboard instead, "
                "or report the problem to your user"
            )
        return msg
