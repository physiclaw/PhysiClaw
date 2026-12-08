"""Send the playbook's message through the user channel and advance after checking the
result.

References in the message are filled from the current run. A tell step never waits
for a reply.
"""

from physiclaw.conductor.spec.model import TellNode
from physiclaw.conductor.spec.refs import fill_refs
from physiclaw.conductor.walk import speak
from physiclaw.conductor.walk.surface import Step, Turn

KIND_TELL_SENT = "tell-sent"


class TellStep(Step[TellNode]):
    kinds = frozenset({KIND_TELL_SENT})

    def open(self) -> Turn:
        node, walk = self.node, self.walk
        text = str(
            fill_refs(
                node.message,
                speak.for_message(walk.ref_values()),
                where=f"tell {node.id!r} `message`",
            )
        )
        return speak.send(walk, KIND_TELL_SENT, text)

    def landed(self, kind: str) -> Turn:
        stop = speak.sent_landed(self.walk)
        if stop is not None:
            return stop
        return self.walk.advance_cursor()
