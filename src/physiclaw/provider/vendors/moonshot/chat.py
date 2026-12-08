"""Set Moonshot chat options for Kimi models and preserve reasoning for continuations.

K2 uses a thinking switch. K3 uses reasoning effort, with the lowest effort for an
off request. Other model IDs receive no thinking override. The adapter inherits
cache markers because earlier K2 replays benefited from them.
"""

from typing import Any

from physiclaw.contract.dto import Thinking
from physiclaw.provider.chat.openai_compat import OpenAICompatibleProvider


class MoonshotChatProvider(OpenAICompatibleProvider):
    PROVIDER_ID = "moonshot"
    BASE_URL = "https://api.moonshot.cn/v1"
    # https://platform.kimi.ai/docs/guide/use-thinking-models
    REPLAY_REASONING_CONTENT = True

    def thinking_params(self, thinking: Thinking) -> dict[str, Any]:
        if self.model.startswith("kimi-k2"):
            off = thinking in ("off", "low")
            return {"thinking": {"type": "disabled" if off else "enabled"}}
        if self.model.startswith("kimi-k3"):
            effort = {"off": "low", "low": "low", "medium": "high", "high": "max"}
            return {"reasoning_effort": effort[thinking]}
        return {}
