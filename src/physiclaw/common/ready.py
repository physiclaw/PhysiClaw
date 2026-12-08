"""Read hardware readiness from the server's status endpoint.

Only an explicit JSON true marks the server ready. Transport, HTTP, and JSON errors
propagate to the caller, which decides whether and when to retry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from physiclaw import port as platform

if TYPE_CHECKING:
    import httpx

STATUS_PATH = "/api/status"

# What every out-of-process driver says when nothing answers: the
# rehearsal commands, the studio, the pages tools. `mcp`, not `server`:
# both serve the same endpoint, but `server` also spawns the agent
# runtime, which would wake on its own hooks and drive the phone under
# whoever is rehearsing.
START_HINT = "Start it first: physiclaw mcp"


def ready_from_status(payload: object) -> bool:
    """Ready only when an ``/api/status`` body explicitly says ``true``."""
    return isinstance(payload, dict) and payload.get("ready") is True


async def check_ready(client: httpx.AsyncClient) -> bool:
    """Return the readiness flag using a client whose base URL points to the server."""
    r = await client.get(STATUS_PATH)
    r.raise_for_status()
    return ready_from_status(r.json())


def check_ready_once(base_url: str, *, timeout: float = 2.0) -> bool:
    """Fetch the server's readiness flag synchronously using the supplied timeout in
    seconds.
    """
    import httpx

    r = httpx.get(
        f"{base_url}{STATUS_PATH}",
        timeout=timeout,
        trust_env=platform.TRUST_PROXY_ENV,
    )
    r.raise_for_status()
    return ready_from_status(r.json())
