"""Setup completion: return home, settle the camera, then confirm readiness."""

import asyncio
import logging
from typing import TYPE_CHECKING

from starlette.requests import Request
from starlette.responses import JSONResponse

from physiclaw.core.setup.run_log import run_setup_step

if TYPE_CHECKING:
    from physiclaw.core.orchestration import PhysiClaw
    from physiclaw.core.server.planes import RouteRegistrar

log = logging.getLogger(__name__)


def register(mcp: "RouteRegistrar", physiclaw: "PhysiClaw") -> None:
    """Register completion endpoints; requests acknowledge, workers record outcomes."""

    @mcp.custom_route("/api/phone/home", methods=["POST"])
    async def _home(request: Request) -> JSONResponse:
        try:
            await asyncio.to_thread(
                run_setup_step,
                physiclaw.rig,
                "finish.home",
                physiclaw.return_home_for_setup,
            )
            return JSONResponse({"ok": True})
        except Exception as e:
            log.exception("home_screen failed")
            return JSONResponse({"error": str(e)}, status_code=503)

    @mcp.custom_route("/api/ready", methods=["POST"])
    async def _mark_ready(request: Request) -> JSONResponse:
        # Tune exposure before reporting readiness without blocking the
        # wizard. Poll /api/status for completion because a busy or closed rig
        # can skip the transition.
        def finish() -> dict[str, bool]:
            return {"ready": physiclaw.become_ready()}

        asyncio.get_running_loop().run_in_executor(
            None, run_setup_step, physiclaw.rig, "finish.ready", finish
        )
        return JSONResponse({"ok": True})
