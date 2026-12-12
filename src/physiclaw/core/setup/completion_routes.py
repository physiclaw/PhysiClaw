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


def _report_ready_failure(worker: asyncio.Future[dict[str, bool]]) -> None:
    """Log failures because the readiness route returns without awaiting the worker."""
    if worker.cancelled():
        return
    try:
        worker.result()
    except Exception:
        log.exception("Setup readiness check failed")


def register(mcp: "RouteRegistrar", physiclaw: "PhysiClaw") -> None:
    """Register the home and readiness routes."""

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
        # A busy or closed rig can skip the transition. The wizard must
        # poll /api/status to learn when the rig is ready.
        def finish() -> dict[str, bool]:
            return {"ready": physiclaw.become_ready()}

        worker = asyncio.get_running_loop().run_in_executor(
            None, run_setup_step, physiclaw.rig, "finish.ready", finish
        )
        worker.add_done_callback(_report_ready_failure)
        return JSONResponse({"ok": True})
