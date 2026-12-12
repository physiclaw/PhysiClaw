"""Setup completion routes retain the asynchronous readiness contract."""

import asyncio
import json
from unittest.mock import MagicMock

import pytest

from physiclaw.core.setup import completion_routes


def test_completion_register_wires_all_routes(fake_mcp):
    completion_routes.register(fake_mcp, MagicMock())

    paths = {(p, ms[0]) for p, ms, _ in fake_mcp.routes}

    assert paths == {("/api/phone/home", "POST"), ("/api/ready", "POST")}


# ---------- /api/phone/home ----------


@pytest.mark.asyncio
async def test_home_screen_route_dispatches(fake_mcp, async_request) -> None:
    pl = MagicMock()
    completion_routes.register(fake_mcp, pl)

    resp = await fake_mcp.get("/api/phone/home", "POST")(async_request())

    pl.return_home_for_setup.assert_called_once_with()
    assert json.loads(bytes(resp.body).decode()) == {"ok": True}


@pytest.mark.asyncio
async def test_home_screen_route_returns_503_on_failure(
    fake_mcp,
    async_request,
) -> None:
    pl = MagicMock()
    pl.return_home_for_setup.side_effect = RuntimeError("arm jammed")
    completion_routes.register(fake_mcp, pl)

    resp = await fake_mcp.get("/api/phone/home", "POST")(async_request())

    assert resp.status_code == 503


# ---------- /api/ready ----------


@pytest.mark.asyncio
async def test_ready_route_returns_ok_immediately(
    fake_mcp,
    async_request,
) -> None:
    pl = MagicMock()
    pl.become_ready.return_value = True
    completion_routes.register(fake_mcp, pl)

    resp = await fake_mcp.get("/api/ready", "POST")(async_request())

    assert json.loads(bytes(resp.body).decode()) == {"ok": True}


@pytest.fixture
async def ready_worker(
    fake_mcp, async_request, mocker
) -> asyncio.Future[dict[str, bool]]:
    loop = asyncio.get_running_loop()
    worker = loop.create_future()
    mocker.patch.object(loop, "run_in_executor", return_value=worker)
    completion_routes.register(fake_mcp, MagicMock())

    response = await fake_mcp.get("/api/ready", "POST")(async_request())
    assert response.status_code == 200
    return worker


@pytest.mark.asyncio
async def test_ready_worker_failure_is_logged_after_acknowledgement(
    ready_worker, caplog
):
    ready_worker.set_exception(RuntimeError("settle failed"))
    await asyncio.sleep(0)

    assert "Setup readiness check failed" in caplog.text
    assert "settle failed" in caplog.text


@pytest.mark.asyncio
async def test_cancelled_ready_worker_does_not_report_a_failure(ready_worker, caplog):
    ready_worker.cancel()
    await asyncio.sleep(0)

    assert not caplog.records


@pytest.mark.asyncio
async def test_ready_route_fires_become_ready_off_thread(
    fake_mcp, async_request
) -> None:
    import threading

    from tests.timing_helpers import WAIT_TIMEOUT, wait_for

    pl = MagicMock()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    # Hold the worker open until the route has returned.
    resume = threading.Event()
    finished = asyncio.Event()
    main_thread = threading.get_ident()
    errors = []

    def become_ready() -> bool:
        try:
            assert threading.get_ident() != main_thread
            loop.call_soon_threadsafe(started.set)
            assert resume.wait(WAIT_TIMEOUT)
        except BaseException as exc:
            errors.append(exc)
        finally:
            loop.call_soon_threadsafe(finished.set)
        return True

    pl.become_ready.side_effect = become_ready
    completion_routes.register(fake_mcp, pl)

    try:
        await wait_for(fake_mcp.get("/api/ready", "POST")(async_request()))
        await wait_for(started.wait())
        assert not finished.is_set()
    finally:
        resume.set()
        await wait_for(finished.wait())
    assert errors == []
    pl.become_ready.assert_called_once()
