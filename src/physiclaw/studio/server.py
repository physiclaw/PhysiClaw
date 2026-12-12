"""Serve Studio's controls and recorded-session viewer over HTTP.

Live requests share one rig. A playbook step or macro run holds the session lock
for its job, and competing control requests receive a busy response.
Recorded-session views read saved files without connecting to hardware.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from html import escape
from pathlib import Path
from typing import Final, TypedDict

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
)
from starlette.routing import Route

from physiclaw.agent.trace import viewer
from physiclaw.agent.trace.store import recent_sessions, resolve_session
from physiclaw.common import assets, gesture_vocab, paths
from physiclaw.common.control_gate import ControlGate
from physiclaw.common.logger.session_artifacts import mime_for, resolve_image
from physiclaw.common.ready import START_HINT
from physiclaw.common.text import load_json, read_text
from physiclaw.conductor.drive.hooks import Emit, McpCaller, Observe
from physiclaw.conductor.spec.pack import split_ref
from physiclaw.conductor.spec.specfile import SpecError
from physiclaw.contract.dto import ToolCall
from physiclaw.debug import macros as debug_macros
from physiclaw.debug import stepping
from physiclaw.macros.model import MacroError
from physiclaw.studio.session import Session, view_reply

log = logging.getLogger(__name__)

STATIC_DIR = assets.STATIC_DIR / "studio"
REVIEW_PATH = "/review/"

BUSY_MSG = "a call is already in flight — one rig"
STEPPING_MSG = "a step is already running — one rig"

# What a job runs — the snapshot's `kind`.
KIND_STEP = "step"
KIND_MACRO = "macro"

# The step request's string fields, passed to the driver by name.
_STEP_STRINGS: Final = ("at", "to", "reply", "start_at", "stop_after")


class _StepOptions(TypedDict, total=False):
    values: dict[str, str]
    outputs: dict[str, str]
    verbose: bool
    at: str
    to: str
    reply: str
    start_at: str
    stop_after: str


def _error(code: int, message: str) -> JSONResponse:
    # Same wire shape as the core calibration handlers' `_err` — a
    # deliberate copy, not an import: the studio is an independent
    # process and must not couple to the core server package.
    return JSONResponse({"status": "error", "message": message}, status_code=code)


def _refused(e: Exception) -> JSONResponse:
    """The ONE exception → HTTP mapping; anything unrecognized
    re-raises (a bug, not a refusal)."""
    if isinstance(e, ValueError):  # SpecError and MacroError are ValueErrors
        return _error(400, str(e))
    if isinstance(e, ConnectionError):
        return _error(502, f"{e}. {START_HINT}")
    if isinstance(e, RuntimeError):
        return _error(500, str(e))
    raise e


async def _json_body(request: Request) -> dict[str, object]:
    # Local on purpose (not `core.bridge.handler.json_or_none`): the
    # studio process must not import the core server's modules.
    try:
        body = load_json(await request.body())
    except (ValueError, RecursionError):
        raise ValueError("body must be JSON") from None
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON mapping")
    return body


def _ref(body: Mapping[str, object]) -> tuple[str, str]:
    ref = body.get("ref")
    if not isinstance(ref, str):
        raise ValueError("`ref` is <app>/<playbook>")
    return split_ref(ref)


def _str_field(body: Mapping[str, object], key: str) -> str:
    """An optional string field; absent or null reads as ""."""
    value = body.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"`{key}` is a string")
    return value


def _str_map(value: object, what: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ValueError(f"`{what}` is a mapping of strings")
    return dict(value)


type _Driver = Callable[
    [McpCaller, Emit, Emit, Observe], Awaitable[Mapping[str, object]]
]


class Job:
    """One driver run in flight (or the last one) — a stepped playbook
    node or a macro's gesture range — and what it produced: the
    progress lines, the latest real phone view, and the driver's result
    or the error it raised. The page polls `snapshot`; a `since` older
    than `seq` gets the view again."""

    def __init__(self) -> None:
        self.kind: str | None = None
        self.ref: str | None = None
        self.task: asyncio.Task[None] | None = None
        self.lines: list[str] = []
        # Every model round-trip of a stepped node (`exchange.exchanges`
        # records): what went to the provider and what came back.
        self.exchanges: list[Mapping[str, object]] = []
        self.result: Mapping[str, object] | None = None
        self.error: str | None = None
        self.view: dict[str, object] | None = None
        self.seq = 0

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def start(self, session: Session, kind: str, ref: str, driver: _Driver) -> None:
        """Run `driver(client, emit, emit_warn, observe) -> dict` on the
        session's lent client, in the background."""
        self.kind = kind
        self.ref = ref
        self.lines = []
        self.exchanges = []
        # Keep sequence numbers increasing across jobs and discard the previous frame.
        self.view = None
        self.result = None
        self.error = None
        self.task = asyncio.create_task(self._run(session, driver))

    async def _run(self, session: Session, driver: _Driver) -> None:
        async def lent(client: McpCaller) -> Mapping[str, object]:
            return await driver(
                client,
                self.lines.append,
                lambda line: self.lines.append(f"! {line}"),
                self.observe,
            )

        try:
            self.result = await session.drive(lent)
        except asyncio.CancelledError:
            self.error = f"{self.kind} cancelled"
            raise
        except ConnectionError as e:
            self.error = f"{e}. {START_HINT}"
        except (SpecError, MacroError, RuntimeError, ValueError) as e:
            self.error = str(e)
        except Exception as e:  # the page must learn of a bug, not hang
            log.exception("studio job crashed")
            self.error = f"{self.kind} crashed: {e}"

    def observe(self, call: ToolCall, blocks: Sequence[Mapping[str, object]]) -> None:
        # Only a result that carries a view is worth parsing: the walk
        # reads the listing itself right after.
        if any(b.get("type") == "image" for b in blocks):
            self.view = {**view_reply(blocks), "tool": call.name}
            self.seq += 1

    def snapshot(
        self, since: int, lines_from: int = 0, exchanges_from: int = 0
    ) -> dict[str, object]:
        """The job as the page polls it: the lines and exchanges past
        the counts it already holds, and the view when newer than
        `since`."""
        out: dict[str, object] = {
            "kind": self.kind,
            "ref": self.ref,
            "running": self.running,
            "lines": self.lines[lines_from:],
            "exchanges": self.exchanges[exchanges_from:],
            "result": self.result,
            "error": self.error,
            "seq": self.seq,
        }
        if since < self.seq and self.view is not None:
            out["view"] = self.view
        return out


def _busy_response(job: Job, session: Session) -> JSONResponse | None:
    """An accepted job owns the rig even before its task takes the session lock."""
    if job.running:
        return _error(409, STEPPING_MSG)
    if session.busy:
        return _error(409, BUSY_MSG)
    return None


def _launch(
    job: Job, session: Session, kind: str, ref: str, driver: _Driver
) -> JSONResponse:
    if busy := _busy_response(job, session):
        return busy
    job.start(session, kind, ref, driver)
    return JSONResponse({"status": "ok", "ref": ref})


async def handle_page(request: Request) -> HTMLResponse:
    """GET / — the single-file studio app. `no-store` so the browser
    always pulls the latest build after an upgrade (the setup-wizard
    convention)."""
    return HTMLResponse(
        read_text(STATIC_DIR / "studio.html"),
        headers={"Cache-Control": "no-store"},
    )


# The session routes are plain functions: they read files, so Starlette
# runs them in its threadpool and the driver's polls are not held up.


def _not_found(why: str) -> HTMLResponse:
    return HTMLResponse(
        f"<p>{escape(why)}. <a href='/sessions/'>The newest session.</a></p>",
        status_code=404,
    )


def handle_sessions(request: Request) -> Response:
    """GET /sessions/ — the newest recorded session's viewer."""
    rows = recent_sessions(paths.sessions_dir(), 1)
    if not rows:
        return HTMLResponse(
            "<p>No recorded sessions yet — a wake writes one under the "
            "log/sessions directory. <a href='/'>Back to the studio.</a></p>",
            status_code=404,
        )
    return RedirectResponse(f"/sessions/{rows[0]['sid']}/")


def handle_session_page(request: Request) -> Response:
    """GET /sessions/{sid}/ — the viewer over one session dir, with the
    picker of recent sessions; `no-store` like the studio page."""
    ref = request.path_params["sid"]
    try:
        d = resolve_session(paths.sessions_dir(), ref)
    except LookupError as e:
        return _not_found(str(e))
    if d.name != ref:
        # The canonical address, so the page's relative frame paths
        # resolve by exact name rather than a directory scan each.
        return RedirectResponse(f"/sessions/{d.name}/")
    return _session_page(d)


def _session_page(directory: Path, *, selected: bool = False) -> HTMLResponse:
    model = viewer.load(directory, sessions=viewer.recent(paths.sessions_dir()))
    if selected:
        model["review_url"] = REVIEW_PATH
    return HTMLResponse(viewer.render(model), headers={"Cache-Control": "no-store"})


def handle_session_image(request: Request) -> Response:
    """GET /sessions/{sid}/images/{name} — one frame confined to `images/`."""
    try:
        d = resolve_session(paths.sessions_dir(), request.path_params["sid"])
    except LookupError:
        return Response("no such frame", status_code=404)
    return _session_image(d, request.path_params["name"])


def _session_image(directory: Path, name: str) -> Response:
    image = resolve_image(directory, f"images/{name}")
    if image is None:
        return Response("no such frame", status_code=404)
    return FileResponse(
        image,
        media_type=mime_for(image.name),
        headers={"X-Content-Type-Options": "nosniff"},
    )


async def handle_state(request: Request, session: Session) -> JSONResponse:
    """GET /api/state — connection + surface, without dialing out.
    `swipe` carries the stroke ladder the page maps a drag onto, so JS
    never re-spells it."""
    return JSONResponse(
        {
            "status": "ok",
            **session.state(),
            "swipe": {
                "sizes": gesture_vocab.SWIPE_DISTANCES,
                "speeds": list(gesture_vocab.SWIPE_SPEEDS),
            },
        }
    )


async def handle_act(request: Request, session: Session, job: Job) -> JSONResponse:
    """POST /api/act {tool, args} — one published tool, verbatim args.
    Arg validation is the server's job; its error text comes back in
    `message` untouched."""
    try:
        body = await _json_body(request)
        tool = body.get("tool")
        args = body.get("args")
        if args is None:
            args = {}
        if not isinstance(tool, str) or not isinstance(args, dict):
            return _error(400, "`tool` is a string, `args` a mapping")
        if busy := _busy_response(job, session):
            return busy
        view = await session.act(tool, args)
    except Exception as e:
        return _refused(e)
    return JSONResponse({"status": "ok", "tool": tool, **view})


async def handle_playbooks(request: Request) -> JSONResponse:
    """GET /api/playbooks — every pack's playbooks, each with its route
    and its stored position (the panel's whole model)."""
    return JSONResponse({"status": "ok", "packs": stepping.catalog()})


async def handle_step_state(request: Request, job: Job) -> JSONResponse:
    """GET /api/step?since=N — the job's progress; the view rides only
    when newer than `since`."""
    q = request.query_params
    try:
        since, lines, exchanges = (
            int(q.get("since", "0")),
            int(q.get("lines", "0")),
            int(q.get("exchanges", "0")),
        )
    except ValueError:
        return _error(400, "`since`, `lines`, `exchanges` are integers")
    return JSONResponse({"status": "ok", **job.snapshot(since, lines, exchanges)})


async def handle_step(request: Request, session: Session, job: Job) -> JSONResponse:
    """POST /api/step {ref, inputs, outputs, at, to, reply, start_at,
    stop_after, verbose} — start one step (`stepping.step`'s knobs by
    name). Answers at once; poll GET /api/step for progress."""
    try:
        body = await _json_body(request)
        app, name = _ref(body)
        opts: _StepOptions = {
            "values": _str_map(body.get("inputs"), "inputs"),
            "outputs": _str_map(body.get("outputs"), "outputs"),
            "verbose": bool(body.get("verbose")),
        }
        for key in _STEP_STRINGS:
            if value := _str_field(body, key):
                opts[key] = value

        async def driver(
            client: McpCaller, emit: Emit, emit_warn: Emit, observe: Observe
        ) -> dict[str, object]:
            result = await stepping.step(
                app,
                name,
                client,
                emit=emit,
                emit_warn=emit_warn,
                observe=observe,
                on_exchange=job.exchanges.append,
                **opts,
            )
            return result.to_dict()

        return _launch(job, session, KIND_STEP, f"{app}/{name}", driver)
    except Exception as e:
        return _refused(e)


async def handle_macros(request: Request) -> JSONResponse:
    """Return macros and their steps for the Studio catalog, including load errors."""
    return JSONResponse({"status": "ok", "macros": debug_macros.macro_catalog()})


async def handle_macro(request: Request, session: Session, job: Job) -> JSONResponse:
    """Start a macro rehearsal and return immediately. Poll GET /api/step for results.

    The selected steps run on the phone with macro guards and no playbook page checks.
    """
    try:
        body = await _json_body(request)
        name = _str_field(body, "name")
        if not name:
            raise ValueError("`name` is a macro name")
        values = _str_map(body.get("inputs"), "inputs")
        start_at = _str_field(body, "start_at")
        stop_after = _str_field(body, "stop_after")
        spec = debug_macros.find_macro(name)

        async def driver(
            client: McpCaller, emit: Emit, emit_warn: Emit, observe: Observe
        ) -> Mapping[str, object]:
            return await debug_macros.run_macro(
                spec,
                values,
                client,
                emit=emit,
                observe=observe,
                caller="studio",
                record_as=name,
                start_at=start_at,
                stop_after=stop_after,
            )

        return _launch(job, session, KIND_MACRO, name, driver)
    except Exception as e:
        return _refused(e)


async def handle_step_reset(request: Request, job: Job) -> JSONResponse:
    """POST /api/step/reset {ref} — forget the stored position."""
    try:
        app, name = _ref(await _json_body(request))
        if job.running:
            return _error(409, STEPPING_MSG)
        message = stepping.reset(app, name)
    except Exception as e:
        return _refused(e)
    return JSONResponse({"status": "ok", "message": message})


def build_app(session: Session, *, review_dir: Path | None = None) -> Starlette:
    """Serve the driver and, optionally, one explicitly selected recording."""
    job = Job()
    review_routes = []
    if review_dir is not None:
        selected_dir = review_dir.resolve()

        def review_page(request: Request) -> Response:
            return _session_page(selected_dir, selected=True)

        def review_image(request: Request) -> Response:
            return _session_image(selected_dir, request.path_params["name"])

        # Bind exactly this directory, without exposing its siblings or
        # changing how ordinary /sessions/ names are resolved.
        review_routes = [
            Route(REVIEW_PATH, review_page),
            Route(f"{REVIEW_PATH}images/{{name}}", review_image),
        ]

    def bind[*Deps](
        handler: Callable[[Request, *Deps], Awaitable[Response]], *deps: *Deps
    ) -> Callable[[Request], Awaitable[Response]]:
        async def route(request: Request) -> Response:
            return await handler(request, *deps)

        return route

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            try:
                if job.task is not None and not job.task.done():
                    job.task.cancel()
                    await asyncio.gather(job.task, return_exceptions=True)
            finally:
                await session.close()

    return Starlette(
        middleware=[Middleware(ControlGate)],
        routes=[
            *review_routes,
            Route("/", handle_page),
            Route("/sessions/", handle_sessions),
            Route("/sessions/{sid}/", handle_session_page),
            Route("/sessions/{sid}/images/{name}", handle_session_image),
            Route("/api/state", bind(handle_state, session)),
            Route("/api/act", bind(handle_act, session, job), methods=["POST"]),
            Route("/api/playbooks", handle_playbooks),
            Route("/api/step", bind(handle_step_state, job)),
            Route("/api/step", bind(handle_step, session, job), methods=["POST"]),
            Route("/api/step/reset", bind(handle_step_reset, job), methods=["POST"]),
            Route("/api/macros", handle_macros),
            Route("/api/macro", bind(handle_macro, session, job), methods=["POST"]),
        ],
        lifespan=lifespan,
    )
