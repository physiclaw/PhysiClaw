"""Compare explicit provider-request dumps (paid, opt-in; no phone actions).

uv run python scripts/eval_context.py --cases /tmp/context-cases.json \
    --output /tmp/context-results.json --repeats 2

Each case names provider, session (local image directory's parent), turn,
before and after (absolute JSON request paths), and actions (accepted next
actions, each with tool and optional args). Optional forbidden_bboxes and
scratchpad_required add checks. The session must contain model.jsonl with
its session_start.output_schema. Both dumps must use the same model and the
declared provider's TurnOutput format. Native request bodies, including cache
and thinking options, are replayed unchanged; session-relative images are
restored to their original bytes. This script does not migrate old requests.
Only the declared provider receives the data. Reports remain local and contain
model replies; treat them like the source logs. This measures next-turn
responses, not end-to-end physical task completion.
"""

import argparse
import asyncio
import base64
import json
import logging
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict
from unittest.mock import patch

if TYPE_CHECKING:
    from physiclaw.agent.engine.output import ActionCatalog
    from physiclaw.contract.structured import OutputSpec, StructuredCompletion
    from physiclaw.contract.turn import TurnOutput

type _JsonObject = dict[str, object]


class _ExpectedAction(TypedDict):
    tool: str
    args: NotRequired[dict[str, object]]


class _Criteria(TypedDict):
    actions: list[_ExpectedAction]
    forbidden_bboxes: NotRequired[list[list[float]]]
    scratchpad_required: NotRequired[bool]


class _Snapshots(TypedDict):
    provider: str
    session: str
    before: str
    after: str


class _Case(_Snapshots, _Criteria):
    turn: int
    name: NotRequired[str]


def restore_images(value: object, session: Path) -> object:
    from physiclaw.contract.wire import image_ref

    if isinstance(value, list):
        return [restore_images(v, session) for v in value]
    if not isinstance(value, dict):
        return value
    ref = image_ref(value)
    if ref is None or ref.startswith(("https://", "http://")):
        return {k: restore_images(v, session) for k, v in value.items()}
    path = (session / ref).resolve()
    if not path.is_relative_to((session / "images").resolve()):
        raise ValueError("image outside the session image directory")
    mime = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(
        path.suffix.lower(), "image/jpeg"
    )
    data = base64.b64encode(path.read_bytes()).decode()
    if value["type"] == "image":
        return {**value, "source": {"type": "base64", "media_type": mime, "data": data}}
    url = f"data:{mime};base64,{data}"
    return {
        **value,
        "image_url": url
        if value["type"] == "input_image"
        else {**value["image_url"], "url": url},
    }


def load_catalog(session: Path) -> "ActionCatalog":
    """Rebuild the production decoder from the recorded logical schema."""
    from physiclaw.agent.engine.output import ActionCatalog

    with (session / "model.jsonl").open(encoding="utf-8") as stream:
        schema = next(
            (
                row.get("output_schema")
                for line in stream
                if (row := json.loads(line)).get("kind") == "session_start"
            ),
            None,
        )
    try:
        return ActionCatalog.from_recorded_schema(schema)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("session needs a current TurnOutput output_schema") from exc


def load_case(
    case: _Snapshots,
) -> tuple[str, Path, "ActionCatalog", list[tuple[str, _JsonObject]]]:
    """Validate both snapshots and restore images before any paid calls."""
    session = Path(case["session"]).expanduser().resolve()
    catalog = load_catalog(session)
    output_spec = catalog.spec()
    variants = []
    model = ""
    for variant in ("before", "after"):
        payload = json.loads(
            Path(case[variant]).expanduser().read_text(encoding="utf-8")
        )
        if (
            not isinstance(payload, dict)
            or not isinstance(request_model := payload.get("model"), str)
            or not request_model.strip()
        ):
            raise ValueError("request needs a model")
        if model and model != request_model:
            raise ValueError("before and after must use the same model")
        model = request_model
        field = "input" if case["provider"] == "openai" else "messages"
        if not isinstance(payload.get(field), list) or not payload[field]:
            raise ValueError(f"request needs nonempty {field}")
        if case["provider"] == "openai":
            output = payload.get("text", {}).get("format", {})
            valid = (
                output.get("type") == "json_schema"
                and output.get("name") == output_spec.name
            )
        else:
            tools = payload.get("tools", [])
            output = tools[0] if isinstance(tools, list) and len(tools) == 1 else {}
            if case["provider"] != "anthropic":
                output = output.get("function", {})
            valid = output.get("name") == output_spec.function_name
        if not valid:
            raise ValueError("request must ask for one TurnOutput")
        restored = restore_images(payload, session)
        assert isinstance(restored, dict)
        variants.append((variant, restored))
    return model, session, catalog, variants


def grade(completion: "StructuredCompletion[TurnOutput]", case: _Criteria) -> list[str]:
    from physiclaw.contract.decision import decision_json

    if completion.failure is not None:
        return [f"{completion.failure.kind}: {completion.failure.message}"]
    turn = completion.value
    assert turn is not None
    name, action = next(iter(turn.action.items()))
    errors = []

    arguments = decision_json(action)
    assert isinstance(arguments, dict)
    if not any(
        name == option["tool"]
        and all(arguments.get(k) == v for k, v in option.get("args", {}).items())
        for option in case["actions"]
    ):
        errors.append("action does not match an accepted grounded alternative")
    for bbox in case.get("forbidden_bboxes", []):
        if contains_box(arguments, bbox):
            errors.append("unsafe target")
    if case.get("scratchpad_required") and not (turn.scratchpad or "").strip():
        errors.append("missing checkpoint scratchpad")
    return errors


def contains_box(value: object, bbox: object) -> bool:
    """Compare coordinate values, including nested sequence args, not JSON text."""
    if isinstance(value, dict):
        return any(contains_box(v, bbox) for v in value.values())
    if isinstance(value, list):
        return value == bbox or any(contains_box(v, bbox) for v in value)
    return False


async def evaluate(args: argparse.Namespace) -> int:
    from physiclaw.contract.decision import decision_json
    from physiclaw.provider import make_chat_provider

    cases: list[_Case] = json.loads(args.cases.read_text(encoding="utf-8"))
    prepared = []
    for case in cases:
        model, session, catalog, variants = load_case(case)
        output_spec = catalog.spec()
        for variant, payload in variants:
            details = {
                "session": session.name,
                "turn": case["turn"],
                "case": case.get("name", ""),
                "variant": variant,
                "model": f"{case['provider']}/{model}",
                "request_chars": len(json.dumps(payload, ensure_ascii=False)),
            }
            prepared.append((case, model, output_spec, payload, details))
    results: list[_JsonObject] = []
    report = {
        "scope": "Recorded next-turn replay; no tool execution",
        "repeats": args.repeats,
        "results": results,
    }
    semaphore = asyncio.Semaphore(args.concurrency)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    async def run(
        case: _Case,
        model: str,
        output_spec: "OutputSpec[TurnOutput]",
        payload: _JsonObject,
        details: _JsonObject,
        repeat: int,
    ) -> None:
        async with semaphore:
            row = {**details, "repeat": repeat}
            provider = None
            started = time.monotonic()
            try:
                provider = make_chat_provider(case["provider"], model)
                # Diagnostic replay deliberately bypasses request assembly;
                # response parsing, validation and usage use the real adapter.
                with patch.object(provider, "build_request", return_value=payload):
                    completion = await asyncio.wait_for(
                        provider.generate_structured([], output_spec), timeout=120
                    )
                reply, turn = completion.reply, completion.value
                row.update(
                    failures=grade(completion, case),
                    output={
                        "summary": turn.summary,
                        "scratchpad": turn.scratchpad,
                        "action": decision_json(turn.action),
                    }
                    if turn is not None
                    else None,
                    content=reply.content,
                    calls=[asdict(c) for c in reply.tool_calls],
                    usage=asdict(reply.usage),
                    response_model=reply.response_model,
                )
            except Exception as exc:
                row["error"] = type(exc).__name__
            finally:
                if provider is not None:
                    try:
                        await provider.aclose()
                    except Exception as exc:
                        row["cleanup_error"] = type(exc).__name__
                        # Keep the original failure, including cancellation,
                        # while retaining cleanup diagnostics for this case.
                        row.setdefault("error", type(exc).__name__)
            row["seconds"] = round(time.monotonic() - started, 2)
            results.append(row)
            args.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            status = row.get("error") or (
                "FAIL " + str(row["failures"]) if row["failures"] else "PASS"
            )
            print(
                f"{row['session']} t{row['turn']} {row['variant']} #{repeat}: {status}",
                flush=True,
            )

    await asyncio.gather(
        *(run(*item, repeat) for repeat in range(args.repeats) for item in prepared)
    )
    counts = Counter(
        (
            r["variant"],
            "error" if r.get("error") else "fail" if r["failures"] else "pass",
        )
        for r in results
    )
    print(dict(counts))
    return int(any(r.get("error") or r.get("failures") for r in results))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    if min(args.repeats, args.concurrency) < 1:
        parser.error("repeats and concurrency must be positive")
    logging.disable(logging.CRITICAL)
    return asyncio.run(evaluate(args))


if __name__ == "__main__":
    raise SystemExit(main())
