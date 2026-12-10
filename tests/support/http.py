"""Starlette request and response helpers for HTTP handler tests."""

import json
from typing import Any
from urllib.parse import urlencode

from starlette.requests import Request
from starlette.responses import Response
from starlette.types import Message


def fake_request(
    json_obj: object = None,
    *,
    body_bytes: bytes | None = None,
    path_params: dict[str, str] | None = None,
    query_params: dict[str, str] | None = None,
) -> Request:
    if body_bytes is None:
        body_bytes = b"" if json_obj is None else json.dumps(json_obj).encode()

    async def receive() -> Message:
        return {"type": "http.request", "body": body_bytes}

    return Request(
        {
            "type": "http",
            "path_params": path_params or {},
            "query_string": urlencode(query_params or {}).encode(),
        },
        receive,
    )


def read_json(response: Response) -> dict[str, Any]:
    body = json.loads(bytes(response.body))
    assert isinstance(body, dict)
    return body
