"""Request helpers shared by the API routers."""

from __future__ import annotations

import json
from typing import Any

from fastapi import Request

from .auth import Principal
from .errors import ApiError

MAX_BODY_BYTES = 1024 * 1024


async def principal(request: Request) -> Principal:
    return await request.app.state.authenticator.authenticate(request.headers.get('authorization'))


async def json_body(request: Request, empty: Any = ...) -> Any:
    """The parsed JSON body. An empty body returns `empty` when one is given."""
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise ApiError(413, 'payload_too_large', f'Request body exceeds {MAX_BODY_BYTES} bytes')
    if not body.strip() and empty is not ...:
        return empty
    try:
        return json.loads(body)
    except ValueError:
        raise ApiError(400, 'invalid_request', 'Request body must be valid JSON') from None
