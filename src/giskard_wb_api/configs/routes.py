from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response

from ..auth import Principal
from ..config import Config
from ..deps import json_body, principal
from ..runs.validation import ListQuery
from .service import ConfigService
from .validation import CopyConfig, CreateConfig, UpdateConfig


def _summary(config: dict[str, Any]) -> dict[str, Any]:
    """A config without its content, for listings."""
    return {k: v for k, v in config.items() if k != 'value'}


def config_router(service: ConfigService, config: Config) -> APIRouter:
    router = APIRouter(prefix='/api/configs')
    context = {'max_config_bytes': config.max_inline_config_bytes}
    Caller = Depends(principal)

    def created(saved: dict[str, Any]) -> JSONResponse:
        return JSONResponse(saved, status_code=201, headers={'location': f'/api/configs/{saved["id"]}'})

    @router.post('')
    async def create_config(request: Request, caller: Principal = Caller):
        inputs = CreateConfig.model_validate(await json_body(request), context=context)
        return created(service.create(caller, inputs.document()))

    @router.get('')
    async def list_configs(request: Request, caller: Principal = Caller):
        q = ListQuery.model_validate(dict(request.query_params))
        configs, total = service.list(caller, q.limit, q.offset, mine=q.mine == 'true')
        return {'configs': [_summary(c) for c in configs], 'total': total, 'limit': q.limit, 'offset': q.offset}

    @router.get('/{id}')
    async def get_config(id: str, caller: Principal = Caller):
        return service.get(caller, id)

    @router.patch('/{id}')
    async def update_config(id: str, request: Request, caller: Principal = Caller):
        patch = UpdateConfig.model_validate(await json_body(request), context=context)
        return service.update(caller, id, patch.document())

    @router.delete('/{id}')
    async def delete_config(id: str, caller: Principal = Caller):
        service.delete(caller, id)
        return Response(status_code=204)

    @router.post('/{id}/copy')
    async def copy_config(id: str, request: Request, caller: Principal = Caller):
        body = CopyConfig.model_validate(await json_body(request, empty={}))
        return created(service.copy(caller, id, body.name))

    return router
