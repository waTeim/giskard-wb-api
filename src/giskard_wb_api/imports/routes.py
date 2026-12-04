from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response

from ..auth import Principal
from ..config import Config
from ..deps import json_body, principal
from ..runs.validation import ListQuery
from .service import ImportService
from .validation import CreateImport


def import_router(service: ImportService, config: Config) -> APIRouter:
    router = APIRouter(prefix='/api/imports')
    context = {'max_config_bytes': config.max_inline_config_bytes}
    Caller = Depends(principal)

    @router.post('')
    async def create_import(request: Request, caller: Principal = Caller):
        body = CreateImport.model_validate(await json_body(request), context=context)
        item = await service.create(caller, body.document())
        return JSONResponse(item, status_code=201, headers={'location': f'/api/imports/{item["id"]}'})

    @router.get('')
    async def list_imports(request: Request, caller: Principal = Caller):
        q = ListQuery.model_validate(dict(request.query_params))
        items, total = service.list(caller, q.limit, q.offset)
        return {'imports': items, 'total': total, 'limit': q.limit, 'offset': q.offset}

    @router.get('/{id}')
    async def get_import(id: str, caller: Principal = Caller):
        return service.get(caller, id)

    @router.post('/{id}/check')
    async def check_import(id: str, caller: Principal = Caller):
        return JSONResponse(service.check(caller, id), status_code=202)

    @router.post('/{id}/commit')
    async def commit_import(id: str, caller: Principal = Caller):
        return JSONResponse(service.commit(caller, id), status_code=202)

    @router.delete('/{id}')
    async def delete_import(id: str, caller: Principal = Caller):
        service.delete(caller, id)
        return Response(status_code=204)

    return router
