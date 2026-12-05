from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response

from ..auth import Principal
from ..config import Config
from ..deps import json_body, principal
from . import bundle as bdl
from .model import Run
from .service import RunService
from .validation import BundleRequest, BundleSampling, CreateRun, ExtendRun, ListQuery, LogsQuery, UpdateRun

def _without_none(values: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}


def _status_view(run: Run) -> dict[str, Any]:
    ex = run['execution']
    return _without_none(
        {
            'id': run['id'],
            'state': ex['state'],
            'message': ex.get('message'),
            'lastError': ex.get('lastError'),
            'statusUncertain': ex.get('statusUncertain', False),
            'skyJobId': ex.get('skyJobId'),
            'skyJobName': ex.get('skyJobName'),
            'skyStatus': ex.get('skyStatus'),
            'submittedAt': ex.get('submittedAt'),
            'startedAt': ex.get('startedAt'),
            'finishedAt': ex.get('finishedAt'),
            'lastCheckedAt': ex.get('lastCheckedAt'),
            'stopRequestedAt': ex.get('stopRequestedAt'),
            'abortRequestedAt': ex.get('abortRequestedAt'),
            'cancellation': ex.get('cancellation'),
        }
    )


def run_router(service: RunService, config: Config) -> APIRouter:
    router = APIRouter(prefix='/api/runs')
    context = {'max_config_bytes': config.max_inline_config_bytes}
    # Every endpoint authenticates the caller.
    Caller = Depends(principal)

    @router.post('')
    async def create_run(request: Request, caller: Principal = Caller):
        inputs = CreateRun.model_validate(await json_body(request), context=context)
        run = await service.create(caller, inputs.document())
        return JSONResponse(run, status_code=201, headers={'location': f'/api/runs/{run["id"]}'})

    @router.get('')
    async def list_runs(request: Request, caller: Principal = Caller):
        q = ListQuery.model_validate(dict(request.query_params))
        runs, total = service.list(caller, q.limit, q.offset, mine=q.mine == 'true')
        return {'runs': runs, 'total': total, 'limit': q.limit, 'offset': q.offset}

    @router.get('/{id}')
    async def get_run(id: str, caller: Principal = Caller):
        return service.get(caller, id)

    @router.patch('/{id}')
    async def update_run(id: str, request: Request, caller: Principal = Caller):
        patch = UpdateRun.model_validate(await json_body(request), context=context)
        return await service.update(caller, id, patch.document())

    @router.delete('/{id}')
    async def delete_run(id: str, caller: Principal = Caller):
        service.delete(caller, id)
        return Response(status_code=204)

    @router.post('/{id}/start')
    async def start_run(id: str, caller: Principal = Caller):
        return JSONResponse(_status_view(await service.start(caller, id)), status_code=202)

    @router.post('/{id}/stop')
    async def stop_run(id: str, caller: Principal = Caller):
        return JSONResponse(_status_view(await service.stop(caller, id)), status_code=202)

    @router.post('/{id}/abort')
    async def abort_run(id: str, caller: Principal = Caller):
        return JSONResponse(_status_view(service.abort(caller, id)), status_code=202)

    @router.get('/{id}/status')
    async def run_status(id: str, caller: Principal = Caller):
        return _status_view(await service.status(caller, id))

    @router.get('/{id}/logs')
    async def run_logs(id: str, request: Request, caller: Principal = Caller):
        tail = LogsQuery.model_validate(dict(request.query_params)).tail
        job_id, logs = await service.logs(caller, id, tail)
        return {'id': id, 'skyJobId': job_id, 'tail': tail, 'logs': logs}

    @router.post('/{id}/collect')
    async def collect_results(id: str, caller: Principal = Caller):
        listing = service.collect(caller, id)['resultsListing']
        body = _without_none({'id': id, 'collecting': listing['collecting'], 'collectedAt': listing.get('collectedAt')})
        return JSONResponse(body, status_code=202)

    @router.get('/{id}/checkpoints')
    async def run_checkpoints(id: str, caller: Principal = Caller):
        return await service.checkpoints(caller, id)

    @router.get('/{id}/bundles')
    async def run_bundles(id: str, caller: Principal = Caller):
        return service.bundles(caller, id)

    @router.get('/{id}/bundles/choices')
    async def run_bundle_choices(id: str, request: Request, caller: Principal = Caller):
        q = BundleSampling.model_validate(dict(request.query_params))
        return await service.bundle_choices(caller, id, bdl.Sampling(**q.model_dump()))

    @router.post('/{id}/bundles')
    async def create_bundle(id: str, request: Request, caller: Principal = Caller):
        q = BundleRequest.model_validate(await json_body(request, {}))
        return JSONResponse(await service.create_bundle(caller, id, **q.model_dump()), status_code=202)

    @router.get('/{id}/clade')
    async def run_clade(id: str, caller: Principal = Caller):
        return service.clade(caller, id)

    @router.post('/{id}/extend')
    async def extend_run(id: str, request: Request, caller: Principal = Caller):
        inputs = ExtendRun.model_validate(await json_body(request), context=context)
        run = await service.extend(caller, id, inputs.model_dump(exclude_none=True))
        return JSONResponse(run, status_code=201, headers={'location': f'/api/runs/{run["id"]}'})

    @router.get('/{id}/results')
    async def run_results(id: str, caller: Principal = Caller):
        return _without_none(service.results(caller, id))

    return router
