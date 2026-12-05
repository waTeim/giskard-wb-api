"""`GET /api/options`: what the server is configured to accept, for the UI's
dropdowns (GPU types and counts, stores, approved source locations, the
results destinations and request limits). `GET /api/browse` lists what is in
one of the source locations. Built once from the config file; it
never includes endpoints or credentials.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from .auth import Principal
from .config import Config, StorageLocation
from .deps import principal
from .errors import ApiError
from .runs.validation import DEFAULT_ENTRYPOINT, MAX_ASSETS, MAX_CONFIGS, Prefix
from .storage import ObjectStorage
from .timeutil import iso

log = logging.getLogger(__name__)

Kind = Literal['trainer', 'dataset', 'config', 'staging']


class BrowseQuery(BaseModel):
    model_config = ConfigDict(extra='forbid')

    kind: Kind
    # A location `id` from the options of that kind.
    location: Annotated[str, Field(min_length=1, max_length=1100)]
    # Folder below the location's prefix: '' (its top) or ending in '/'.
    path: Prefix = ''
    limit: int = Field(200, ge=1, le=1000)
    cursor: Annotated[str, Field(min_length=1, max_length=4096)] | None = None


def _location(loc: StorageLocation) -> dict[str, Any]:
    view = {
        'id': loc.id,
        'label': loc.label or loc.id,
        'store': loc.store,
        'bucket': loc.bucket,
        'prefix': loc.prefix,
    }
    if loc.description:
        view['description'] = loc.description
    return view


def build_options(config: Config) -> dict[str, Any]:
    return {
        'gpus': [{'type': g.type, 'label': g.label or g.type, 'counts': list(g.counts)} for g in config.gpus],
        'stores': [
            {'name': s.name, 'label': s.label or s.name, 'default': s.name == config.default_store}
            for s in config.stores.values()
        ],
        'trainerLocations': [_location(loc) for loc in config.allowed_trainer_locations],
        'datasetLocations': [_location(loc) for loc in config.allowed_dataset_locations],
        'configLocations': [_location(loc) for loc in config.allowed_config_locations],
        # Where runs may write outputs (<prefix><run id>/outputs/); a run picks one with
        # `destination: <id>`, else the default is used.
        'resultsLocations': [
            {**_location(loc), 'default': loc == config.results} for loc in config.results_locations
        ],
        # Where imports are staged from (docs/imports.md); empty when imports are disabled.
        'stagingLocations': [_location(loc) for loc in config.staging_locations],
        # Where model bundles are stored (docs/model_bundles.md); a bundle request picks one
        # with `location: <id>`, else the default is used. Empty when bundles are disabled.
        'bundleLocations': [
            {**_location(loc), 'default': i == 0} for i, loc in enumerate(config.bundle_locations)
        ],
        'limits': {
            'maxRuntimeMinutes': config.max_runtime_minutes,
            'maxInlineConfigBytes': config.max_inline_config_bytes,
            'maxConfigs': MAX_CONFIGS,
            'maxAssets': MAX_ASSETS,
        },
        'defaults': {'entrypoint': DEFAULT_ENTRYPOINT},
    }


def _locations(config: Config, kind: Kind) -> tuple[StorageLocation, ...]:
    return {
        'trainer': config.allowed_trainer_locations,
        'dataset': config.allowed_dataset_locations,
        'config': config.allowed_config_locations,
        'staging': config.staging_locations,
    }[kind]


def options_router(config: Config, storage: ObjectStorage) -> APIRouter:
    router = APIRouter(prefix='/api')
    options = build_options(config)
    Caller = Depends(principal)

    @router.get('/options')
    async def get_options(caller: Principal = Caller):
        return options

    @router.get('/browse')
    async def browse(request: Request, caller: Principal = Caller):
        """One folder level of an approved source location, for picking a key or prefix."""
        q = BrowseQuery.model_validate(dict(request.query_params))
        loc = next((loc for loc in _locations(config, q.kind) if loc.id == q.location), None)
        if not loc:
            raise ApiError(404, 'not_found', f'No {q.kind} location {q.location}')
        prefix = loc.prefix + q.path
        if len(prefix) > 1024:
            raise ApiError(400, 'invalid_request', 'path is too long')
        try:
            listing = await storage.list_dir(loc.store, loc.bucket, prefix, q.limit, q.cursor)
        except Exception:
            log.exception('browse failed for %s', loc.id)
            raise ApiError(502, 'storage_unavailable', 'Could not list the location in storage') from None
        body: dict[str, Any] = {
            'kind': q.kind,
            'location': loc.id,
            'store': loc.store,
            'bucket': loc.bucket,
            'path': q.path,
            'prefix': prefix,
            # `prefix` is ready to use as a dataset prefix; `path` to browse into it.
            'folders': [
                {'name': f[len(prefix) :].rstrip('/'), 'path': f[len(loc.prefix) :], 'prefix': f}
                for f in listing.folders
                if f.startswith(prefix)
            ],
            # `key` is ready to use as an object reference (trainer, dataset or config object, asset).
            'objects': [
                {
                    'name': o.key[len(prefix) :],
                    'key': o.key,
                    'size': o.size,
                    **({'lastModified': iso(o.last_modified)} if o.last_modified else {}),
                }
                for o in listing.objects
                if o.key.startswith(prefix)
            ],
        }
        if listing.cursor:
            body['nextCursor'] = listing.cursor
        return body

    return router
