"""Imports: moving a locally built dataset or run from the staging location into place
(see docs/imports.md).

An import is created, then checked (a background task, no hashing except where a staged
file has the same path as a parent run's file), then committed: every file is streamed
from staging to its destination with its SHA-256 computed on the way, and the inventory,
provenance and run record are written last. The staged objects are left for the
operator to delete. The trainer is not involved; it does no remote I/O here.
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import logging
import math
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from ..auth import Principal
from ..config import Config
from ..errors import ApiError, not_found
from ..runs import extension as ext
from ..runs import workspace as ws
from ..runs.model import TERMINAL_STATES
from ..runs.service import RunService
from ..storage import FileRecord, ObjectStorage
from ..timeutil import now
from .store import Import, ImportStore

log = logging.getLogger(__name__)

MANIFEST = ws.MANIFEST
ENVIRONMENT = 'environment.json'
# Paths of a base dataset; a run import may carry them, but never transfers them.
_RESERVED = {MANIFEST, 'vroot.h5', 'meta.json', 'source', 'context_cache'}
# Most staged objects one import may hold.
MAX_STAGED = 100_000
MAX_JSON_BYTES = 64 * 1024 * 1024
# Written by macOS Finder; never part of a workspace.
_IGNORED = ('.DS_Store', '._*')
# The trainer's temporary writes (artifact_workspace._incomplete_reason).
_TEMPORARY_RE = re.compile(r'\.tmp(?:\.\d+(?:\.npy|\.npz)?)?$')
_PATH_RE = re.compile(r'^(?!/)(?!.*//)(?!(?:.*/)?\.{1,2}(?:/|$))[^\x00-\x1f\x7f\\]+$')
_LOCAL_PATH_RE = re.compile(r'^(/Users/|/home/|/private/|/Volumes/|/tmp/|~/|[A-Za-z]:\\)')
_SHA_RE = re.compile(r'^[0-9a-f]{64}$')
_SUMMARY_GLOB = 'branches/*brancher_summary.json'
_RESOLVED_GLOB = 'runs/*/branch/resolved_jepa_config.json'


class _Rejected(Exception):
    """A check problem that ends the check early."""


def _ignored(path: str) -> bool:
    name = path.rsplit('/', 1)[-1]
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in _IGNORED)


def _reserved(path: str) -> bool:
    return path.split('/', 1)[0] in _RESERVED


def _local_paths(value: Any, where: str = '') -> list[str]:
    """Keys of string values in a JSON document that look like local absolute paths."""
    if isinstance(value, dict):
        return [hit for k, v in value.items() for hit in _local_paths(v, f'{where}.{k}' if where else str(k))]
    if isinstance(value, list):
        return [hit for i, v in enumerate(value) for hit in _local_paths(v, f'{where}[{i}]')]
    return [f'{where} = {value}'] if isinstance(value, str) and _LOCAL_PATH_RE.search(value) else []


def _summary_lineage(path: str, summary: dict[str, Any]) -> dict[str, Any]:
    """A provenance `lineages` entry, as the trainer derives it from a brancher summary."""
    val_align = (summary.get('training_metrics') or {}).get('val_alignment_loss')
    return {
        'label': (summary.get('resolved_jepa_config') or {}).get('artifact_label'),
        'summary': path,
        'freezeEpoch': (summary.get('artifact_manifest') or {}).get('freeze_trigger_epoch'),
        'val_align': val_align if isinstance(val_align, (int, float)) and math.isfinite(val_align) else None,
        'taxonomyLineageStatus': (summary.get('taxonomy_lineage') or {}).get('status'),
    }


def _environment(text: str | None) -> dict[str, Any]:
    if text is None:
        raise _Rejected(
            f'{ENVIRONMENT} is missing: stage the one the trainer wrote next to the workspace '
            '(its torch, numpy and device versions anchor the clade)'
        )
    try:
        env = json.loads(text)
    except ValueError:
        raise _Rejected(f'{ENVIRONMENT} is not valid JSON') from None
    if not isinstance(env, dict) or not all(isinstance(env.get(k), str) for k in ('torch', 'numpy')):
        raise _Rejected(f'{ENVIRONMENT} must be an object with torch and numpy versions')
    return env


def _inventory(text: str | None, where: str) -> dict[str, Any]:
    if text is None:
        raise _Rejected(f'{where} has no {MANIFEST}')
    try:
        inv = json.loads(text)
    except ValueError:
        raise _Rejected(f'{where}{MANIFEST} is not valid JSON') from None
    files = inv.get('files') if isinstance(inv, dict) else None
    if inv.get('version') != 1 or not isinstance(inv.get('dataset_fingerprint'), str) or not isinstance(files, dict):
        raise _Rejected(f'{where}{MANIFEST} is not a sealed, fingerprinted inventory')
    for path, item in files.items():
        if (
            not _PATH_RE.search(path)
            or not isinstance(item, dict)
            or type(item.get('size')) is not int
            or not _SHA_RE.search(str(item.get('sha256')))
        ):
            raise _Rejected(f'{where}{MANIFEST}: invalid entry {path}')
    _archive_index(inv, where)
    return inv


def _archive_index(inv: dict[str, Any], where: str) -> dict[str, str]:
    """The inventory's `archiveMembers` (path -> archive), after checking the archive index
    giskard_trainer 0.9.0 writes: `files[archive].members[path]` = {size, sha256, offset}."""
    files = inv['files']
    for archive, item in files.items():
        members = item.get('members')
        if members is None:
            continue
        if not isinstance(members, dict) or not members:
            raise _Rejected(f'{where}{MANIFEST}: archive {archive} has no members')
        for path, member in members.items():
            if (
                not _PATH_RE.search(path)
                or not isinstance(member, dict)
                or type(member.get('size')) is not int
                or type(member.get('offset')) is not int
                or not _SHA_RE.search(str(member.get('sha256')))
            ):
                raise _Rejected(f'{where}{MANIFEST}: archive {archive} has an invalid member {path}')
    active = inv.get('archiveMembers', {})
    if not isinstance(active, dict):
        raise _Rejected(f'{where}{MANIFEST}: archiveMembers is not an object')
    for path, archive in active.items():
        if path in files or path not in ((files.get(archive) or {}).get('members') or {}):
            raise _Rejected(f'{where}{MANIFEST}: archiveMembers names {path} in {archive}, which does not hold it')
    return active


def _entry(item: dict[str, Any]) -> dict[str, Any]:
    """An inventory entry: size and SHA-256, and an archive's member index."""
    return {k: item[k] for k in ('size', 'sha256', 'members') if k in item}


class ImportService:
    def __init__(self, config: Config, store: ImportStore, storage: ObjectStorage, runs: RunService):
        self._config = config
        self._store = store
        self._storage = storage
        self._runs = runs
        self._in_flight: dict[str, asyncio.Task[None]] = {}
        # Bytes copied of the file being transferred, per import.
        self._live: dict[str, int] = {}

    # ------------------------------------------------------------------ access

    def view(self, item: Import) -> Import:
        out = {k: v for k, v in item.items() if k not in ('plan', 'done')}
        if item['state'] == 'transferring' and 'transfer' in out:
            out['transfer'] = {**out['transfer'], 'currentFileBytes': self._live.get(item['id'], 0)}
        return out

    def get(self, principal: Principal, id: str) -> Import:
        item = self._store.get(id)
        if not item:
            raise not_found()
        return self.view(item)

    def list(self, principal: Principal, limit: int, offset: int) -> tuple[list[Import], int]:
        items, total = self._store.list(limit, offset)
        return [self.view(i) for i in items], total

    async def idle(self) -> None:
        while self._in_flight:
            await asyncio.gather(*self._in_flight.values(), return_exceptions=True)

    # ------------------------------------------------------------------ create

    def _staging(self, ref: dict[str, Any]) -> dict[str, str]:
        """The staged folder: under the staging location `ref['location']` names, or else the
        one location matching its store, bucket and prefix (store and bucket may be omitted)."""
        locations = self._config.staging_locations
        if not locations:
            raise ApiError(409, 'imports_disabled', 'No staging location is configured, so imports are disabled')
        matches = [
            loc
            for loc in locations
            if ref.get('location') in (None, loc.id)
            and ref.get('store') in (None, loc.store)
            and ref.get('bucket') in (None, loc.bucket)
            and ref['prefix'].startswith(loc.prefix)
        ]
        if not matches:
            choices = ', '.join(loc.id for loc in locations)
            raise ApiError(422, 'invalid_import', 'Import rejected', [f'staging must be under one of: {choices}'])
        if len({(loc.store, loc.bucket) for loc in matches}) > 1:
            raise ApiError(422, 'invalid_import', 'Import rejected', ['staging matches several staging locations; set location'])
        loc = matches[0]
        return {'store': loc.store, 'bucket': loc.bucket, 'prefix': ref['prefix']}

    async def create(self, principal: Principal, body: dict[str, Any]) -> Import:
        staging = self._staging(body['staging'])
        id = str(uuid.uuid4())
        ts = now()
        owner = {'issuer': principal.issuer, 'subject': principal.subject}
        if principal.name:
            owner['name'] = principal.name
        item: Import = {
            'id': id,
            'kind': body['kind'],
            'name': body['name'],
            'owner': owner,
            'createdAt': ts,
            'updatedAt': ts,
            'staging': staging,
            'state': 'checking',
        }
        if body['kind'] == 'dataset':
            item['destination'] = self._dataset_destination(body.get('destination'))
        else:
            item['run'] = await self._run_spec(body)
        self._store.insert(item)
        self._background(f'check:{id}', lambda: self._check(id))
        return self.view(item)

    def _dataset_destination(self, wanted: str | None) -> dict[str, str]:
        locations = self._config.allowed_dataset_locations
        if wanted is None and len(locations) == 1:
            loc = locations[0]
        else:
            loc = next((l for l in locations if l.id == wanted), None)
        if loc is None:
            choices = ', '.join(l.id for l in locations)
            raise ApiError(422, 'invalid_import', 'Import rejected', [f'destination must be one of: {choices}'])
        return {'store': loc.store, 'bucket': loc.bucket, 'prefix': loc.prefix}

    async def _run_spec(self, body: dict[str, Any]) -> dict[str, Any]:
        """The run the import will create: its definition, checked as for a new run."""
        run_id = str(uuid.uuid4())
        spec: dict[str, Any] = {'id': run_id}
        parent_id = body.get('parentRunId')
        if parent_id:
            parent = self._runs.find(parent_id)
            problems = []
            if not parent:
                problems.append(f'parent run {parent_id} does not exist')
            elif parent['execution']['state'] not in TERMINAL_STATES:
                problems.append(f'parent run {parent_id} has not finished')
            elif (parent.get('workspace') or {}).get('mode') != 'incremental':
                problems.append(f'parent run {parent_id} did not publish incrementally')
            elif (parent.get('publication') or {}).get('state') != 'published':
                problems.append(f'parent run {parent_id} has no complete publication')
            elif body.get('destination') not in (None, parent['results'].get('location')):
                problems.append("a child is written to its parent's results location")
            if problems:
                raise ApiError(422, 'invalid_import', 'Import rejected', problems)
            assert parent is not None
            inputs = {
                'name': body['name'],
                'trainer': body.get('trainer') or json.loads(json.dumps(parent['trainer'])),
                'dataset': json.loads(json.dumps(parent['dataset'])),
                'config': body.get('config') or json.loads(json.dumps(parent['config'])),
                'compute': body.get('compute') or dict(parent['compute']),
                'assets': body['assets'] if body.get('assets') is not None else json.loads(json.dumps(parent.get('assets', []))),
            }
            destination = parent['results'].get('location')
            spec['parentRunId'] = parent_id
            spec['extension'] = {'mode': 'continue', **(body.get('extension') or {}), 'parentRunId': parent_id}
        else:
            inputs = {k: body[k] for k in ('name', 'trainer', 'dataset', 'config', 'compute')}
            inputs['assets'] = body.get('assets') or []
            destination = body.get('destination')
        if destination:
            inputs['destination'] = destination
        await self._runs.validate_inputs(inputs)
        if not ws.supports(inputs['trainer']):
            need = '.'.join(map(str, ws.MIN_VERSION))
            raise ApiError(422, 'invalid_import', 'Import rejected', [f'the trainer must be {ws.TRAINER} {need} or newer'])
        results = self._runs.results_at(destination, run_id)
        if ws.results_root({'id': run_id, 'results': results}) is None:
            raise ApiError(422, 'invalid_import', 'Import rejected', [f"the results location's prefix must end in {ws.RUNS_DIR}"])
        spec.update({k: inputs[k] for k in ('name', 'trainer', 'dataset', 'config', 'compute')})
        if inputs['assets']:
            spec['assets'] = inputs['assets']
        spec['results'] = results
        return spec

    # ------------------------------------------------------------------- check

    def check(self, principal: Principal, id: str) -> Import:
        def start(item: Import) -> Import | None:
            if item['state'] in ('checking', 'transferring', 'completed'):
                raise ApiError(409, 'invalid_state', f'The import is {item["state"]}')
            item['state'] = 'checking'
            return item

        item = self._store.update(id, start)
        if not item:
            raise not_found()
        self._background(f'check:{id}', lambda: self._check(id))
        return self.view(item)

    async def _check(self, id: str) -> None:
        item = self._store.get(id)
        if not item:
            return
        result: dict[str, Any] = {'files': [], 'problems': [], 'warnings': []}
        plan: dict[str, Any] = {}
        try:
            staged = await self._staged(item, result)
            if item['kind'] == 'dataset':
                plan = await self._check_dataset(item, staged, result)
            else:
                plan = await self._check_run(item, staged, result)
        except _Rejected as err:
            result['problems'].append(str(err))
        except Exception as err:
            log.exception('checking import %s failed', id)
            result['problems'].append(f'the check failed: {err}')
        transfer = [f for f in result['files'] if f['action'] == 'transfer']
        result['transfer'] = {'files': len(transfer), 'bytes': sum(f['size'] for f in transfer)}
        result['checkedAt'] = now()

        def record(i: Import) -> Import:
            i['check'] = result
            i['plan'] = plan
            i['state'] = 'rejected' if result['problems'] else 'ready'
            return i

        self._store.update(id, record)

    async def _staged(self, item: Import, result: dict[str, Any]) -> dict[str, int]:
        s = item['staging']
        listing = await self._storage.list(s['store'], s['bucket'], s['prefix'], MAX_STAGED)
        if listing.truncated:
            raise _Rejected(f'more than {MAX_STAGED} objects are staged')
        staged: dict[str, int] = {}
        for o in listing.objects:
            path = o.key[len(s['prefix']) :]
            if not path or path.endswith('/'):
                continue
            if _ignored(path):
                result['files'].append({'path': path, 'size': o.size, 'action': 'ignore', 'reason': 'Finder metadata'})
            elif not _PATH_RE.search(path):
                result['problems'].append(f'{path}: not a valid workspace path')
            elif _TEMPORARY_RE.search(path):
                result['problems'].append(f'{path}: a temporary (unfinished) write')
            else:
                staged[path] = o.size
        if not staged and not result['problems']:
            raise _Rejected(f'nothing is staged under {s["store"]}:{s["bucket"]}/{s["prefix"]}')
        return staged

    async def _text(self, where: tuple[str, str, str]) -> str | None:
        return await self._storage.get_text(*where, MAX_JSON_BYTES)

    def _at(self, item: Import, path: str) -> tuple[str, str, str]:
        s = item['staging']
        return s['store'], s['bucket'], s['prefix'] + path

    async def _check_dataset(self, item: Import, staged: dict[str, int], result: dict[str, Any]) -> dict[str, Any]:
        text = await self._text(self._at(item, MANIFEST)) if MANIFEST in staged else None
        inv = _inventory(text, 'the staged folder ')
        assert text is not None
        digest = hashlib.sha256(text.encode()).hexdigest()
        dest = item['destination']
        prefix = f'{dest["prefix"]}{item["name"]}-{digest[:8]}/'
        result['destination'] = ws.store_id(dest['store'], dest['bucket'], prefix)
        result['fingerprint'] = inv['dataset_fingerprint']
        files = []
        for path, entry in sorted(inv['files'].items()):
            size = staged.get(path)
            if size is None:
                result['problems'].append(f'{path}: listed in {MANIFEST} but not staged')
            elif size != entry['size']:
                result['problems'].append(f'{path}: staged size {size}, {MANIFEST} says {entry["size"]}')
            else:
                result['files'].append({'path': path, 'size': size, 'action': 'transfer'})
                files.append([path, size, entry['sha256']])
        for path in sorted(set(staged) - set(inv['files']) - {MANIFEST}):
            result['problems'].append(f'{path}: staged but not listed in {MANIFEST}')
        result['files'].append({'path': MANIFEST, 'size': staged[MANIFEST], 'action': 'transfer'})
        files.append([MANIFEST, staged[MANIFEST], digest])  # last: it marks the base complete
        if await self._storage.prefix_has_objects(dest['store'], dest['bucket'], prefix):
            result['problems'].append(f'{result["destination"]} already exists')
        return {'destination': {**dest, 'prefix': prefix}, 'files': files}

    async def _check_run(self, item: Import, staged: dict[str, int], result: dict[str, Any]) -> dict[str, Any]:
        spec = item['run']
        results = spec['results']
        store, bucket = results['store'], results['bucket']
        root = ws.results_root({'id': spec['id'], 'results': results})
        assert root is not None
        results_id = ws.store_id(store, bucket, root)
        env = _environment(await self._text(self._at(item, ENVIRONMENT)) if ENVIRONMENT in staged else None)

        if parent_id := spec.get('parentRunId'):
            parent = self._runs.find(parent_id)
            provenance = await self._runs.provenance(parent) if parent else None
            if not provenance:
                raise _Rejected(f'parent run {parent_id} has no provenance.json')
            if provenance.get('results') != results_id:
                raise _Rejected(f"parent run {parent_id} was published to {provenance.get('results')}, not {results_id}")
            inherited = {p: e for p, e in provenance['files'].items() if isinstance(e, dict)}
            active = dict(provenance.get('archiveMembers') or {})
            plan = {
                'fingerprint': provenance['datasetFingerprint'],
                'base': provenance['base'],
                'cache': provenance['cache'],
                'clade': provenance['clade'],
                'parent': parent_id,
                'depth': provenance['depth'] + 1,
                'anchorEnvironment': provenance.get('anchorEnvironment') or provenance.get('environment'),
            }
        else:
            ds = spec['dataset']
            base_id = ws.store_id(ds['store'], ds['bucket'], ds['prefix'])
            inv = _inventory(await self._text((ds['store'], ds['bucket'], ds['prefix'] + MANIFEST)), f'{base_id}/')
            inherited = {p: {**_entry(e), 'from': {'base': base_id}} for p, e in inv['files'].items()}
            active = dict(inv.get('archiveMembers') or {})
            plan = {
                'fingerprint': inv['dataset_fingerprint'],
                'base': base_id,
                'cache': ws.store_id(store, bucket, ws.cache_prefix(root, ds['store'], ds['bucket'], ds['prefix'])),
                'clade': spec['id'],
                'parent': None,
                'depth': 0,
                'anchorEnvironment': env,
            }
        plan.update({'results': results_id, 'environment': env})

        # A run packed by `artifact_workspace pack` (trainer 0.9.0+) is staged with its own
        # inventory: archives with their member index, and every file's SHA-256.
        packed: dict[str, Any] | None = None
        if MANIFEST in staged:
            staged_inv = _inventory(await self._text(self._at(item, MANIFEST)), 'the staged folder ')
            if staged_inv.get('archiveMembers'):
                packed = staged_inv
                if staged_inv['dataset_fingerprint'] != plan['fingerprint']:
                    raise _Rejected(
                        f"the staged {MANIFEST} is for dataset {staged_inv['dataset_fingerprint'][:12]}…, "
                        f"not {plan['fingerprint'][:12]}…"
                    )
                for path in sorted(set(staged_inv['files']) - set(staged)):
                    if not _reserved(path) and path not in inherited:
                        result['problems'].append(f'{path}: listed in the staged {MANIFEST} but not staged')
        listed = packed['files'] if packed else {}

        own: list[list[Any]] = []
        members: dict[str, Any] = {}
        for path, size in sorted(staged.items()):
            entry = inherited.get(path)
            stated = listed.get(path)
            if path == ENVIRONMENT:
                result['files'].append({'path': path, 'size': size, 'action': 'metadata'})
            elif path == MANIFEST:
                result['files'].append({'path': path, 'size': size, 'action': 'ignore', 'reason': 'the import writes its own'})
            elif packed and stated is None and not _reserved(path):
                result['problems'].append(f'{path}: staged but not listed in the staged {MANIFEST}')
            elif stated is not None and stated['size'] != size:
                result['problems'].append(f'{path}: staged size {size}, the staged {MANIFEST} says {stated["size"]}')
            elif _reserved(path):
                if entry is None:
                    result['problems'].append(f'{path}: a dataset file that is not in the base; import the dataset first')
                elif entry['size'] != size:
                    result['problems'].append(f'{path}: differs in size from the base')
                else:
                    result['files'].append({'path': path, 'size': size, 'action': 'skip', 'reason': 'in the base'})
            elif entry is not None and entry['size'] == size:
                # Same path as a parent's file: compare content, since checkpoints of one
                # model all have the same size. A packed inventory states it already.
                sha = stated['sha256'] if stated else (await self._storage.hash_object(*self._at(item, path))).sha256
                if sha == entry['sha256']:
                    result['files'].append({'path': path, 'size': size, 'action': 'skip', 'reason': 'identical to the parent'})
                else:
                    result['files'].append({'path': path, 'size': size, 'action': 'transfer', 'reason': 'changed'})
                    own.append([path, size, sha])
            else:
                result['files'].append({'path': path, 'size': size, 'action': 'transfer'})
                own.append([path, size, stated['sha256'] if stated else None])
            if stated is not None and 'members' in stated and own and own[-1][0] == path:
                members[path] = stated['members']
        if not own:
            raise _Rejected('nothing to transfer: every staged file is already stored')
        if packed:
            # The packed run's archives now hold these paths: they replace any loose copies the
            # parent had, and earlier archives keep only the paths they still hold.
            own_active = {p: a for p, a in packed['archiveMembers'].items() if a in members}
            for path, archive in packed['archiveMembers'].items():
                if archive not in members and active.get(path) != archive:
                    result['problems'].append(f'{path}: in archive {archive}, which is neither staged nor inherited')
            active.update(own_active)
            for path in own_active:
                inherited.pop(path, None)
        plan['inherited'] = inherited
        plan['own'] = own
        plan['members'] = members
        plan['archiveMembers'] = active

        own_paths = {p for p, _, _ in own}

        async def read(path: str, max_bytes: int) -> str | None:
            if path in own_paths:
                return await self._storage.get_text(*self._at(item, path), max_bytes)
            where = ws.resolve({'files': inherited, 'results': results_id}, path)
            return await self._storage.get_text(*where, max_bytes) if where else None

        sizes = ws.logical_files({
            'files': {**inherited, **{p: {'size': s, **({'members': members[p]} if p in members else {})} for p, s, _ in own}},
            'archiveMembers': active,
        })
        lineages = await ext.inspect_files(sizes, read)
        if not lineages:
            result['problems'].append('no resumable training checkpoints were found (branches/*.refresh_checkpoints/)')
        result['lineages'] = [l.view() for l in lineages]

        plan['lineages'] = []
        for path in sorted(own_paths):
            if fnmatch.fnmatchcase(path, _SUMMARY_GLOB):
                try:
                    plan['lineages'].append(_summary_lineage(path, json.loads(await read(path, MAX_JSON_BYTES) or '{}')))
                except ValueError:
                    result['warnings'].append(f'{path}: not valid JSON')
            elif fnmatch.fnmatchcase(path, _RESOLVED_GLOB):
                try:
                    hits = _local_paths(json.loads(await read(path, MAX_JSON_BYTES) or '{}'))
                except ValueError:
                    hits = []
                    result['warnings'].append(f'{path}: not valid JSON')
                if hits:
                    shown = '; '.join(hits[:5]) + ('; …' if len(hits) > 5 else '')
                    result['warnings'].append(f'{path} refers to local paths, which a run on Lambda cannot read: {shown}')
        return plan

    # ------------------------------------------------------------------ commit

    def commit(self, principal: Principal, id: str) -> Import:
        def start(item: Import) -> Import | None:
            if item['state'] not in ('ready', 'failed'):
                raise ApiError(409, 'invalid_state', f'Only a ready (or failed) import can be committed; it is {item["state"]}')
            if item['state'] == 'failed' and 'transfer' not in item:
                raise ApiError(409, 'invalid_state', 'The import failed before its transfer; check it again')
            files = self._plan_files(item)
            item['state'] = 'transferring'
            item['transfer'] = {
                'startedAt': now(),
                'files': len(files),
                'bytes': sum(f[1] for f in files),
                'doneFiles': len(item.get('done', {})),
                'doneBytes': sum(d['size'] for d in item.get('done', {}).values()),
            }
            return item

        item = self._store.update(id, start)
        if not item:
            raise not_found()
        self._background(f'commit:{id}', lambda: self._commit(id))
        return self.view(item)

    @staticmethod
    def _plan_files(item: Import) -> list[list[Any]]:
        return item['plan']['files'] if item['kind'] == 'dataset' else item['plan']['own']

    async def _commit(self, id: str) -> None:
        item = self._store.get(id)
        if not item:
            return
        try:
            await self._recheck_staging(item)
            if item['kind'] == 'dataset':
                dest = item['plan']['destination']
                await self._copy_all(item, lambda path: (dest['store'], dest['bucket'], dest['prefix'] + path))
                outcome = {'dataset': {'store': dest['store'], 'bucket': dest['bucket'], 'prefix': dest['prefix']}}
            else:
                results = item['run']['results']
                done = await self._copy_all(
                    item, lambda path: (results['store'], results['bucket'], f'{results["prefix"]}{ext.DATASET_DIR}{path}')
                )
                outcome = {'runId': await self._publish_run(item, done)}
        except Exception as err:
            log.exception('import %s failed', id)
            message = str(err) or type(err).__name__

            def failed(i: Import) -> Import:
                i['state'] = 'failed'
                i['transfer']['error'] = message
                return i

            self._store.update(id, failed)
            return
        finally:
            self._live.pop(id, None)

        def completed(i: Import) -> Import:
            i['state'] = 'completed'
            i['transfer']['finishedAt'] = now()
            i['transfer'].pop('error', None)
            i['result'] = outcome
            return i

        self._store.update(id, completed)

    async def _recheck_staging(self, item: Import) -> None:
        """Fails the commit if a staged file changed size since the check."""
        s = item['staging']
        listing = await self._storage.list(s['store'], s['bucket'], s['prefix'], MAX_STAGED)
        sizes = {o.key[len(s['prefix']) :]: o.size for o in listing.objects}
        for path, size, _ in self._plan_files(item):
            if path not in item.get('done', {}) and sizes.get(path) != size:
                raise ValueError(f'{path} changed in staging since the check; check the import again')

    async def _copy_all(
        self, item: Import, target: Callable[[str], tuple[str, str, str]]
    ) -> dict[str, dict[str, Any]]:
        id = item['id']
        done: dict[str, dict[str, Any]] = dict(item.get('done', {}))
        for path, size, sha256 in self._plan_files(item):
            if path in done:
                continue
            dst = target(path)
            existing = await self._storage.head(*dst)
            if existing is not None:
                # Left by an interrupted commit, or by someone else: keep it only if identical.
                record = await self._storage.hash_object(*dst)
                expected = sha256 or (await self._storage.hash_object(*self._at(item, path))).sha256
                if record.sha256 != expected:
                    raise ValueError(f'{dst[0]}:{dst[1]}/{dst[2]} already exists with different content')
            else:
                self._live[id] = 0
                record = await self._storage.copy_between(
                    self._at(item, path), dst, sha256, lambda n: self._live.__setitem__(id, n)
                )
            if record.size != size:
                raise ValueError(f'{path}: copied {record.size} bytes, expected {size}')
            done[path] = {'size': record.size, 'sha256': record.sha256}

            def progress(i: Import, path: str = path, record: FileRecord = record) -> Import:
                i.setdefault('done', {})[path] = {'size': record.size, 'sha256': record.sha256}
                i['transfer']['doneFiles'] = len(i['done'])
                i['transfer']['doneBytes'] = sum(d['size'] for d in i['done'].values())
                return i

            self._store.update(id, progress)
        return done

    async def _publish_run(self, item: Import, done: dict[str, dict[str, Any]]) -> str:
        """Writes the run's inventory and provenance.json (last), then its run record."""
        spec, plan = item['run'], item['plan']
        run_id = spec['id']
        results = spec['results']
        members = plan.get('members') or {}
        own = {
            path: {**done[path], **({'members': members[path]} if path in members else {}), 'from': {'run': run_id}}
            for path, _, _ in plan['own']
        }
        files = {**plan['inherited'], **own}
        active = plan.get('archiveMembers') or {}
        inventory: dict[str, Any] = {
            'version': 1,
            'dataset_fingerprint': plan['fingerprint'],
            'files': {p: _entry(e) for p, e in sorted(files.items())},
        }
        if active:
            inventory['archiveMembers'] = dict(sorted(active.items()))
        inherited_bytes = sum(e['size'] for p, e in plan['inherited'].items() if p not in own)
        provenance = {
            'version': 1,
            'runId': run_id,
            'clade': plan['clade'],
            'parent': plan['parent'],
            'depth': plan['depth'],
            'datasetFingerprint': plan['fingerprint'],
            'base': plan['base'],
            'cache': plan['cache'],
            'results': plan['results'],
            'files': dict(sorted(files.items())),
            'environment': plan['environment'],
            'anchorEnvironment': plan['anchorEnvironment'],
            'exitCode': 0,
            'caches': {'source': 'import', 'hit': [], 'built': []},
            'cacheConflicts': [],
            'lineages': plan['lineages'],
            'uploaded': {
                'inherited': {'objects': len(plan['inherited']) - len(set(own) & set(plan['inherited'])), 'bytes': inherited_bytes},
                'runArtifact': {'objects': len(own), 'bytes': sum(e['size'] for e in own.values())},
                'newCache': {'objects': 0, 'bytes': 0},
                'reusedCache': {'objects': 0, 'bytes': 0},
                'unknown': {'objects': 0, 'bytes': 0},
            },
            'imported': {'importId': item['id'], 'staging': ws.store_id(**item['staging']), 'at': now()},
        }
        if active:
            provenance['archiveMembers'] = dict(sorted(active.items()))
        outputs = results['prefix']
        await self._storage.put_object(
            results['store'], results['bucket'], f'{outputs}{ext.DATASET_DIR}{MANIFEST}',
            json.dumps(inventory, indent=2, sort_keys=True) + '\n', 'application/json',
        )
        await self._storage.put_object(
            results['store'], results['bucket'], f'{outputs}{ws.PROVENANCE}',
            json.dumps(provenance, indent=2) + '\n', 'application/json',
        )
        if self._runs.find(run_id):  # a resumed commit
            return run_id
        ts = now()
        run: dict[str, Any] = {
            'id': run_id,
            'name': spec['name'],
            'owner': item['owner'],
            'createdAt': ts,
            'updatedAt': ts,
            'trainer': spec['trainer'],
            'dataset': spec['dataset'],
            'config': spec['config'],
            'compute': spec['compute'],
            **({'assets': spec['assets']} if spec.get('assets') else {}),
            'results': results,
            'execution': {
                'state': 'succeeded',
                'message': f'Imported from {ws.store_id(**item["staging"])}',
                'finishedAt': ts,
            },
            'resultsListing': {'collecting': False, 'objects': [], 'truncated': False},
            'workspace': {
                'mode': 'incremental',
                'base': plan['base'],
                'cache': plan['cache'],
                'results': plan['results'],
                **({'parentRun': plan['parent']} if plan['parent'] else {}),
            },
            'origin': {'kind': 'import', 'importId': item['id']},
        }
        if 'extension' in spec:
            run['extension'] = spec['extension']
        await self._runs.add_imported(run)  # type: ignore[arg-type]
        return run_id

    # ------------------------------------------------------------------ delete

    def delete(self, principal: Principal, id: str) -> None:
        """Forgets the import. Staged objects stay; the operator deletes them."""
        outcome = self._store.delete_if(id, lambda i: i['state'] not in ('checking', 'transferring'))
        if outcome == 'not_found':
            raise not_found()
        if outcome == 'rejected':
            raise ApiError(409, 'invalid_state', 'The import is busy; wait until its check or transfer ends')

    # -------------------------------------------------------------- lifecycle

    def reset_interrupted_work(self) -> None:
        """After a restart: work that was in flight was lost."""
        for item in self._store.in_state('checking'):

            def rejected(i: Import) -> Import:
                i['state'] = 'rejected'
                i['check'] = {'problems': ['the check was interrupted by a server restart; check again'], 'files': [], 'warnings': []}
                return i

            self._store.update(item['id'], rejected)
        for item in self._store.in_state('transferring'):

            def failed(i: Import) -> Import:
                i['state'] = 'failed'
                i['transfer']['error'] = 'interrupted by a server restart; commit again to resume'
                return i

            self._store.update(item['id'], failed)

    def _background(self, key: str, fn: Callable[[], Awaitable[None]]) -> None:
        if key in self._in_flight:
            return

        async def run() -> None:
            try:
                await fn()
            except Exception:
                log.exception('background task %s failed', key)
            finally:
                self._in_flight.pop(key, None)

        self._in_flight[key] = asyncio.create_task(run())
