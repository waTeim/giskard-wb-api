"""Run lifecycle: CRUD, authorization, SkyPilot submission/cancellation, status
reconciliation and result collection from object storage.

Long operations (job submission, cancellation, result listing) run as
background tasks so the HTTP calls return promptly; their outcome is recorded
on the run and visible through `status`. All run state lives in the store, so a
restarted server resumes tracking via `reconcile()`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from ..auth import Principal
from ..configs.store import ConfigStore
from ..config import Config, StorageLocation
from ..errors import ApiError, not_found
from ..skypilot.client import SkyJob, SkyPilotClient
from ..skypilot.task import build_task, job_name, paths_of, run_paths
from ..storage import ObjectStorage
from ..timeutil import from_epoch, iso, now, parse
from . import bundle as bdl
from . import extension as ext
from . import workspace as ws
from .model import ACTIVE_STATES, STARTABLE_STATES, TERMINAL_STATES, UNPLACED_SKY_STATUSES, ObjectRef, Run, RunState, config_entries, is_active
from .store import RunStore
from .validation import MAX_CONFIGS

MAX_RESULT_OBJECTS = 10_000
# Largest provenance.json read back from storage (it lists every file of a workspace).
MAX_EPOCH_METRICS_BYTES = 256 * 1024 * 1024
MAX_PROVENANCE_BYTES = 64 * 1024 * 1024
# A submission with no recorded SkyPilot request after this long is considered lost.
LOST_SUBMISSION_SECONDS = 2 * 60
# On-demand status refreshes are skipped if the last check is newer than this.
STATUS_FRESH_SECONDS = 5

log = logging.getLogger(__name__)


def _within(loc: StorageLocation, store: str | None, bucket: str, key_or_prefix: str) -> bool:
    return (store is None or loc.store == store) and loc.bucket == bucket and key_or_prefix.startswith(loc.prefix)


def _resolve_store(
    what: str, ref: dict[str, Any], key_or_prefix: str, locations: tuple[StorageLocation, ...], problems: list[str]
) -> None:
    """Sets `ref['store']` to the store of the approved location that `ref` falls in.

    A reference without a store may match locations in only one store; otherwise
    the caller has to say which store it means.
    """
    matches = {loc.store for loc in locations if _within(loc, ref.get('store'), ref['bucket'], key_or_prefix)}
    if not matches:
        problems.append(f'{what} is not in an approved storage location')
    elif len(matches) > 1:
        problems.append(f'{what} matches approved locations in several stores ({", ".join(sorted(matches))}); set store')
    else:
        ref['store'] = matches.pop()


def _where(ref: dict[str, Any], key_or_prefix: str) -> str:
    return f'{ref["store"]}:{ref["bucket"]}/{key_or_prefix}'


def _message(err: BaseException) -> str:
    return str(err) or type(err).__name__


def _age_seconds(timestamp: str) -> float:
    return time.time() - parse(timestamp).timestamp()


def _not_extendable(detail: str) -> ApiError:
    return ApiError(422, 'not_extendable', 'The run cannot be extended this way', [detail])


STATUS_CHECK_FAILED = 'Status check failed'


def map_sky_status(run: Run, status: str | None) -> RunState | None:
    """Maps a SkyPilot ManagedJobStatus to a run state, taking requested stop/abort into account."""
    ex = run['execution']
    state: RunState
    match status:
        case 'PENDING' | 'DEPRECATED_SUBMITTED' | 'SUBMITTED' | 'STARTING':
            state = 'queued'
        case 'RUNNING' | 'RECOVERING' | 'WINDING_DOWN':
            state = 'running'
        case 'CANCELLING':
            return 'aborting'
        case 'CANCELLED':
            return 'aborted'
        case 'SUCCEEDED':
            return 'stopped' if ex.get('stopRequestedAt') else 'succeeded'
        case s if s in UNPLACED_SKY_STATUSES and 'startedAt' not in ex:
            return 'aborted' if ex.get('abortRequestedAt') else 'unscheduled'
        case _:
            return 'failed' if status and status.startswith('FAILED') else None
    if ex.get('abortRequestedAt'):
        return 'aborting'
    if ex.get('stopRequestedAt'):
        return 'stopping'
    return state


def _previous_attempts(ex: dict[str, Any]) -> list[dict[str, Any]]:
    """`execution.previousAttempts` with the attempt in `ex` (if it was submitted) appended."""
    attempts = list(ex.get('previousAttempts', []))
    if 'submittedAt' in ex:
        keys = ('skyJobId', 'skyStatus', 'submittedAt', 'finishedAt', 'message')
        attempts.append({k: ex[k] for k in keys if k in ex})
    return attempts


# The server itself, for work it starts on its own (e.g. bundling a newly published model).
_SYSTEM = Principal('giskard-wb-api', 'system', None, ())


def _without_none_values(values: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}


class RunService:
    def __init__(
        self, config: Config, store: RunStore, storage: ObjectStorage, sky: SkyPilotClient, configs: ConfigStore
    ):
        self._config = config
        self._store = store
        self._configs = configs
        self._storage = storage
        self._sky = sky
        # Background work in flight, keyed by `<kind>:<run_id>`, so it is never duplicated.
        self._in_flight: dict[str, asyncio.Task[None]] = {}

    @property
    def storage(self) -> ObjectStorage:
        return self._storage

    def _ref_store(self, ref: dict[str, Any]) -> str:
        """The store of an object reference; runs created before stores existed have none."""
        return ref.get('store') or self._config.default_store

    def _results_store(self, run: Run) -> str:
        return self._ref_store(run['results'])

    async def idle(self) -> None:
        """Returns when all background work started so far has settled (used by tests and shutdown)."""
        while self._in_flight:
            await asyncio.gather(*self._in_flight.values(), return_exceptions=True)

    # ---------------------------------------------------------------- access

    # Every authenticated caller may see and control every run (there are no
    # roles); the owner is recorded for display and for `mine=true`.

    def get(self, principal: Principal, id: str) -> Run:
        run = self._store.get(id)
        if not run:
            raise not_found()
        return run

    def list(self, principal: Principal, limit: int, offset: int, mine: bool = False) -> tuple[list[Run], int]:
        owner = (principal.issuer, principal.subject) if mine else None
        return self._store.list(owner, limit, offset)

    # ------------------------------------------------------------ definitions

    async def _validate_inputs(self, inputs: dict[str, Any]) -> None:
        problems: list[str] = []
        trainer = inputs.get('trainer')
        dataset = inputs.get('dataset')
        config = inputs.get('config')
        compute = inputs.get('compute')
        cfg = self._config

        if 'destination' in inputs and not cfg.results_location(inputs['destination']):
            choices = ', '.join(loc.id for loc in cfg.results_locations)
            problems.append(f'destination must be one of: {choices}')
        if compute:
            gpu = next((g for g in cfg.gpus if g.type == compute['gpuType']), None)
            if not gpu:
                problems.append(f'compute.gpuType must be one of: {", ".join(g.type for g in cfg.gpus)}')
            elif compute['gpuCount'] not in gpu.counts:
                problems.append(f'compute.gpuCount for {gpu.type} must be one of: {", ".join(map(str, gpu.counts))}')
            if compute.get('maxRuntimeMinutes', 0) > cfg.max_runtime_minutes:
                problems.append(f'compute.maxRuntimeMinutes must be at most {cfg.max_runtime_minutes}')
        # Resolving records each reference's store on `inputs`, so it is saved with the run.
        if trainer:
            _resolve_store('trainer', trainer, trainer['key'], cfg.allowed_trainer_locations, problems)
        dataset_path = (dataset.get('key') if 'key' in dataset else dataset['prefix']) if dataset else ''
        if dataset:
            # A run's outputs can be another run's dataset (see `extend`).
            locations = cfg.allowed_dataset_locations + cfg.results_locations
            _resolve_store('dataset', dataset, dataset_path, locations, problems)
        # (field name, object) for each referenced config: `config.object`, or `config[i].object`.
        entries = config_entries(config) if config else []
        config_objects: list[tuple[str, ObjectRef]] = [
            ('config.object' if not isinstance(config, list) else f'config[{i}].object', e['object'])
            for i, e in enumerate(entries)
            if 'object' in e
        ]
        # Assets live where configs may live.
        config_objects += [(f'assets[{i}]', ref) for i, ref in enumerate(inputs.get('assets') or [])]
        for what, ref in config_objects:
            _resolve_store(what, ref, ref['key'], cfg.allowed_config_locations, problems)  # type: ignore[arg-type]
        for i, entry in enumerate(entries):
            if 'configId' in entry and not self._configs.get(entry['configId']):
                what = 'config' if not isinstance(config, list) else f'config[{i}]'
                problems.append(f'{what}.configId: saved config {entry["configId"]} does not exist')
        if problems:
            raise ApiError(422, 'invalid_run', 'Run definition rejected', problems)

        # Existence checks only after the locations are known to be approved.
        try:
            if trainer and not await self._storage.object_exists(trainer['store'], trainer['bucket'], trainer['key']):
                problems.append(f'trainer object {_where(trainer, trainer["key"])} does not exist')
            if dataset:
                exists = (
                    await self._storage.object_exists(dataset['store'], dataset['bucket'], dataset['key'])
                    if 'key' in dataset
                    else await self._storage.prefix_has_objects(dataset['store'], dataset['bucket'], dataset['prefix'])
                )
                if not exists:
                    problems.append(f'dataset {_where(dataset, dataset_path)} has no objects')
            for what, ref in config_objects:
                if not await self._storage.object_exists(ref['store'], ref['bucket'], ref['key']):  # type: ignore[typeddict-item]
                    kind = 'asset' if what.startswith('assets') else 'config object'
                    problems.append(f'{kind} {_where(ref, ref["key"])} does not exist')  # type: ignore[arg-type]
        except Exception:
            log.exception('storage check failed')
            raise ApiError(502, 'storage_unavailable', 'Could not verify inputs in storage') from None
        if problems:
            raise ApiError(422, 'invalid_run', 'Run definition rejected', problems)

    async def create(self, principal: Principal, inputs: dict[str, Any], extension: dict[str, Any] | None = None) -> Run:
        await self._validate_inputs(inputs)
        id = str(uuid.uuid4())
        ts = now()
        owner: dict[str, str] = {'issuer': principal.issuer, 'subject': principal.subject}
        if principal.name:
            owner['name'] = principal.name
        run: Run = {
            'id': id,
            'name': inputs['name'],
            'owner': owner,  # type: ignore[typeddict-item]
            'createdAt': ts,
            'updatedAt': ts,
            'trainer': inputs['trainer'],
            'dataset': inputs['dataset'],
            'config': inputs['config'],
            **({'assets': inputs['assets']} if inputs.get('assets') else {}),
            'compute': inputs['compute'],
            'results': self._results_at(inputs.get('destination'), id),
            'execution': {'state': 'draft'},
            'resultsListing': {'collecting': False, 'objects': [], 'truncated': False},
        }
        if extension:
            run['extension'] = extension  # type: ignore[typeddict-item]
        self._store.insert(run)
        return run

    def _results_at(self, destination: str | None, id: str) -> dict[str, str]:
        """The `results` of run `id` under a (validated) destination, or the default one."""
        loc = self._config.results_location(destination)
        assert loc is not None
        return {
            'location': loc.id,
            'store': loc.store,
            'bucket': loc.bucket,
            'prefix': run_paths(loc.prefix, id).outputs_prefix,
        }

    async def update(self, principal: Principal, id: str, patch: dict[str, Any]) -> Run:
        before = self.get(principal, id)
        if before['execution']['state'] not in STARTABLE_STATES:
            raise ApiError(409, 'run_not_editable', f'Run inputs cannot be changed in state {before["execution"]["state"]}')
        await self._validate_inputs(patch)
        if 'destination' in patch:
            destination = patch['destination']
            patch = {k: v for k, v in patch.items() if k != 'destination'}
            patch['results'] = self._results_at(destination, id)
        conflict: list[str] = []

        def apply(run: Run) -> Run | None:
            if run['execution']['state'] not in STARTABLE_STATES:
                conflict.append(run['execution']['state'])
                return None
            run.update(patch)  # type: ignore[typeddict-item]
            return run

        updated = self._store.update(id, apply)
        if not updated:
            raise not_found()
        if conflict:
            raise ApiError(409, 'run_not_editable', f'Run inputs cannot be changed in state {conflict[0]}')
        return updated

    def delete(self, principal: Principal, id: str) -> None:
        self.get(principal, id)
        outcome = self._store.delete_if(
            id, lambda run: run['execution']['state'] in STARTABLE_STATES | TERMINAL_STATES
        )
        if outcome == 'not_found':
            raise not_found()
        if outcome == 'rejected':
            raise ApiError(409, 'run_active', 'Active runs cannot be deleted; abort the run first')

    # -------------------------------------------------------------- execution

    async def start(self, principal: Principal, id: str) -> Run:
        """Moves a draft or unscheduled run to `submitting` and submits it in the background.

        Retried calls are idempotent: a run that has already left those states is
        returned unchanged and never resubmitted. Restarting an unscheduled run keeps
        its earlier attempt in `execution.previousAttempts`.
        """
        run = self.get(principal, id)
        state = run['execution']['state']
        if state not in STARTABLE_STATES:
            return run

        # Inputs may have been removed from storage since the run was defined.
        await self._validate_inputs(run)  # type: ignore[arg-type]

        transitioned = False

        def submit(r: Run) -> Run | None:
            nonlocal transitioned
            if r['execution']['state'] != state:
                return None
            # Lock the saved configs in this transaction: once the run has left draft,
            # they can never change. A config deleted since validation aborts the start.
            saved = [e['configId'] for e in config_entries(r['config']) if 'configId' in e]
            if missing := self._configs.lock_for_run(saved, r['id']):
                details = [f'saved config {id} does not exist' for id in missing]
                raise ApiError(422, 'invalid_run', 'Run definition rejected', details)
            transitioned = True
            previous = _previous_attempts(r['execution'])
            r.pop('workspace', None)  # type: ignore[misc]
            r['execution'] = {
                **({'previousAttempts': previous} if previous else {}),
                'state': 'submitting',
                'skyJobName': job_name(self._config, r['id']),
                'submittedAt': now(),
                'message': 'Submitting job to SkyPilot',
            }
            return r

        updated = self._store.update(id, submit)
        if transitioned:
            self._background(f'launch:{id}', lambda: self._submit(id))
        assert updated is not None
        return updated

    async def _submit(self, id: str) -> None:
        run = self._store.get(id)
        if not run or run['execution']['state'] != 'submitting':
            return
        paths = paths_of(run)

        entries = config_entries(run['config'])
        config_objects: list[ObjectRef] = []
        try:
            for i, config in enumerate(entries, 1):
                if 'object' in config:
                    config_objects.append({**config['object'], 'store': self._ref_store(config['object'])})
                    continue
                if 'configId' in config:
                    # Locked at start, so this is exactly the content the run was started with.
                    saved = self._configs.get(config['configId'])
                    if not saved:
                        raise RuntimeError(f'saved config {config["configId"]} not found')
                    config = {'format': saved['format'], 'value': saved['value']}
                # Inline config is uploaded next to the run's outputs for the job to download.
                is_json = config['format'] == 'json'
                body = json.dumps(config['value'], indent=2, ensure_ascii=False) if is_json else config['value']
                stem = 'config' if len(entries) == 1 else f'config-{i}'
                staged: ObjectRef = {
                    'store': self._results_store(run),
                    'bucket': run['results']['bucket'],
                    'key': f'{paths.inputs_prefix}{stem}.{"json" if is_json else "yaml"}',
                }
                await self._storage.put_object(
                    staged['store'],
                    staged['bucket'],
                    staged['key'],
                    body,
                    'application/json' if is_json else 'application/yaml',
                )
                config_objects.append(staged)
        except Exception as err:
            self._fail(id, f'Could not stage training config in storage: {_message(err)}')
            return

        try:
            workspace = await self._plan_workspace(run)
        except Exception as err:
            self._fail(id, f'Could not prepare the training workspace: {_message(err)}')
            return

        def planned(r: Run) -> Run:
            r['workspace'] = workspace  # type: ignore[typeddict-item]
            return r

        self._store.update(id, planned)

        assets = [{**a, 'store': self._ref_store(a)} for a in run.get('assets', [])]
        name, task = build_task(self._config, run, config_objects, assets, workspace)  # type: ignore[arg-type]
        try:
            request_id = await self._sky.launch(name, task)
        except Exception as err:
            self._fail(id, f'SkyPilot launch failed: {_message(err)}')
            return

        def record(r: Run) -> Run:
            r['execution']['skyRequestId'] = request_id
            return r

        self._store.update(id, record)
        await self._await_launch(id, request_id)

    async def _plan_workspace(self, run: Run) -> dict[str, Any]:
        """The run's workspace (see workspace.py): incremental if its trainer, dataset and
        results location allow it, else full. A child of an incremental run must be
        incremental too, with the same base, cache and results stores, since its parent's
        outputs hold only the parent's own files."""
        parent_id = (run.get('extension') or {}).get('parentRunId')
        parent = self._store.get(parent_id) if parent_id else None
        parent_ws: dict[str, Any] = dict((parent or {}).get('workspace') or {})
        from_incremental = parent_ws.get('mode') == 'incremental'

        def full(reason: str) -> dict[str, Any]:
            if from_incremental:
                raise RuntimeError(f'its parent run published its outputs incrementally, but {reason}')
            return {'mode': 'full', 'reason': reason}

        if not ws.supports(run['trainer']):
            return full(f'the trainer is not {ws.TRAINER} {".".join(map(str, ws.MIN_VERSION))} or newer')
        dataset = run['dataset']
        if 'prefix' not in dataset:
            return full('the dataset is a single object')
        root = ws.results_root(run)
        if root is None:
            return full(f"the results location's prefix does not end in {ws.RUNS_DIR}")
        store = self._ref_store(dataset)
        if not await self._storage.object_exists(store, dataset['bucket'], dataset['prefix'] + ws.MANIFEST):
            return full(f'the dataset has no {ws.MANIFEST}')
        results_store, bucket = self._results_store(run), run['results']['bucket']
        plan = {
            'mode': 'incremental',
            'base': ws.store_id(store, dataset['bucket'], dataset['prefix']),
            'cache': ws.store_id(results_store, bucket, ws.cache_prefix(root, store, dataset['bucket'], dataset['prefix'])),
            'results': ws.store_id(results_store, bucket, root),
        }
        if ws.publishes_caches_early(run['trainer']):
            plan['publishCachesEarly'] = True
        if from_incremental:
            for key, what in (('base', 'dataset'), ('results', 'results location')):
                if plan[key] != parent_ws.get(key):
                    raise RuntimeError(f'a child of an incremental run must use its {what} ({parent_ws.get(key)})')
            # The parent's provenance names its cache store, and the trainer resolves only
            # files from the child's own one, so a child keeps its parent's (which may be
            # the pre-0.4.3 fingerprint-only store `<root>cache`).
            plan['cache'] = parent_ws['cache']
            plan['parentRun'] = parent_id
        return plan

    async def _await_launch(self, id: str, request_id: str) -> None:
        launch_error: str | None = None
        try:
            job_id: int | None = await self._sky.wait_for_launch(request_id)
        except Exception as err:
            launch_error = _message(err)
            # The request may have succeeded even though waiting on it failed.
            job_id = await self._find_job_by_name(id)
        if job_id is None:
            self._fail(id, f'SkyPilot launch failed: {launch_error or "no job ID returned"}')
            return
        self._record_job_id(id, job_id)

    def _record_job_id(self, id: str, job_id: int) -> None:
        def record(r: Run) -> Run | None:
            ex = r['execution']
            if 'skyJobId' in ex:
                return None
            ex['skyJobId'] = job_id
            if ex['state'] == 'submitting':
                ex['state'] = (
                    'aborting' if ex.get('abortRequestedAt') else 'stopping' if ex.get('stopRequestedAt') else 'queued'
                )
            ex['message'] = f'Submitted as SkyPilot managed job {job_id}'
            return r

        run = self._store.update(id, record)
        # An abort that arrived while submitting is carried out now.
        if run and run['execution'].get('abortRequestedAt') and 'cancellation' not in run['execution']:
            self._background(f'cancel:{id}', lambda: self._cancel(id))

    async def _find_job_by_name(self, id: str) -> int | None:
        try:
            jobs = await self._sky.find_jobs_by_name(job_name(self._config, id))
        except Exception:
            log.warning('SkyPilot job lookup failed for run %s', id, exc_info=True)
            return None
        # A restarted run reuses its job name; its earlier attempts' jobs aren't this one.
        run = self._store.get(id)
        earlier = {a.get('skyJobId') for a in ((run or {}).get('execution') or {}).get('previousAttempts', [])}
        return min((j.job_id for j in jobs if j.job_id not in earlier), default=None)

    def _fail(self, id: str, message: str) -> None:
        log.warning('run %s failed: %s', id, message)

        # Nothing ran when SkyPilot found no capacity, so the run can just be started again.
        unplaced = 'ResourcesUnavailableError' in message

        def fail(r: Run) -> Run:
            ex = r['execution']
            ex['state'] = 'unscheduled' if unplaced else 'failed'
            ex['lastError'] = message
            ex['message'] = message
            ex['finishedAt'] = now()
            return r

        self._store.update(id, fail)

    async def stop(self, principal: Principal, id: str) -> Run:
        """Requests a graceful stop by writing the stop marker the job polls for."""
        run = self.get(principal, id)
        state = run['execution']['state']
        if state == 'stopping':
            return run
        if state not in ('submitting', 'queued', 'running'):
            raise ApiError(409, 'invalid_state', f'Cannot stop a run in state {state}')
        try:
            await self._storage.put_object(
                self._results_store(run),
                run['results']['bucket'],
                paths_of(run).stop_marker_key,
                now(),
                'text/plain',
            )
        except Exception:
            log.exception('writing stop marker failed for run %s', id)
            raise ApiError(502, 'stop_failed', 'Could not deliver the stop request; the run is unchanged') from None

        def request_stop(r: Run) -> Run | None:
            ex = r['execution']
            if ex['state'] not in ('submitting', 'queued', 'running'):
                return None
            ex['stopRequestedAt'] = now()
            if ex['state'] != 'submitting':
                ex['state'] = 'stopping'
            ex['message'] = (
                'Stop requested; the trainer receives SIGTERM within ~15 s of starting or polling '
                'and outputs are uploaded before exit'
            )
            return r

        updated = self._store.update(id, request_stop)
        assert updated is not None
        return updated

    def abort(self, principal: Principal, id: str) -> Run:
        """Requests prompt cancellation of the SkyPilot job."""
        run = self.get(principal, id)
        state = run['execution']['state']
        cancellation = run['execution'].get('cancellation')
        if state not in ACTIVE_STATES:
            raise ApiError(409, 'invalid_state', f'Cannot abort a run in state {state}')
        # Repeat calls only re-issue the cancel if the previous attempt failed.
        if state == 'aborting' and (not cancellation or cancellation['accepted']):
            return run

        def request_abort(r: Run) -> Run:
            ex = r['execution']
            ex.setdefault('abortRequestedAt', now())
            if ex['state'] != 'submitting':
                ex['state'] = 'aborting'
            ex['message'] = (
                'Abort requested; the job will be cancelled as soon as SkyPilot assigns it an ID'
                if 'skyJobId' not in ex
                else 'Abort requested; cancelling SkyPilot job'
            )
            return r

        updated = self._store.update(id, request_abort)
        assert updated is not None
        if 'skyJobId' in updated['execution']:
            self._background(f'cancel:{id}', lambda: self._cancel(id))
        return updated

    async def _cancel(self, id: str) -> None:
        run = self._store.get(id)
        job_id = run['execution'].get('skyJobId') if run else None
        if job_id is None:
            return
        requested_at = now()
        try:
            await self._sky.cancel(job_id)
        except Exception as err:
            message = f'Cancellation of SkyPilot job {job_id} failed: {_message(err)}. The job may still be running; retry abort.'

            def rejected(r: Run) -> Run:
                r['execution']['cancellation'] = {'requestedAt': requested_at, 'accepted': False, 'error': message}
                r['execution']['lastError'] = message
                r['execution']['message'] = message
                return r

            self._store.update(id, rejected)
        else:

            def accepted(r: Run) -> Run:
                r['execution']['cancellation'] = {'requestedAt': requested_at, 'accepted': True}
                r['execution']['message'] = f'SkyPilot accepted cancellation of job {job_id}; waiting for confirmation'
                return r

            self._store.update(id, accepted)
        await self.refresh_runs([id])

    # ------------------------------------------------------------ status/logs

    async def status(self, principal: Principal, id: str) -> Run:
        run = self.get(principal, id)
        ex = run['execution']
        last_checked = ex.get('lastCheckedAt')
        stale = last_checked is None or _age_seconds(last_checked) > STATUS_FRESH_SECONDS
        if is_active(run) and 'skyJobId' in ex and stale:
            await self.refresh_runs([id])
            return self._store.get(id) or run
        return run

    async def logs(self, principal: Principal, id: str, tail: int) -> tuple[int, str]:
        run = self.get(principal, id)
        job_id = run['execution'].get('skyJobId')
        if job_id is None:
            raise ApiError(409, 'no_job', f'Run has no SkyPilot job yet (state {run["execution"]["state"]})')
        try:
            return job_id, await self._sky.logs(job_id, tail)
        except Exception as err:
            log.warning('fetching logs failed for run %s', id, exc_info=True)
            raise ApiError(502, 'logs_unavailable', f'Could not retrieve logs from SkyPilot: {_message(err)}') from None

    async def refresh_runs(self, ids: list[str]) -> None:
        """Pulls SkyPilot status for the given runs (those with job IDs) and applies it."""
        runs = [r for r in map(self._store.get, ids) if r and 'skyJobId' in r['execution']]
        if not runs:
            return
        try:
            jobs = await self._sky.get_jobs([r['execution']['skyJobId'] for r in runs])
        except Exception as err:
            message = f'{STATUS_CHECK_FAILED}: {_message(err)}'

            def uncertain(run: Run) -> Run | None:
                if not is_active(run):
                    return None
                run['execution']['statusUncertain'] = True
                run['execution']['lastError'] = message
                return run

            for r in runs:
                self._store.update(r['id'], uncertain)
            return
        by_id = {j.job_id: j for j in jobs}
        for r in runs:
            self._apply_job(r['id'], by_id.get(r['execution']['skyJobId']))

    def _apply_job(self, id: str, job: SkyJob | None) -> None:
        def apply(run: Run) -> Run | None:
            ex = run['execution']
            if not is_active(run) and not ex.get('statusUncertain'):
                return None
            ex['lastCheckedAt'] = now()
            if not job:
                ex['statusUncertain'] = True
                ex['message'] = f'SkyPilot does not report job {ex.get("skyJobId")}; state is unconfirmed'
                return run
            ex['statusUncertain'] = False
            # A transient polling error is resolved by this successful check.
            if ex.get('lastError', '').startswith(STATUS_CHECK_FAILED):
                del ex['lastError']
            if job.status is not None:
                ex['skyStatus'] = job.status
            if job.start_at and 'startedAt' not in ex:
                ex['startedAt'] = from_epoch(job.start_at)
            next_state = map_sky_status(run, job.status)
            if not next_state:
                ex['statusUncertain'] = True
                ex['message'] = f'Unrecognised SkyPilot status {job.status}'
                return run
            if next_state == ex['state'] and next_state not in TERMINAL_STATES:
                return run
            ex['state'] = next_state
            if next_state in TERMINAL_STATES:
                ex['finishedAt'] = from_epoch(job.end_at) if job.end_at else now()
            match next_state:
                case 'running':
                    ex['message'] = 'Training job is running'
                case 'queued':
                    ex['message'] = f'SkyPilot job {ex.get("skyJobId")} is {(job.status or "").lower()}'
                case 'succeeded':
                    ex['message'] = 'Training job finished successfully'
                case 'stopped':
                    ex['message'] = 'Training job stopped on request and exited cleanly'
                case 'failed':
                    reason = f': {job.failure_reason}' if job.failure_reason else ''
                    ex['message'] = f'Training job failed ({job.status}){reason}'
                    ex['lastError'] = ex['message']
                case 'unscheduled':
                    reason = f': {job.failure_reason}' if job.failure_reason else ''
                    ex['message'] = f'SkyPilot could not place the job ({job.status}){reason}. Start the run again to retry'
                    ex['lastError'] = ex['message']
                    ex['finishedAt'] = from_epoch(job.end_at) if job.end_at else now()
                case 'aborted':
                    ex['message'] = (
                        'SkyPilot confirmed the job was cancelled'
                        if ex.get('abortRequestedAt')
                        else 'Job was cancelled outside this API'
                    )
                case 'aborting':
                    ex['message'] = 'SkyPilot is cancelling the job'
            return run

        run = self._store.update(id, apply)
        if run and self._awaits_publication(run):
            self._background(f'publication:{id}', lambda: self._record_publication(id))

    async def reconcile(self) -> None:
        """Resumes tracking of every active run: refreshes job status and recovers
        submissions interrupted by a restart. Called periodically by the poller.
        """
        with_job: list[str] = []
        for run in self._store.list_active():
            id = run['id']
            ex = run['execution']
            if 'skyJobId' in ex:
                with_job.append(id)
                if ex.get('abortRequestedAt') and 'cancellation' not in ex:
                    self._background(f'cancel:{id}', lambda id=id: self._cancel(id))
                continue
            if f'launch:{id}' in self._in_flight:
                continue
            # Submission interrupted (e.g. server restart): never resubmit, only recover.
            if request_id := ex.get('skyRequestId'):
                self._background(f'launch:{id}', lambda id=id, rid=request_id: self._await_launch(id, rid))
            else:
                self._background(
                    f'launch:{id}', lambda id=id, since=ex.get('submittedAt', run['updatedAt']): self._recover(id, since)
                )
        await self.refresh_runs(with_job)
        for run in self._store.list_unpublished():
            self._background(f'publication:{run["id"]}', lambda id=run['id']: self._record_publication(id))

    async def _recover(self, id: str, submitted_at: str) -> None:
        job_id = await self._find_job_by_name(id)
        if job_id is not None:
            self._record_job_id(id, job_id)
        elif _age_seconds(submitted_at) > LOST_SUBMISSION_SECONDS:
            self._fail(
                id,
                'Submission was interrupted before SkyPilot acknowledged it and no matching job exists; '
                'create a new run to retry',
            )

    # -------------------------------------------------------------- extension

    def _parent_dataset(self, run: Run) -> tuple[str, str, str]:
        """(store, bucket, prefix) of the dataset a finished run wrote into its outputs
        (with an incremental workspace, only the files the run itself wrote)."""
        state = run['execution']['state']
        if state not in TERMINAL_STATES:
            raise ApiError(409, 'invalid_state', f'Only finished runs can be extended; this run is {state}')
        return self._results_store(run), run['results']['bucket'], run['results']['prefix'] + ext.DATASET_DIR

    @staticmethod
    def _incremental(run: Run) -> bool:
        return (run.get('workspace') or {}).get('mode') == 'incremental'

    async def _provenance(self, run: Run) -> dict[str, Any] | None:
        """The run's published outputs/provenance.json, or None if it has none."""
        text = await self._storage.get_text(
            self._results_store(run), run['results']['bucket'], run['results']['prefix'] + ws.PROVENANCE, MAX_PROVENANCE_BYTES
        )
        if text is None:
            return None
        value = json.loads(text)
        if not isinstance(value, dict) or not isinstance(value.get('files'), dict):
            raise ValueError('provenance.json has no files')
        return value

    async def _lineages(self, run: Run) -> list[ext.Lineage]:
        store, bucket, root = self._parent_dataset(run)
        try:
            if not self._incremental(run):
                return await ext.inspect_dataset(self._storage, store, bucket, root)
            provenance = await self._provenance(run)
            if provenance is None:
                raise ApiError(
                    409,
                    'not_extendable',
                    'The run did not publish its outputs completely',
                    [f'no {_where({"store": store, "bucket": bucket}, run["results"]["prefix"] + ws.PROVENANCE)}'],
                )

            async def read(path: str, max_bytes: int) -> str | None:
                where = ws.resolve(provenance, path)
                return await self._storage.get_text(*where, max_bytes) if where else None

            lineages = await ext.inspect_files(ws.logical_files(provenance), read)
            # The run's own histories first: a client offers the first one by default.
            own = ws.own_files(provenance, run['id'])
            for lineage in lineages:
                paths = [c.path for c in lineage.checkpoints] + ([lineage.latest.path] if lineage.latest else [])
                lineage.own = any(p in own for p in paths)
            return sorted(lineages, key=lambda l: not l.own)
        except ApiError:
            raise
        except Exception:
            log.exception('inspecting the outputs of run %s failed', run['id'])
            raise ApiError(502, 'storage_unavailable', 'Could not read the run outputs from storage') from None

    async def checkpoints(self, principal: Principal, id: str) -> dict[str, Any]:
        """The resumable training checkpoints in a finished run's outputs."""
        run = self.get(principal, id)
        store, bucket, root = self._parent_dataset(run)
        lineages = await self._lineages(run)
        return {
            'runId': id,
            'workspace': (run.get('workspace') or {}).get('mode', 'full'),
            'dataset': {'store': store, 'bucket': bucket, 'prefix': root},
            'lineages': [l.view() for l in lineages],
        }

    # ---------------------------------------------------------------- bundles

    def bundles(self, principal: Principal, id: str) -> dict[str, Any]:
        """The run's model bundles (docs/model_bundles.md), ready ones with a download URL."""
        run = self.get(principal, id)
        ttl = self._config.presign_ttl_seconds
        expires_at = from_epoch(time.time() + ttl)
        out = []
        for b in run.get('bundles', []):  # type: ignore[typeddict-item]
            view = dict(b)
            if b['state'] == 'ready':
                o = b['object']
                view |= {'url': self._storage.presign_get(o['store'], o['bucket'], o['key'], ttl), 'expiresAt': expires_at}
            out.append(view)
        return {'runId': id, 'enabled': bool(self._config.bundle_locations), 'bundles': out}

    async def bundle_choices(
        self, principal: Principal, id: str, sampling: bdl.Sampling = bdl.Sampling()
    ) -> dict[str, Any]:
        """For the build dialog: each lineage that can be bundled, with what every option would
        hold (files and bytes; for `history: sampled`, its epochs as `sampling` picks them)."""
        run = self.get(principal, id)
        if not self._config.bundle_locations:
            raise ApiError(409, 'bundles_disabled', 'No bundle location is configured (storage.bundle_locations)')
        if not self._incremental(run) or (run.get('publication') or {}).get('state') != 'published':
            raise ApiError(409, 'no_bundle', 'Only runs with a recorded incremental publication have model bundles')
        lineages = await self._lineages(run)
        provenance = await self._provenance(run)
        assert provenance is not None
        files = ws.logical_files(provenance)
        out = []
        for l in lineages:
            if f'branches/{l.checkpoint_dir}.brancher.pt' not in files:
                continue
            path = self._ancestry(run, l.checkpoint_dir, lineages)
            metrics = await self._epoch_metrics(provenance, l, path, sampling)
            out.append({
                'lineage': l.checkpoint_dir,
                'artifactLabel': l.artifact_label,
                'own': l.own,
                'verification': self._verification(provenance, l),
                'options': bdl.choices(provenance, l.checkpoint_dir, l.run_name, path, sampling, metrics),
            })
        return {'runId': id, 'lineages': out}

    async def _epoch_metrics(
        self, provenance: dict[str, Any], lineage: ext.Lineage, path: tuple[bdl.Segment, ...], sampling: bdl.Sampling
    ) -> dict[int, float] | None:
        """For a median pick: epoch -> `sampling.metric` along the lineage and its `path`, each
        segment's values from its training run's jepa_metrics.jsonl, within its epochs."""
        if sampling.pick != 'median':
            return None
        files = ws.logical_files(provenance)
        segments = [bdl.Segment(lineage.checkpoint_dir, None, lineage.run_name), *path]
        out: dict[int, float] = {}
        for i, seg in enumerate(segments):
            source = bdl.EPOCH_METRICS.format(name=seg.run_name) if seg.run_name else None
            if source not in files:
                continue
            f = bdl.locate(provenance, source)  # type: ignore[arg-type]
            if f.size > MAX_EPOCH_METRICS_BYTES:
                continue
            o = self._storage
            text = await asyncio.to_thread(lambda: o.open_read(f.store, f.bucket, f.key, f.first, f.last).read().decode())
            floor = segments[i + 1].through if i + 1 < len(segments) else None
            for epoch, value in bdl.epoch_metric(text, sampling.metric).items():
                if seg.holds(epoch) and (floor is None or epoch > floor):
                    out.setdefault(epoch, value)
        return out

    def _ancestry(self, run: Run, stem: str, lineages: Sequence[ext.Lineage] = ()) -> tuple[bdl.Segment, ...]:
        """The training path of lineage `stem` back to the clade anchor, nearest ancestor
        first: for each fork on the way, the parent lineage through the epoch it was forked
        from. Continuations extend a lineage in place, so they add no segment. From the
        extension records of the run and its ancestors."""
        links: dict[str, tuple[str, int]] = {}  # lineage -> (the lineage it forked from, epoch)
        seen: set[str] = set()
        r: Run | None = run
        while r is not None and r['id'] not in seen:
            seen.add(r['id'])
            e = r.get('extension') or {}  # type: ignore[union-attr]
            source, label, parent_label = e.get('checkpoint'), e.get('artifactLabel'), e.get('parentArtifactLabel')
            if e.get('mode') == 'fork' and source and label and parent_label and e.get('fromEpoch') is not None:
                parent_stem = source.removeprefix('branches/').split('.refresh_checkpoints/')[0]
                if parent_stem.startswith(parent_label):
                    # A lineage directory is '<label><suffix>', e.g. 'j41a' + '_jepa_k6'.
                    links.setdefault(label + parent_stem[len(parent_label) :], (parent_stem, int(e['fromEpoch'])))
            parent = e.get('parentRunId') or (r.get('publication') or {}).get('parent')
            r = self._store.get(parent) if parent else None
        names = {l.checkpoint_dir: l.run_name for l in lineages}
        out: list[bdl.Segment] = []
        while stem in links and len(out) < len(links):
            stem, through = links[stem]
            out.append(bdl.Segment(stem, through, names.get(stem)))
        return tuple(out)

    @staticmethod
    def _verification(provenance: dict[str, Any], lineage: ext.Lineage) -> str | None:
        return next(
            (l.get('verification') for l in provenance.get('lineages') or [] if l.get('label') == lineage.artifact_label), None
        )

    async def create_bundle(
        self,
        principal: Principal,
        id: str,
        lineage: str | None = None,
        history: bdl.History = 'none',
        dataset: bool = False,
        caches: bool = False,
        location: str | None = None,
        ancestors: bool = False,
        sampling: bdl.Sampling | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Starts building a bundle of the run's model in bundle location `location` (an
        id; else the default), unless an identical one is ready or being built there.
        Returns its record."""
        run = self.get(principal, id)
        cfg = self._config
        if not cfg.bundle_locations:
            raise ApiError(409, 'bundles_disabled', 'No bundle location is configured (storage.bundle_locations)')
        loc = cfg.bundle_location(location)
        if loc is None:
            choices = ', '.join(l.id for l in cfg.bundle_locations)
            raise ApiError(422, 'invalid_bundle', 'Bundle rejected', [f'location must be one of: {choices}'])
        if not self._incremental(run) or (run.get('publication') or {}).get('state') != 'published':
            raise ApiError(409, 'no_bundle', 'Only runs with a recorded incremental publication have model bundles')
        lineages = await self._lineages(run)
        provenance = await self._provenance(run)
        assert provenance is not None  # _lineages raised otherwise
        files = ws.logical_files(provenance)
        if lineage is None:
            chosen = next((l for l in lineages if f'branches/{l.checkpoint_dir}.brancher.pt' in files), None)
            if chosen is None:
                raise ApiError(409, 'no_bundle', 'The run published no brancher')
        else:
            chosen = next((l for l in lineages if l.checkpoint_dir == lineage), None)
            if chosen is None:
                known = ', '.join(l.checkpoint_dir for l in lineages) or 'none'
                raise ApiError(404, 'not_found', f'No lineage {lineage} in this run (lineages: {known})')
        if isinstance(sampling, dict):
            sampling = bdl.Sampling(**sampling)
        if sampling is not None and history != 'sampled':
            raise ApiError(422, 'invalid_bundle', 'Bundle rejected', ['sampling applies only to history: sampled'])
        sampling = sampling or bdl.Sampling()
        path: tuple[bdl.Segment, ...] = ()
        if ancestors:
            if history == 'none':
                raise ApiError(422, 'invalid_bundle', 'Bundle rejected', ['ancestors needs a history: sampled or all'])
            path = self._ancestry(run, chosen.checkpoint_dir, lineages)
            if not path:
                raise ApiError(409, 'no_bundle', f'{chosen.checkpoint_dir} has no ancestors: it starts at the clade anchor')
        metrics = await self._epoch_metrics(provenance, chosen, path, sampling) if history == 'sampled' else None
        if metrics is not None and not metrics:
            raise ApiError(
                422, 'invalid_bundle', 'Bundle rejected',
                [f'no epoch of the training path has {sampling.metric} in its jepa_metrics.jsonl'],
            )
        try:
            planned = bdl.plan(
                provenance, chosen.checkpoint_dir, chosen.run_name, history=history, dataset=dataset, caches=caches,
                ancestors=path, sampling=sampling, metrics=metrics,
            )
        except bdl.BundleError as err:
            raise ApiError(409, 'no_bundle', str(err)) from None
        return self._start_bundle(run, provenance, loc, chosen, planned, history, dataset, caches, path, sampling, metrics)

    def _start_bundle(
        self,
        run: Run,
        provenance: dict[str, Any],
        loc: StorageLocation,
        lineage: ext.Lineage,
        planned: list[bdl.BundleFile],
        history: bdl.History,
        dataset: bool,
        caches: bool,
        path: tuple[bdl.Segment, ...] = (),
        sampling: bdl.Sampling = bdl.Sampling(),
        metrics: dict[int, float] | None = None,
    ) -> dict[str, Any]:
        stem = lineage.checkpoint_dir
        label = lineage.artifact_label or stem
        name = bdl.name(label, run['id'], history, dataset, caches, bool(path), sampling)
        verification = self._verification(provenance, lineage)
        sampled = history == 'sampled'
        epochs = sorted(bdl.sampled_history(ws.logical_files(provenance), stem, path, sampling, metrics)) if sampled else None
        ancestry = [{'lineage': s.stem, 'throughEpoch': s.through} for s in path] or None
        record = _without_none_values({
            'name': name,
            'lineage': stem,
            'artifactLabel': lineage.artifact_label,
            'trainingName': lineage.run_name,
            'verification': verification,
            'options': _without_none_values({
                'history': history, 'sampling': sampling.view() if sampled else None,
                'ancestors': bool(path), 'dataset': dataset, 'caches': caches,
            }),
            'historyEpochs': epochs,
            'ancestry': ancestry,
            'location': loc.id,
            'object': {'store': loc.store, 'bucket': loc.bucket, 'key': loc.prefix + name},
            'files': len(planned),
            'contentBytes': sum(f.size for f in planned),
            'state': 'building',
            'requestedAt': now(),
        })
        started: list[dict[str, Any]] = []

        def add(r: Run) -> Run | None:
            same = [b for b in r.get('bundles', []) if b['object'] == record['object']]  # type: ignore[typeddict-item]
            if same and same[0]['state'] in ('building', 'ready'):
                started.append(same[0])
                return None
            r['bundles'] = [b for b in r.get('bundles', []) if b['object'] != record['object']] + [record]  # type: ignore[typeddict-item]
            return r

        self._store.update(run['id'], add)
        if started:
            return started[0]
        manifest = {
            'bundle': name, 'runId': run['id'], 'runName': run['name'], 'lineage': stem,
            'artifactLabel': lineage.artifact_label, 'trainingName': lineage.run_name,
            'datasetFingerprint': provenance.get('datasetFingerprint'), 'verification': verification,
            'options': record['options'], 'historyEpochs': epochs, 'ancestry': ancestry, 'createdAt': record['requestedAt'],
            'files': [f.view() for f in planned],
            'reportCommand': bdl.report_command(stem, history),
        }
        self._background(
            f'bundle:{run["id"]}:{loc.id}{name}', lambda: self._build_bundle(run['id'], record['object'], name, planned, manifest)
        )
        return record

    async def _build_bundle(
        self, id: str, o: dict[str, str], name: str, planned: list[bdl.BundleFile], manifest: dict[str, Any]
    ) -> None:
        run = self._store.get(id)
        if not any(b['object'] == o for b in (run or {}).get('bundles', [])):  # type: ignore[union-attr]
            return
        try:
            written = await self._storage.write_object(
                o['store'], o['bucket'], o['key'],
                lambda out: bdl.write_tar(out, planned, self._storage.open_read, manifest, name),
            )
        except Exception as err:
            log.exception('building bundle %s of run %s failed', name, id)
            outcome: dict[str, Any] = {'state': 'failed', 'error': _message(err)}
        else:
            outcome = {'state': 'ready', 'size': written.size, 'sha256': written.sha256}

        def done(r: Run) -> Run:
            for b in r.get('bundles', []):  # type: ignore[typeddict-item]
                if b['object'] == o:
                    b.update(outcome, finishedAt=now())
            return r

        self._store.update(id, done)

    async def _bundle_published_lineages(self, id: str) -> None:
        """After a run's publication: bundles each lineage it trained and verified."""
        run = self._store.get(id)
        publication = (run or {}).get('publication') or {}
        if not run or not self._config.bundle_locations or publication.get('state') != 'published':
            return
        if publication.get('exitCode') not in (0, None):
            return
        for published in publication.get('lineages') or []:
            if published.get('verification') == 'fail' or not published.get('summary'):
                continue
            stem = published['summary'].removeprefix('branches/').removesuffix('.brancher_summary.json')
            try:
                await self.create_bundle(_SYSTEM, id, lineage=stem)
            except Exception:
                log.exception('bundling lineage %s of run %s failed', stem, id)

    async def extend(self, principal: Principal, id: str, request: dict[str, Any]) -> Run:
        """Creates a draft run that forks or continues the training of finished run `id`.

        The child's dataset is the parent's uploaded `outputs/dataset/`. It inherits the
        parent's trainer, configs, assets, compute and results location, unless the
        request overrides them, and gets one generated config overlay, layered last.
        """
        parent = self.get(principal, id)
        lineages = await self._lineages(parent)
        if not lineages:
            store, bucket, root = self._parent_dataset(parent)
            where = _where({'store': store, 'bucket': bucket}, f'{root}branches/')
            raise ApiError(409, 'not_extendable', 'The run outputs contain no resumable checkpoints', [f'nothing under {where}'])
        mode = request['mode']
        try:
            if mode == 'fork':
                plan = ext.plan_fork(
                    lineages,
                    self._pick_lineage(lineages, request.get('lineage')),
                    request['fromEpoch'],
                    request['moreEpochs'],
                    parent_run_id=id,
                    artifact_label=request.get('artifactLabel'),
                    run_name=request.get('runName'),
                    max_moving_epochs=request.get('maxMovingEpochs'),
                )
            else:
                plan = ext.plan_continue(lineages, parent_run_id=id)
        except ext.NotExtendable as err:
            raise _not_extendable(str(err)) from None

        trainer = request.get('trainer') or parent['trainer']
        incremental = self._incremental(parent)
        if incremental and not ws.supports(trainer):
            need = '.'.join(map(str, ws.MIN_VERSION))
            raise _not_extendable(
                f'the parent published its outputs incrementally, so the child needs {ws.TRAINER} {need} or newer'
            )
        if incremental and (parent.get('publication') or {}).get('layout') == 'archives' and not ws.reads_archives(trainer):
            need = '.'.join(map(str, ws.ARCHIVE_VERSION))
            raise _not_extendable(f'the parent published its outputs as archives, so the child needs {ws.TRAINER} {need} or newer')
        if mode == 'fork' and (version := ext.trainer_version(trainer['key'])):
            dist, number = version
            if dist == ext.FORK_TRAINER and number < ext.FORK_MIN_VERSION:
                need = '.'.join(map(str, ext.FORK_MIN_VERSION))
                raise _not_extendable(f'forking needs {ext.FORK_TRAINER} {need} or newer; set a newer wheel as `trainer`')

        # Keep the parent's configs, minus overlays this one replaces: a fork sets every
        # key an earlier fork or continue did; a continue only replaces an earlier continue.
        drop = None if mode == 'fork' else 'continue'
        configs = [json.loads(json.dumps(e)) for e in config_entries(parent['config']) if not ext.is_overlay(e, drop)]
        configs.append({'format': 'yaml', 'value': plan.overlay})
        if len(configs) > MAX_CONFIGS:
            raise _not_extendable(f'the parent has {len(configs) - 1} config layers; at most {MAX_CONFIGS - 1} leave room')

        if incremental:
            # The child restores the parent's workspace from its provenance (--parent-run),
            # starting from the same base dataset and results location.
            dataset = json.loads(json.dumps(parent['dataset']))
            if request.get('destination') not in (None, parent['results'].get('location')):
                raise _not_extendable("a child of an incremental run is written to its parent's results location")
        else:
            store, bucket, root = self._parent_dataset(parent)
            dataset = {'store': store, 'bucket': bucket, 'prefix': root}
        if mode == 'fork':
            label = f'fork of {parent["name"]} at epoch {request["fromEpoch"]}, +{request["moreEpochs"]} epochs'
        else:
            label = f'continuation of {parent["name"]}'
        inputs: dict[str, Any] = {
            'name': request.get('name') or label[:128],
            'trainer': json.loads(json.dumps(trainer)),
            'dataset': dataset,
            'config': configs,
            'assets': json.loads(json.dumps(parent.get('assets', []))),
            'compute': request.get('compute') or dict(parent['compute']),
        }
        destination = request.get('destination') or parent['results'].get('location')
        if destination:
            inputs['destination'] = destination
        return await self.create(principal, inputs, plan.record)

    @staticmethod
    def _pick_lineage(lineages: list[ext.Lineage], wanted: str | None) -> ext.Lineage:
        if wanted is not None:
            match = [l for l in lineages if wanted in (l.checkpoint_dir, l.artifact_label)]
            if not match:
                names = ', '.join(l.artifact_label or l.checkpoint_dir for l in lineages)
                raise _not_extendable(f'no lineage {wanted}; choose one of: {names}')
            return match[0]
        if len(lineages) > 1:
            names = ', '.join(l.artifact_label or l.checkpoint_dir for l in lineages)
            raise _not_extendable(f'the outputs hold several training histories; set lineage to one of: {names}')
        return lineages[0]

    # ------------------------------------------------------------------ imports

    def find(self, id: str) -> Run | None:
        return self._store.get(id)

    async def validate_inputs(self, inputs: dict[str, Any]) -> None:
        """Checks a run definition as `create` does, resolving each reference's store."""
        await self._validate_inputs(inputs)

    def results_at(self, destination: str | None, id: str) -> dict[str, str]:
        return self._results_at(destination, id)

    async def provenance(self, run: Run) -> dict[str, Any] | None:
        return await self._provenance(run)

    async def add_imported(self, run: Run) -> Run:
        """Stores a finished run whose outputs an import published, and records its
        publication and clade from the provenance.json the import wrote. Its saved configs
        are locked, as a started run's are: they're what the run was trained with."""
        self._store.insert(run)

        def lock(r: Run) -> Run | None:
            saved = [e['configId'] for e in config_entries(r['config']) if 'configId' in e]
            if missing := self._configs.lock_for_run(saved, r['id']):
                raise RuntimeError(f'saved configs {", ".join(missing)} do not exist')
            return None

        self._store.update(run['id'], lock)
        await self._record_publication(run['id'])
        return self._store.get(run['id']) or run

    # ---------------------------------------------------- publication and clades

    def _awaits_publication(self, run: Run) -> bool:
        return (
            run['execution']['state'] in TERMINAL_STATES and self._incremental(run) and 'publication' not in run
        )

    async def _record_publication(self, id: str) -> None:
        """Records a finished incremental run's provenance summary on it, and rewrites
        the record of its clade. Retried by `reconcile` while storage is unreachable."""
        run = self._store.get(id)
        if not run or not self._awaits_publication(run):
            return
        try:
            provenance = await self._provenance(run)
            publication = ws.summarize(provenance) if provenance else {'state': 'missing'}
        except ValueError as err:
            publication = {'state': 'invalid', 'error': _message(err)}
        except Exception:
            log.exception('reading the provenance of run %s failed', id)
            return
        publication['checkedAt'] = now()

        def record(r: Run) -> Run | None:
            if 'publication' in r:
                return None
            r['publication'] = publication  # type: ignore[typeddict-item]
            return r

        self._store.update(id, record)
        if clade := publication.get('clade'):
            await self._write_clade(clade)
        await self._bundle_published_lineages(id)

    async def _write_clade(self, clade: str) -> None:
        """Writes `clades/<anchor>/clade.json` under the anchor's results root, which
        the trainer reads to prefetch the caches the clade uses."""
        members = [r for r in self._store.list_clade(clade) if r.get('publication', {}).get('state') == 'published']
        if not members:
            return
        anchor = next((r for r in members if r['id'] == clade), members[0])
        try:
            store, bucket, root = ws.parse_store_id(anchor['workspace']['results'])  # type: ignore[typeddict-item]
            key = f'{root}{ws.CLADES_DIR}{clade}/{ws.CLADE_RECORD}'
            body = json.dumps(ws.clade_record(clade, members), indent=2) + '\n'
            await self._storage.put_object(store, bucket, key, body, 'application/json')
        except Exception:
            log.exception('writing the record of clade %s failed', clade)

    def clade(self, principal: Principal, id: str) -> dict[str, Any]:
        """The clade run `id` belongs to: its anchor, published members and the caches they use."""
        run = self.get(principal, id)
        clade = (run.get('publication') or {}).get('clade')
        members = [r for r in self._store.list_clade(clade) if r['publication'].get('state') == 'published'] if clade else []
        if not members:
            raise ApiError(404, 'not_found', 'The run belongs to no clade: it has no published incremental outputs')
        return ws.clade_record(clade, members)

    # ---------------------------------------------------------------- results

    def collect(self, principal: Principal, id: str) -> Run:
        self.get(principal, id)

        def mark(r: Run) -> Run | None:
            if r['resultsListing']['collecting']:
                return None
            r['resultsListing']['collecting'] = True
            return r

        run = self._store.update(id, mark)
        assert run is not None
        self._background(f'collect:{id}', lambda: self._collect_results(id))
        return run

    async def _collect_results(self, id: str) -> None:
        run = self._store.get(id)
        if not run:
            return
        store, bucket, prefix = self._results_store(run), run['results']['bucket'], run['results']['prefix']
        try:
            listing = await self._storage.list(store, bucket, prefix, MAX_RESULT_OBJECTS)
        except Exception as err:
            log.exception('collecting results failed for run %s', id)

            def failed(r: Run) -> Run:
                r['resultsListing']['collecting'] = False
                r['resultsListing']['error'] = f'Listing results failed: {_message(err)}'
                return r

            self._store.update(id, failed)
            return

        objects = []
        for o in listing.objects:
            if not o.key.startswith(prefix) or len(o.key) <= len(prefix):
                continue
            obj: dict[str, Any] = {'key': o.key, 'path': o.key[len(prefix) :], 'size': o.size}
            if o.last_modified:
                obj['lastModified'] = iso(o.last_modified)
            if o.etag:
                obj['etag'] = o.etag
            objects.append(obj)

        def done(r: Run) -> Run:
            r['resultsListing'] = {
                'collecting': False,
                'collectedAt': now(),
                'truncated': listing.truncated,
                'objects': objects,  # type: ignore[typeddict-item]
            }
            return r

        self._store.update(id, done)

    def results(self, principal: Principal, id: str) -> dict[str, Any]:
        run = self.get(principal, id)
        store, bucket, prefix = self._results_store(run), run['results']['bucket'], run['results']['prefix']
        ttl = self._config.presign_ttl_seconds
        expires_at = from_epoch(time.time() + ttl)
        listing = run['resultsListing']
        return {
            'runId': id,
            'store': store,
            'bucket': bucket,
            'prefix': prefix,
            'collecting': listing['collecting'],
            'collectedAt': listing.get('collectedAt'),
            'truncated': listing['truncated'],
            'error': listing.get('error'),
            'objects': [
                {**o, 'url': self._storage.presign_get(store, bucket, o['key'], ttl), 'expiresAt': expires_at}
                for o in listing['objects']
                if o['key'].startswith(prefix)
            ],
        }

    def reset_interrupted_work(self) -> None:
        """Clears flags for background work that was lost in a restart."""

        def clear(r: Run) -> Run:
            r['resultsListing']['collecting'] = False
            return r

        for id in self._store.list_collecting():
            self._store.update(id, clear)

        # Bundles whose build a restart interrupted: request them again to rebuild.
        def interrupted(r: Run) -> Run | None:
            building = [b for b in r.get('bundles', []) if b['state'] == 'building']  # type: ignore[typeddict-item]
            for b in building:
                b.update(state='failed', error='interrupted by a server restart; request the bundle again', finishedAt=now())
            return r if building else None

        for id in self._store.list_bundling():
            self._store.update(id, interrupted)

        # Runs that failed before 0.6.1 only because SkyPilot couldn't place them.
        def unplaced(r: Run) -> Run | None:
            ex = r['execution']
            if ex['state'] != 'failed' or ex.get('skyStatus') not in UNPLACED_SKY_STATUSES or 'startedAt' in ex:
                return None
            if (r.get('publication') or {}).get('state', 'missing') != 'missing':
                return None
            ex['state'] = 'unscheduled'
            r.pop('publication', None)  # type: ignore[misc]
            return r

        for run in self._store.list_failed():
            self._store.update(run['id'], unplaced)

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
