"""Run data model shared by the store, service and HTTP layer.

A run is stored and served as a JSON document (a plain dict with camelCase
keys). Optional fields are left out rather than set to None. The TypedDicts
below describe its shape.
"""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

RunState = Literal[
    'draft',
    'submitting',
    'queued',
    'running',
    'stopping',
    'stopped',
    'succeeded',
    'failed',
    'aborting',
    'aborted',
    'unscheduled',
]

# States in which a SkyPilot job may exist and must be tracked.
ACTIVE_STATES: frozenset[str] = frozenset({'submitting', 'queued', 'running', 'stopping', 'aborting'})

TERMINAL_STATES: frozenset[str] = frozenset({'stopped', 'succeeded', 'failed', 'aborted'})

# States in which a run's inputs can be edited and the run (re)started. `unscheduled`:
# SkyPilot could not place the job (no capacity), so nothing ran and it can simply be
# started again, keeping its parent, settings and history.
STARTABLE_STATES: frozenset[str] = frozenset({'draft', 'unscheduled'})

# SkyPilot statuses of a managed job that never got its compute.
UNPLACED_SKY_STATUSES: frozenset[str] = frozenset({'FAILED_PRECHECKS', 'FAILED_NO_RESOURCE'})


class ObjectRef(TypedDict):
    # Name of the configured store holding the bucket. Set by the server when a run
    # is defined; runs created before stores existed lack it (= the default store).
    store: NotRequired[str]
    bucket: str
    key: str


class TrainerSpec(ObjectRef):
    # Python module run with `python -m`; defaults to the server's convention.
    entrypoint: str


# Either {store?, bucket, prefix} or {store?, bucket, key}.
DatasetSpec = dict[str, str]

# One config entry: {format: 'json', value: {...}}, {format: 'yaml', value: '...'},
# {object: ObjectRef} or {configId: '<saved config ID>'}. A run's `config` is one entry or a list of them, applied in order.
ConfigEntry = dict[str, Any]
ConfigSpec = ConfigEntry | list[ConfigEntry]


def config_entries(spec: ConfigSpec) -> list[ConfigEntry]:
    """A run's configs as a list, in the order they are applied."""
    return list(spec) if isinstance(spec, list) else [spec]


class ComputeSpec(TypedDict):
    gpuType: str
    gpuCount: int
    maxRuntimeMinutes: NotRequired[int]


class Owner(TypedDict):
    issuer: str
    subject: str
    # Display name at creation time; informational only.
    name: NotRequired[str]


class Cancellation(TypedDict):
    requestedAt: str
    accepted: bool
    error: NotRequired[str]


class Execution(TypedDict):
    state: RunState
    # Human-readable status or error message from the last transition/check.
    message: NotRequired[str]
    lastError: NotRequired[str]
    skyJobName: NotRequired[str]
    skyRequestId: NotRequired[str]
    skyJobId: NotRequired[int]
    # Raw SkyPilot managed-job status from the last successful check.
    skyStatus: NotRequired[str]
    submittedAt: NotRequired[str]
    startedAt: NotRequired[str]
    finishedAt: NotRequired[str]
    lastCheckedAt: NotRequired[str]
    # True when the last status check failed, so `state` may be stale.
    statusUncertain: NotRequired[bool]
    stopRequestedAt: NotRequired[str]
    abortRequestedAt: NotRequired[str]
    # Outcome of the most recent cancellation call to SkyPilot.
    cancellation: NotRequired[Cancellation]


class ResultObject(TypedDict):
    key: str
    # Key relative to the run's results prefix.
    path: str
    size: int
    lastModified: NotRequired[str]
    etag: NotRequired[str]


class ResultsListing(TypedDict):
    collecting: bool
    collectedAt: NotRequired[str]
    objects: list[ResultObject]
    truncated: bool
    error: NotRequired[str]


class Extension(TypedDict):
    """How a run was derived from another by POST /api/runs/:id/extend (informational)."""

    mode: Literal['fork', 'continue']
    parentRunId: str
    # fork only:
    parentArtifactLabel: NotRequired[str]
    checkpoint: NotRequired[str]
    fromEpoch: NotRequired[int]
    moreEpochs: NotRequired[int]
    artifactLabel: NotRequired[str]
    runName: NotRequired[str]
    minMovingEpochs: NotRequired[int]
    maxMovingEpochs: NotRequired[int]
    epochs: NotRequired[int]


class Workspace(TypedDict):
    """How the job stages inputs and saves outputs, decided when the run is submitted
    (see runs/workspace.py). `full`: the job downloads the whole dataset and uploads the
    whole output directory. `incremental`: the trainer stages verified inputs and
    publishes only new files, addressing storage by these store ids."""

    mode: Literal['full', 'incremental']
    reason: NotRequired[str]  # full: why the run can't be incremental
    base: NotRequired[str]
    cache: NotRequired[str]
    results: NotRequired[str]
    publishCachesEarly: NotRequired[bool]  # trainer 0.7.2+: caches published as soon as built
    parentRun: NotRequired[str]


class Publication(TypedDict, total=False):
    """Summary of an incremental run's published outputs/provenance.json, recorded once
    the run has finished. `state` is `published`, `missing` (the job published nothing,
    e.g. it failed while staging) or `invalid`."""

    state: str
    checkedAt: str
    clade: str
    parent: str | None
    depth: int
    datasetFingerprint: str
    base: str
    cache: str
    exitCode: int
    uploaded: dict[str, Any]
    caches: dict[str, list[str]]
    cacheConflicts: list[str]
    lineages: list[dict[str, Any]]
    environment: dict[str, Any]
    anchorEnvironment: dict[str, Any]


class Run(TypedDict):
    id: str
    name: str
    owner: Owner
    createdAt: str
    updatedAt: str
    trainer: TrainerSpec
    dataset: DatasetSpec
    config: ConfigSpec
    # Supporting files placed next to the configs on the GPU node (absent = none).
    assets: NotRequired[list[ObjectRef]]
    compute: ComputeSpec
    # {store, bucket, prefix} of the run's outputs, and `location`: the id of the
    # results location it is under (absent on runs created before destinations existed).
    results: dict[str, str]
    execution: Execution
    resultsListing: ResultsListing
    # Set on runs created by extending another run.
    extension: NotRequired[Extension]
    # Set when the run is submitted.
    workspace: NotRequired[Workspace]
    # Set when an incremental run has finished.
    publication: NotRequired[Publication]
    # Set on runs created by an import (see imports/): {kind: 'import', importId}.
    origin: NotRequired[dict[str, str]]


def is_active(run: Run) -> bool:
    return run['execution']['state'] in ACTIVE_STATES
