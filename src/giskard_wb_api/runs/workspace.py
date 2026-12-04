"""Incremental training workspaces (giskard-trainer 0.7.1+, docs/lambda_workspace.md).

In an incremental run the trainer stages its own inputs and publishes only its new
files. It does all storage I/O through the job's file-operation executable, and it
addresses each location by a **store id**, `<store>:<bucket>[/<prefix>]`, that is
recorded in provenance and so must mean the same on every node:

- base: the run's dataset prefix, which must hold a sealed `trainer-artifacts.json`;
- results: the root of the results location, under which the trainer writes
  `runs/<id>/...` and reads `clades/<anchor>/clade.json`. So a results location's
  prefix must end in `runs/`;
- cache: `cache/<base store>/<base bucket>/<base prefix>/` under that root, the cache store
  of that one base. The trainer keys a cache store by dataset fingerprint only, and two
  bases can share a fingerprint (same vroot.h5) yet hold different caches under the same
  names, so each base gets its own store and never sees another base's caches.

A run gets an incremental workspace when its trainer is giskard_trainer 0.7.1 or newer,
its dataset is a sealed prefix and its results location has the layout above. Every
other run keeps the full workspace: the job downloads the whole dataset and uploads the
whole output directory.
"""

from __future__ import annotations

import re
from typing import Any

from .extension import trainer_version

TRAINER = 'giskard_trainer'
MIN_VERSION = (0, 7, 1)
# The first version with --publish-caches-early: each finished cache is published as soon as
# it is built, so a run that is stopped or killed still leaves its caches to the next one.
EARLY_CACHE_VERSION = (0, 7, 2)
# The first version that publishes indexed archives (checkpoint windows, final state, reports,
# logs) and so the first that can continue or fork a run published that way.
ARCHIVE_VERSION = (0, 9, 0)
MANIFEST = 'trainer-artifacts.json'
PROVENANCE = 'provenance.json'
RUNS_DIR = 'runs/'
CACHE_DIR = 'cache/'
CLADES_DIR = 'clades/'
CLADE_RECORD = 'clade.json'

_STORE_ID_RE = re.compile(r'^([a-z][a-z0-9_]{0,31}):([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])(?:/(.+))?$')


def cache_prefix(root: str, store: str, bucket: str, prefix: str) -> str:
    """The prefix, under the results root, of the cache store of the base `store:bucket/prefix`."""
    return f'{root}{CACHE_DIR}{store}/{bucket}/{prefix.strip("/")}/'


def store_id(store: str, bucket: str, prefix: str = '') -> str:
    """`<store>:<bucket>[/<prefix>]`, the prefix without its trailing '/'."""
    prefix = prefix.strip('/')
    return f'{store}:{bucket}/{prefix}' if prefix else f'{store}:{bucket}'


def parse_store_id(value: str) -> tuple[str, str, str]:
    """(store, bucket, prefix) of a store id; the prefix is '' or ends in '/'."""
    m = _STORE_ID_RE.match(value)
    if not m:
        raise ValueError(f'invalid store id: {value!r}')
    prefix = (m[3] or '').strip('/')
    return m[1], m[2], f'{prefix}/' if prefix else ''


def supports(trainer: dict[str, Any]) -> bool:
    """Whether the trainer wheel can run an incremental workspace."""
    version = trainer_version(trainer['key'])
    return (
        trainer.get('entrypoint', TRAINER) == TRAINER
        and version is not None
        and version[0] == TRAINER
        and version[1] >= MIN_VERSION
    )


def publishes_caches_early(trainer: dict[str, Any]) -> bool:
    """Whether the trainer can publish each cache as soon as it is built."""
    version = trainer_version(trainer['key'])
    return supports(trainer) and version is not None and version[1] >= EARLY_CACHE_VERSION


def reads_archives(trainer: dict[str, Any]) -> bool:
    """Whether the trainer can stage a parent published as indexed archives."""
    version = trainer_version(trainer['key'])
    return supports(trainer) and version is not None and version[1] >= ARCHIVE_VERSION


def logical_files(index: dict[str, Any]) -> dict[str, int]:
    """Path -> size of every file of a published workspace, from its provenance or inventory.

    Since giskard_trainer 0.9.0 most files are members of indexed tar archives:
    `files[archive].members[path]` gives a member's size, SHA-256 and offset, and
    `archiveMembers[path]` the archive currently holding each path. Members are listed by
    their own paths; the archives themselves are left out."""
    files = index.get('files') or {}
    out = {p: e.get('size', 0) for p, e in files.items() if isinstance(e, dict) and 'members' not in e}
    for path, archive in (index.get('archiveMembers') or {}).items():
        member = ((files.get(archive) or {}).get('members') or {}).get(path)
        if isinstance(member, dict):
            out[path] = member.get('size', 0)
    return out


def own_files(index: dict[str, Any], run_id: str) -> set[str]:
    """Paths of a published workspace whose bytes the run `run_id` wrote: loose files it
    published, and members of archives it published."""
    files = index.get('files') or {}

    def mine(entry: Any) -> bool:
        return isinstance(entry, dict) and (entry.get('from') or {}).get('run') == run_id

    out = {p for p, e in files.items() if mine(e) and 'members' not in e}
    out |= {p for p, a in (index.get('archiveMembers') or {}).items() if mine(files.get(a))}
    return out


def results_root(run: dict[str, Any]) -> str | None:
    """The prefix the trainer's results store id must name, or None if the run's results
    prefix isn't `<root>runs/<id>/outputs/`."""
    suffix = f'{RUNS_DIR}{run["id"]}/outputs/'
    prefix = run['results']['prefix']
    return prefix[: -len(suffix)] if prefix.endswith(suffix) else None


def resolve(provenance: dict[str, Any], path: str) -> tuple[str, str, str] | None:
    """(store, bucket, key) holding the bytes of a file of a published workspace."""
    entry = provenance.get('files', {}).get(path)
    origin = entry.get('from') if isinstance(entry, dict) else None
    if not isinstance(origin, dict) or len(origin) != 1:
        return None
    (kind, value), = origin.items()
    if not isinstance(value, str):
        return None
    try:
        if kind in ('base', 'cache'):
            store, bucket, prefix = parse_store_id(value)
            return store, bucket, prefix + path
        if kind == 'run':
            store, bucket, root = parse_store_id(provenance['results'])
            return store, bucket, f'{root}{RUNS_DIR}{value}/outputs/dataset/{path}'
    except (KeyError, ValueError):
        return None
    return None


def summarize(provenance: dict[str, Any]) -> dict[str, Any]:
    """What the server keeps on the run from its published provenance.json."""
    caches = provenance.get('caches') or {}
    return {
        'state': 'published',
        'clade': provenance.get('clade'),
        'parent': provenance.get('parent'),
        'depth': provenance.get('depth'),
        'datasetFingerprint': provenance.get('datasetFingerprint'),
        'base': provenance.get('base'),
        'cache': provenance.get('cache'),
        'exitCode': provenance.get('exitCode'),
        'uploaded': provenance.get('uploaded'),
        'caches': {'hit': list(caches.get('hit') or []), 'built': list(caches.get('built') or [])},
        'cacheConflicts': list(provenance.get('cacheConflicts') or []),
        'lineages': list(provenance.get('lineages') or []),
        'environment': provenance.get('environment'),
        'anchorEnvironment': provenance.get('anchorEnvironment'),
        # 'archives' once any of the workspace's files are archive members (trainer 0.9.0+).
        'layout': 'archives' if provenance.get('archiveMembers') else 'files',
    }


def clade_record(clade: str, members: list[dict[str, Any]]) -> dict[str, Any]:
    """The `clades/<anchor>/clade.json` record of a clade, from its published members
    (runs with a `publication`), anchor first. The trainer reads `id`,
    `datasetFingerprint` and `cachesUsed`; the rest is the clade's history."""
    members = sorted(members, key=lambda r: (r['publication'].get('depth') or 0, r['createdAt']))
    anchor = next((r for r in members if r['id'] == clade), None)
    caches: set[str] = set()
    for r in members:
        used = r['publication'].get('caches') or {}
        caches.update(used.get('hit') or [])
        caches.update(used.get('built') or [])
    pub = (anchor or members[0])['publication']
    return {
        'version': 1,
        'id': clade,
        'name': anchor['name'] if anchor else None,
        'datasetFingerprint': pub.get('datasetFingerprint'),
        'base': pub.get('base'),
        'cache': pub.get('cache'),
        'environment': pub.get('anchorEnvironment') or pub.get('environment'),
        'members': [_member(r) for r in members],
        'cachesUsed': sorted(caches),
    }


def _member(run: dict[str, Any]) -> dict[str, Any]:
    pub = run['publication']
    ext = run.get('extension') or {}
    member = {
        'runId': run['id'],
        'name': run['name'],
        'parent': pub.get('parent'),
        'depth': pub.get('depth'),
        'mode': ext.get('mode') or ('anchor' if pub.get('parent') is None else 'derived'),
        'state': run['execution']['state'],
        'exitCode': pub.get('exitCode'),
        'lineages': pub.get('lineages') or [],
    }
    for key in ('fromEpoch', 'moreEpochs', 'artifactLabel', 'runName'):
        if key in ext:
            member[key] = ext[key]
    return member
