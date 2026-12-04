"""Extending a finished run: finding its resumable checkpoints and generating the
config overlay that makes the trainer fork from or continue one of them.

A run's workspace is its working copy of the input dataset, into which the trainer
wrote its checkpoints, reports and resolved configs. With a full workspace the job
uploads all of it to `outputs/dataset/`, and a child uses that prefix as its dataset.
With an incremental one (see workspace.py) `outputs/provenance.json` lists every file
and where it is stored, and a child names the parent run instead. Either way the child
gets the parent's config layers and one generated overlay, layered last.

This is the only part of the workbench that knows the giskard-trainer's JEPA
layout and config keys (see docs/jepa_run_extension.md and docs/run_extension.md):

- `branches/<label>_jepa_k<K>.refresh_checkpoints/jepa.resume_epoch_NNNN.ckpt`:
  end-of-epoch training state, one per epoch; `jepa.resume.latest.ckpt` is the newest.
- `.../jepa.taxonomy_selected_epoch_NNNN.ckpt`: written when the prototypes froze.
- `runs/<run name>/branch/resolved_jepa_config.json`: the effective JEPA config
  (`artifact_label`, `num_branches`, `epochs`, `prototype_stabilization`).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import yaml

from ..storage import ObjectStorage

log = logging.getLogger(__name__)

# The prefix, under a run's outputs prefix, of the dataset the trainer wrote.
DATASET_DIR = 'dataset/'

# First line of every generated overlay; used to recognise (and replace) it when a
# child is itself extended.
OVERLAY_MARK = '# giskard-wb-api extension overlay: '

# Forking needs the trainer's resume migration (giskard-trainer 0.6.1).
FORK_TRAINER = 'giskard_trainer'
FORK_MIN_VERSION = (0, 6, 1)

_CHECKPOINT_DIR_RE = re.compile(r'^(?P<dir>[^/]+)\.refresh_checkpoints/$')
_RESUME_RE = re.compile(r'^jepa\.resume_epoch_(?P<epoch>\d+)\.ckpt$')
_FROZEN_RE = re.compile(r'^jepa\.taxonomy_selected_epoch_(?P<epoch>\d+)\.ckpt$')
_LATEST = 'jepa.resume.latest.ckpt'
_RESOLVED_CONFIG = 'branch/resolved_jepa_config.json'
_MAX_CONFIG_BYTES = 4 * 1024 * 1024
_PAGE = 1000
# A trainer-safe name: used for directories and as a config value.
NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$')


class NotExtendable(Exception):
    """The parent's outputs don't support the requested extension (message says why)."""


@dataclass
class Checkpoint:
    epoch: int
    path: str  # relative to the dataset root
    size: int


@dataclass
class Lineage:
    """One JEPA training history in a dataset: one refresh-checkpoint directory."""

    checkpoint_dir: str  # e.g. 'j40d_jepa_k6' (the directory without '.refresh_checkpoints')
    checkpoints: list[Checkpoint] = field(default_factory=list)
    latest: Checkpoint | None = None
    freeze_epoch: int | None = None
    # From the resolved config of the run that wrote this directory; None if not found.
    artifact_label: str | None = None
    run_name: str | None = None
    epochs: int | None = None
    min_moving_epochs: int | None = None
    max_moving_epochs: int | None = None
    # Whether the run being inspected trained this history itself (wrote any of its
    # checkpoints), as opposed to inheriting it from an ancestor; None if unknown.
    own: bool | None = None

    def view(self) -> dict[str, Any]:
        return _without_none(
            {
                'checkpointDir': self.checkpoint_dir,
                'artifactLabel': self.artifact_label,
                'runName': self.run_name,
                'epochs': self.epochs,
                'minMovingEpochs': self.min_moving_epochs,
                'maxMovingEpochs': self.max_moving_epochs,
                'freezeEpoch': self.freeze_epoch,
                'own': self.own,
                'latest': {'path': self.latest.path, 'size': self.latest.size} if self.latest else None,
                'checkpoints': [
                    {'epoch': c.epoch, 'path': c.path, 'size': c.size, 'forkable': self.forkable(c.epoch)}
                    for c in self.checkpoints
                ],
            }
        )

    def forkable(self, epoch: int) -> bool:
        """Only training states from before the prototypes froze can be forked."""
        return self.artifact_label is not None and (self.freeze_epoch is None or epoch < self.freeze_epoch)

    def checkpoint(self, epoch: int) -> Checkpoint | None:
        return next((c for c in self.checkpoints if c.epoch == epoch), None)


def _without_none(values: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}


async def _list_level(storage: ObjectStorage, store: str, bucket: str, prefix: str):
    """Every folder and object one level under `prefix`, across pages."""
    folders, objects, cursor = [], [], None
    while True:
        page = await storage.list_dir(store, bucket, prefix, _PAGE, cursor)
        folders += page.folders
        objects += page.objects
        cursor = page.cursor
        if not cursor:
            return folders, objects


async def inspect_dataset(storage: ObjectStorage, store: str, bucket: str, root: str) -> list[Lineage]:
    """The JEPA training histories in the full dataset at `root` (a prefix ending in '/')."""
    entries: list[tuple[str, int]] = []
    folders, _ = await _list_level(storage, store, bucket, f'{root}branches/')
    for folder in folders:
        if _CHECKPOINT_DIR_RE.match(folder[len(f'{root}branches/') :]):
            _, objects = await _list_level(storage, store, bucket, folder)
            entries += [(o.key[len(root) :], o.size) for o in objects]
    run_folders, _ = await _list_level(storage, store, bucket, f'{root}runs/')
    run_names = [f[len(f'{root}runs/') :].rstrip('/') for f in run_folders]

    async def read(path: str) -> str | None:
        return await storage.get_text(store, bucket, root + path, _MAX_CONFIG_BYTES)

    return await _lineages(entries, run_names, read)


async def inspect_files(
    files: dict[str, int], read: Callable[[str, int], Awaitable[str | None]]
) -> list[Lineage]:
    """The JEPA training histories in a workspace given by its inventory (path -> size).
    `read(path, max_bytes)` returns a file's text, or None if it can't be found."""
    run_names = sorted(
        {p.split('/')[1] for p in files if p.count('/') == 3 and p.startswith('runs/') and p.endswith('/' + _RESOLVED_CONFIG)}
    )
    return await _lineages(list(files.items()), run_names, lambda path: read(path, _MAX_CONFIG_BYTES))


async def _lineages(
    entries: list[tuple[str, int]], run_names: list[str], read: Callable[[str], Awaitable[str | None]]
) -> list[Lineage]:
    lineages: dict[str, Lineage] = {}
    for path, size in entries:
        parts = path.split('/')
        if len(parts) != 3 or parts[0] != 'branches' or not (m := _CHECKPOINT_DIR_RE.match(parts[1] + '/')):
            continue
        lineage = lineages.setdefault(m['dir'], Lineage(m['dir']))
        name = parts[2]
        if r := _RESUME_RE.match(name):
            lineage.checkpoints.append(Checkpoint(int(r['epoch']), path, size))
        elif f := _FROZEN_RE.match(name):
            lineage.freeze_epoch = int(f['epoch'])
        elif name == _LATEST:
            lineage.latest = Checkpoint(0, path, size)
    lineages = {k: l for k, l in lineages.items() if l.checkpoints or l.latest}
    for lineage in lineages.values():
        lineage.checkpoints.sort(key=lambda c: c.epoch)

    # Match each history to the resolved config of the run that wrote it.
    for run_name in run_names:
        try:
            text = await read(f'runs/{run_name}/{_RESOLVED_CONFIG}')
            resolved = json.loads(text) if text else None
        except ValueError:
            log.warning('unreadable resolved config of %s', run_name)
            continue
        if not isinstance(resolved, dict):
            continue
        label, k = resolved.get('artifact_label'), resolved.get('num_branches')
        lineage = lineages.get(f'{label}_jepa_k{k}')
        if not lineage or not isinstance(label, str):
            continue
        stabilization = resolved.get('prototype_stabilization') or {}
        lineage.artifact_label = label
        lineage.run_name = run_name
        lineage.epochs = _int(resolved.get('epochs'))
        lineage.min_moving_epochs = _int(stabilization.get('min_moving_epochs'))
        lineage.max_moving_epochs = _int(stabilization.get('max_moving_epochs'))
    return sorted(lineages.values(), key=lambda l: l.checkpoint_dir)


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def is_overlay(entry: dict[str, Any], mode: str | None = None) -> bool:
    """True for a config entry generated here (of the given mode, if set)."""
    value = entry.get('value')
    if entry.get('format') != 'yaml' or not isinstance(value, str) or not value.startswith(OVERLAY_MARK):
        return False
    return mode is None or value.startswith(f'{OVERLAY_MARK}{mode}')


def _overlay(mode: str, summary: str, body: dict[str, Any]) -> str:
    return f'{OVERLAY_MARK}{mode}\n# {summary}\n' + yaml.safe_dump(body, sort_keys=False)


def _unique(base: str, taken: set[str]) -> str:
    if base not in taken:
        return base
    n = 2
    while f'{base}_{n}' in taken:
        n += 1
    return f'{base}_{n}'


@dataclass
class ForkPlan:
    overlay: str
    record: dict[str, Any]


def plan_fork(
    lineages: list[Lineage],
    lineage: Lineage,
    epoch: int,
    more_epochs: int,
    *,
    parent_run_id: str,
    artifact_label: str | None = None,
    run_name: str | None = None,
    max_moving_epochs: int | None = None,
) -> ForkPlan:
    """The overlay that forks `lineage` from the end of `epoch` with `more_epochs`
    further moving-target epochs, following docs/jepa_run_extension.md.

    The child keeps moving prototypes until epoch E+N+1 at least (`min_moving_epochs`).
    Its `max_moving_epochs` and total `epochs` move by the same amount, preserving the
    parent's window for reaching stability and its Phase C allowance after it.
    """
    if lineage.artifact_label is None or lineage.min_moving_epochs is None or lineage.max_moving_epochs is None:
        raise NotExtendable(
            f'no resolved config was found for {lineage.checkpoint_dir}, so its moving-epoch window is unknown'
        )
    checkpoint = lineage.checkpoint(epoch)
    if checkpoint is None:
        available = ', '.join(str(c.epoch) for c in lineage.checkpoints) or 'none'
        raise NotExtendable(f'{lineage.checkpoint_dir} has no checkpoint for epoch {epoch} (available: {available})')
    if not lineage.forkable(epoch):
        raise NotExtendable(
            f'the prototypes of {lineage.checkpoint_dir} froze at epoch {lineage.freeze_epoch}; '
            f'fork from an epoch before {lineage.freeze_epoch}'
        )

    min_moving = epoch + more_epochs + 1
    shift = min_moving - lineage.min_moving_epochs
    max_moving = max_moving_epochs if max_moving_epochs is not None else lineage.max_moving_epochs + shift
    if max_moving < min_moving:
        raise NotExtendable(f'maxMovingEpochs ({max_moving}) must be at least {min_moving} (fromEpoch + moreEpochs + 1)')
    after_window = (lineage.epochs or 0) - lineage.max_moving_epochs
    total_epochs = max_moving + max(after_window, 1)

    taken_labels = {l.artifact_label for l in lineages if l.artifact_label} | {
        l.checkpoint_dir.rsplit('_jepa_k', 1)[0] for l in lineages
    }
    taken_runs = {l.run_name for l in lineages if l.run_name}
    label = artifact_label or _unique(f'{lineage.artifact_label}_plus{more_epochs}', taken_labels)
    name = run_name or _unique(f'{lineage.run_name or lineage.artifact_label}_plus{more_epochs}', taken_runs)
    if label in taken_labels:
        raise NotExtendable(f'artifact label {label} is already used in this dataset')
    if name in taken_runs:
        raise NotExtendable(f'run name {name} is already used in this dataset')

    body = {
        'run': {'name': name},
        'runtime': {'jepa_only': True},
        'branches': {
            'jepa': {
                'artifact_label': label,
                'resume_mode': 'migrate',
                'epochs': total_epochs,
                'prototype_stabilization': {'min_moving_epochs': min_moving, 'max_moving_epochs': max_moving},
                'phase_c': {'resume_from': checkpoint.path},
            }
        },
    }
    summary = f'fork run {parent_run_id} {lineage.artifact_label} at epoch {epoch}, +{more_epochs} moving epochs'
    record = {
        'mode': 'fork',
        'parentRunId': parent_run_id,
        'parentArtifactLabel': lineage.artifact_label,
        'checkpoint': checkpoint.path,
        'fromEpoch': epoch,
        'moreEpochs': more_epochs,
        'artifactLabel': label,
        'runName': name,
        'minMovingEpochs': min_moving,
        'maxMovingEpochs': max_moving,
        'epochs': total_epochs,
    }
    return ForkPlan(_overlay('fork', summary, body), record)


def plan_continue(lineages: list[Lineage], *, parent_run_id: str) -> ForkPlan:
    """The overlay that resumes the parent's own training from its newest checkpoint.

    The trainer picks `jepa.resume.latest.ckpt` of the artifact label the parent's
    configs give, so the overlay names no label.
    """
    if not any(l.latest for l in lineages):
        raise NotExtendable('the parent wrote no jepa.resume.latest.ckpt, so there is nothing to continue')
    body = {'branches': {'jepa': {'resume_mode': 'exact', 'phase_c': {'resume_from': 'auto'}}}}
    record = {'mode': 'continue', 'parentRunId': parent_run_id}
    return ForkPlan(_overlay('continue', f'continue run {parent_run_id} from its latest checkpoint', body), record)


def trainer_version(key: str) -> tuple[str, tuple[int, ...]] | None:
    """(distribution, numeric version) from a wheel key, e.g. ('giskard_trainer', (0, 6, 1))."""
    parts = key.rsplit('/', 1)[-1].split('-')
    if len(parts) < 2:
        return None
    m = re.match(r'^(\d+(?:\.\d+)*)', parts[1])
    return (parts[0].lower(), tuple(int(p) for p in m[1].split('.'))) if m else None
