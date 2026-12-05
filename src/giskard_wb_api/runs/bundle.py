"""Model bundles: the files a host needs to use a published JEPA model, e.g. to run the
prototype report (docs/model_bundles.md, after the trainer's
docs/jepa_prototype_report_restore.md).

A bundle is a list of logical, dataset-relative files. Each one is resolved through the
run's provenance to the object that holds its bytes: a loose file, or a byte range of an
indexed tar archive (trainer 0.9.0+), owned by the run, an ancestor, the base or the cache
store. The server streams the files, each checked against its SHA-256, into one tar in
the configured bundle location: only the needed members of a checkpoint window are read.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import random
import re
import tarfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, BinaryIO, Literal

from . import workspace as ws

History = Literal['none', 'sampled', 'all']
HISTORIES: tuple[History, ...] = ('none', 'sampled', 'all')

# Small files of a lineage that the report or a reader of the model uses, if published.
_LINEAGE_FILES = (
    '{stem}.split_manifest.json',
    '{stem}.split_manifest.npz',
    '{stem}.brancher.pt.trainer/metrics.jsonl',
    '{stem}.brancher_summary.json',
    '{stem}.brancher.pt.verification.json',
    '{stem}.prototype_semantics.json',
    '{stem}.prototype_calibration.json',
)
_RUN_FILES = ('runs/{name}/branch/brancher_artifact_manifest.json', 'runs/{name}/run_manifest.json')
_CACHE_DIR = 'context_cache/'
_RESUME = re.compile(r'jepa\.resume_epoch_(\d+)\.ckpt')
# A prototype refresh leaves pre/post-refresh checkpoints and a refresh/epoch_NNNN/ folder.
# The epoch in a numbered checkpoint's name (resume, pre/post refresh, freeze candidate, …).
_NUMBERED = re.compile(r'[^/]*_epoch_(\d+)\.ckpt')
_REFRESH = re.compile(r'jepa\.(?:pre|post)_refresh_epoch_(\d+)\.ckpt|refresh/epoch_(\d+)/.*')
# Checkpoints and HDF5 caches compress little; a high level would only cost CPU.
_GZIP_LEVEL = 6


class BundleError(Exception):
    """The bundle can't be assembled (message says why)."""


Pick = Literal['last', 'random', 'median']
DEFAULT_METRIC = 'val_alignment_loss'
# The per-epoch metrics a training run writes (one JSON object per epoch, with `epoch`).
EPOCH_METRICS = 'runs/{name}/branch/jepa_metrics.jsonl'


@dataclass(frozen=True)
class Sampling:
    """Which resume checkpoint a sampled history keeps from each refresh interval.

    - `margin`: only epochs more than `margin` epochs from both refreshes are eligible (the
      states right next to a refresh can be unrepresentative); if none are, all are.
    - `pick`: `last`, the last eligible epoch; `random`, one drawn with `seed` (the same
      seed gives the same draw); `median`, the one whose `metric` in the training run's
      `jepa_metrics.jsonl` is the (lower) median of the eligible epochs."""

    pick: Pick = 'last'
    margin: int = 0
    seed: int = 0
    metric: str = DEFAULT_METRIC

    def view(self) -> dict[str, Any]:
        out: dict[str, Any] = {'pick': self.pick, 'margin': self.margin}
        if self.pick == 'random':
            out['seed'] = self.seed
        if self.pick == 'median':
            out['metric'] = self.metric
        return out

    def tag(self) -> str:
        """For bundle names: '' for the default, else e.g. '-median-m1'."""
        parts = []
        if self.pick == 'random':
            parts.append(f'random{self.seed}')
        elif self.pick == 'median':
            parts.append('median' if self.metric == DEFAULT_METRIC else f'median.{self.metric}')
        if self.margin:
            parts.append(f'm{self.margin}')
        return ''.join('-' + p for p in parts)


def epoch_metric(text: str, metric: str) -> dict[int, float]:
    """Epoch -> value of `metric` from a jepa_metrics.jsonl (later records win)."""
    out: dict[int, float] = {}
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        epoch, value = record.get('epoch'), record.get(metric)
        if isinstance(epoch, int) and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            out[epoch] = float(value)
    return out


@dataclass(frozen=True)
class Segment:
    """A lineage's part of a training path: its checkpoints through epoch `through`, the
    epoch a descendant forked from (None for the chosen lineage itself: all of them)."""

    stem: str
    through: int | None = None
    run_name: str | None = None  # the training run that wrote it (for its epoch metrics)

    def holds(self, epoch: int) -> bool:
        return self.through is None or epoch <= self.through


@dataclass
class BundleFile:
    path: str  # dataset-relative, where the file goes
    size: int
    sha256: str
    store: str
    bucket: str
    key: str  # the object holding the bytes
    owner: dict[str, str]  # provenance `from` of that object
    first: int | None = None  # byte range within an archive, inclusive
    last: int | None = None
    archive: str | None = None  # the archive's dataset-relative path
    source: str | None = None  # the logical path it was published at, if placed elsewhere

    def view(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            'path': self.path,
            'size': self.size,
            'sha256': self.sha256,
            'object': f'{self.store}:{self.bucket}/{self.key}',
            'from': self.owner,
        }
        if self.source is not None:
            out['source'] = self.source
        if self.archive is not None:
            out |= {'archive': self.archive, 'range': [self.first, self.last]}
        return out


def plan(
    provenance: dict[str, Any],
    stem: str,
    training_name: str | None,
    *,
    history: History = 'none',
    dataset: bool = False,
    caches: bool = False,
    ancestors: tuple[Segment, ...] = (),
    sampling: Sampling = Sampling(),
    metrics: dict[int, float] | None = None,
) -> list[BundleFile]:
    """The files of the bundle for lineage `stem` (e.g. 'j41a_jepa_k6').

    - Always: the brancher, and the lineage's split manifests, recorder metrics, summary,
      verification and prototype semantics/calibration, plus the training run's artifact
      and run manifests (`training_name`), each if published.
    - `history='sampled'`: one numbered resume checkpoint between successive prototype
      refreshes (`sampled_history`), enough for the report's PC history at a fraction of
      the size (docs/jepa_checkpoint_retention_for_pc_history.md). `sampling` says which one;
      `metrics` (epoch -> value) is needed for `pick='median'`.
    - `history='all'`: every checkpoint of the lineage (`<stem>.refresh_checkpoints/*.ckpt`).
    - `ancestors` (with a history): the same selection over the training path back to the
      clade anchor, i.e. each ancestor lineage's checkpoints up to the epoch its descendant
      forked from (nearest first). They are placed in `stem`'s checkpoint directory, where
      the report discovers checkpoints, each recording its published path as `source`.
    - `dataset`: the base's files other than its context caches (`vroot.h5`, `meta.json`,
      `source/…`).
    - `caches`: the context caches the run hit or built.
    """
    files = ws.logical_files(provenance)
    brancher = f'branches/{stem}.brancher.pt'
    if brancher not in files:
        raise BundleError(f'the run published no {brancher}')
    wanted = [brancher] + [p for t in _LINEAGE_FILES if (p := 'branches/' + t.format(stem=stem)) in files]
    if training_name:
        wanted += [p for t in _RUN_FILES if (p := t.format(name=training_name)) in files]
    # Checkpoints from an ancestor's directory: published path -> where they go.
    moved: dict[str, str] = {}
    if history == 'all':
        prefix = checkpoint_dir(stem)
        wanted += sorted(p for p in files if p.startswith(prefix) and p.endswith('.ckpt'))
        taken = set(wanted)
        for seg in ancestors:
            for p in sorted(_numbered(files, seg)):
                dest = prefix + p[len(checkpoint_dir(seg.stem)) :]
                if dest not in taken:
                    taken.add(dest)
                    moved[p] = dest
    elif history == 'sampled':
        sample = sampled_history(files, stem, ancestors, sampling, metrics)
        if len(sample) < 2:
            what = 'training path' if ancestors else 'lineage'
            raise BundleError(
                f'the {what} has {len(sample)} resume checkpoint(s) between prototype refreshes; '
                'PC history needs at least two (use history=all)'
            )
        for p in sample.values():
            if p.startswith(checkpoint_dir(stem)):
                wanted.append(p)
            else:
                moved[p] = checkpoint_dir(stem) + p.rsplit('/', 1)[1]
    index = provenance.get('files') or {}
    if dataset:
        wanted += sorted(
            p
            for p in files
            if 'base' in ((index.get(p) or {}).get('from') or {}) and not p.startswith(_CACHE_DIR) and p != ws.MANIFEST
        )
    if caches:
        used = set((provenance.get('caches') or {}).get('hit') or []) | set((provenance.get('caches') or {}).get('built') or [])
        wanted += sorted(p for p in files if p.startswith(_CACHE_DIR) and p[len(_CACHE_DIR) :] in used)
    out = [_resolve(provenance, p) for p in dict.fromkeys(wanted)]
    for source, dest in moved.items():
        f = _resolve(provenance, source)
        f.path, f.source = dest, source
        out.append(f)
    return out


def checkpoint_dir(stem: str) -> str:
    return f'branches/{stem}.refresh_checkpoints/'


def _numbered(files: Iterable[str], seg: Segment) -> list[str]:
    """The numbered checkpoints of a segment's lineage within its epochs."""
    prefix = checkpoint_dir(seg.stem)
    return [
        p for p in files
        if p.startswith(prefix) and (m := _NUMBERED.fullmatch(p[len(prefix) :])) and seg.holds(int(m[1]))
    ]


def sampled_history(
    files: Iterable[str],
    stem: str,
    ancestors: tuple[Segment, ...] = (),
    sampling: Sampling = Sampling(),
    metrics: dict[int, float] | None = None,
) -> dict[int, str]:
    """The economical checkpoint sample for the prototype report's PC history
    (docs/jepa_checkpoint_retention_for_pc_history.md): for each interval between
    successive prototype refreshes, the last numbered resume checkpoint inside it, i.e. the
    last ordinary epoch before the next refresh. Starts after the first refresh, so every
    state has fitted prototypes, and ends at the last one. With `ancestors`, the refreshes
    and checkpoints of the whole training path form one timeline. `sampling` chooses within
    an interval (by default the last epoch, as the retention guide suggests); an interval
    without metrics for `pick='median'` falls back to the last eligible epoch.
    Epoch -> published path."""
    resume: dict[int, str] = {}
    refreshes: set[int] = set()
    segments = (Segment(stem),) + tuple(ancestors)
    files = list(files)
    for seg in segments:  # the chosen lineage's own checkpoints win
        for p in files:
            prefix = checkpoint_dir(seg.stem)
            if not p.startswith(prefix):
                continue
            rel = p[len(prefix) :]
            if (m := _RESUME.fullmatch(rel)) and seg.holds(int(m[1])):
                resume.setdefault(int(m[1]), p)
            elif (m := _REFRESH.fullmatch(rel)) and seg.holds(int(m[1] or m[2])):
                refreshes.add(int(m[1] or m[2]))
    bounds = sorted(refreshes)
    out: dict[int, str] = {}
    for start, end in zip(bounds, bounds[1:]):
        inside = sorted(e for e in resume if start < e < end)
        if inside:
            e = _pick(inside, start, end, sampling, metrics or {})
            out[e] = resume[e]
    return out


def _pick(inside: list[int], start: int, end: int, sampling: Sampling, metrics: dict[int, float]) -> int:
    eligible = [e for e in inside if e - start > sampling.margin and end - e > sampling.margin] or inside
    if sampling.pick == 'random':
        # Seeded by the interval too, so each interval's draw is independent and repeatable.
        return random.Random(f'{sampling.seed}:{start}:{end}').choice(eligible)
    if sampling.pick == 'median':
        scored = sorted((metrics[e], e) for e in eligible if e in metrics)
        if scored:
            return scored[(len(scored) - 1) // 2][1]
    return eligible[-1]


def choices(
    provenance: dict[str, Any],
    stem: str,
    training_name: str | None,
    ancestors: tuple[Segment, ...] = (),
    sampling: Sampling = Sampling(),
    metrics: dict[int, float] | None = None,
) -> dict[str, Any]:
    """What each bundle option of lineage `stem` would add: `{files, bytes}` per option
    (history ones include the default files; dataset and caches are what they add), or
    `{available: false, reason}` where it can't be built. `ancestors` describes the
    training path back to the clade anchor and, per history, the bundle that reaches it.
    Sampled histories use `sampling` (and `metrics` for a median)."""

    def size(**options: Any) -> dict[str, Any]:
        try:
            planned = plan(provenance, stem, training_name, sampling=sampling, metrics=metrics, **options)
        except BundleError as err:
            return {'available': False, 'reason': str(err)}
        return {'available': True, 'files': len(planned), 'bytes': sum(f.size for f in planned)}

    base = size()
    out: dict[str, Any] = {'history': {h: size(history=h) for h in HISTORIES}}
    logical = ws.logical_files(provenance)

    def describe(target: dict[str, Any], path: tuple[Segment, ...]) -> None:
        picked = sorted(sampled_history(logical, stem, path, sampling, metrics))
        target['epochs'] = picked
        if sampling.pick == 'median':
            # The chosen epochs' metric values; null where an interval had none.
            target['metricValues'] = [(metrics or {}).get(e) for e in picked]

    describe(out['history']['sampled'], ())
    out['sampling'] = sampling.view()
    reach: dict[str, Any] = {
        'path': [{'lineage': seg.stem, 'throughEpoch': seg.through} for seg in ancestors],
    }
    for h in ('sampled', 'all'):
        if not ancestors:
            reach[h] = {'available': False, 'reason': 'the lineage has no ancestors: it starts at the clade anchor'}
        else:
            reach[h] = size(history=h, ancestors=ancestors)
    if ancestors and reach['sampled'].get('available'):
        describe(reach['sampled'], ancestors)
    out['ancestors'] = reach
    for extra in ('dataset', 'caches'):
        full = size(**{extra: True})
        if full.get('available') and base.get('available'):
            full = {'available': True, 'files': full['files'] - base['files'], 'bytes': full['bytes'] - base['bytes']}
        out[extra] = full
    return out


def locate(provenance: dict[str, Any], path: str) -> BundleFile:
    """Where the bytes of logical file `path` are: an object, or a byte range of one."""
    return _resolve(provenance, path)


def _resolve(provenance: dict[str, Any], path: str) -> BundleFile:
    index = provenance.get('files') or {}
    archive = (provenance.get('archiveMembers') or {}).get(path)
    holder = archive or path
    entry = index.get(holder)
    where = ws.resolve(provenance, holder)
    if not isinstance(entry, dict) or where is None:
        raise BundleError(f'provenance does not say where {holder} is stored')
    owner = entry['from']
    if archive is None:
        return BundleFile(path, int(entry['size']), str(entry['sha256']), *where, owner)
    member = (entry.get('members') or {}).get(path)
    if not isinstance(member, dict):
        raise BundleError(f'{archive} does not list {path}')
    size, offset = int(member['size']), int(member['offset'])
    return BundleFile(
        path, size, str(member['sha256']), *where, owner, first=offset, last=offset + size - 1, archive=archive
    )


def report_command(stem: str, history: History) -> str:
    """The trainer command that writes the prototype report from an assembled directory."""
    command = (
        f'python -m train.prototype_report "$dest" --brancher branches/{stem}.brancher.pt '
        f'--output runs/prototype_report/{stem} --no-include-cvae'
    )
    if history == 'none':
        # Without a historical checkpoint the prototype-change section has nothing to compare.
        command += ' --config report.yaml  # report.yaml: {prototype_change_history: {enabled: false}}'
    return command


def name(
    artifact_label: str,
    run_id: str,
    history: History,
    dataset: bool,
    caches: bool,
    ancestors: bool = False,
    sampling: Sampling = Sampling(),
) -> str:
    """The bundle's file name, e.g. `j41a_plus150_plus50.43aa5d33.sampled-history.ancestors.tar.gz`."""
    flags = (
        (f'sampled-history{sampling.tag()}', history == 'sampled'), ('history', history == 'all'), ('ancestors', ancestors),
        ('dataset', dataset), ('caches', caches),
    )
    parts = [artifact_label, run_id[:8]] + [o for o, on in flags if on]
    return '.'.join(parts) + '.tar.gz'


def manifest_path(bundle_name: str) -> str:
    """Where a bundle's own description sits inside it (and after extraction)."""
    return f'bundles/{bundle_name.removesuffix(".tar.gz")}.json'


class _Verified:
    """Reads a stream, checking its size and SHA-256 when it ends."""

    def __init__(self, body, f: BundleFile):
        self._body, self._f = body, f
        self._digest, self._size = hashlib.sha256(), 0

    def read(self, n: int = -1) -> bytes:
        chunk = self._body.read(n if n is not None and n >= 0 else None)
        self._digest.update(chunk)
        self._size += len(chunk)
        return chunk

    def check(self) -> None:
        if (self._size, self._digest.hexdigest()) != (self._f.size, self._f.sha256):
            raise BundleError(f'{self._f.path} read from {self._f.key} does not match its recorded size and SHA-256')


def write_tar(out: BinaryIO, files: list[BundleFile], open_read: Callable[..., Any], manifest: dict[str, Any], bundle_name: str) -> None:
    """Writes the bundle as a gzipped tar of dataset-relative paths to `out`: each file,
    read from its object (a byte range for an archive member) and verified against its
    SHA-256, then the bundle's description at `manifest_path(bundle_name)`. Members are
    sorted and normalized (mode 0644, uid/gid 0, mtime 0, and no name or time in the gzip
    header), so the same files give the same bytes. Raises BundleError, leaving `out` incomplete, if any file doesn't match."""

    def info(path: str, size: int) -> tarfile.TarInfo:
        ti = tarfile.TarInfo(path)
        ti.size, ti.mode, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = size, 0o644, 0, 0, 0, '', ''
        return ti

    with (
        gzip.GzipFile(filename='', mode='wb', fileobj=out, mtime=0, compresslevel=_GZIP_LEVEL) as gz,
        tarfile.open(fileobj=gz, mode='w|', format=tarfile.PAX_FORMAT) as tar,
    ):
        for f in sorted(files, key=lambda f: f.path):
            body = open_read(f.store, f.bucket, f.key, f.first, f.last)
            try:
                reader = _Verified(body, f)
                try:
                    tar.addfile(info(f.path, f.size), reader)  # type: ignore[arg-type]
                except OSError as err:  # the object ended early
                    raise BundleError(f'{f.path} read from {f.key}: {err}') from None
                reader.check()
            finally:
                close = getattr(body, 'close', None)
                if close:
                    close()
        data = json.dumps(manifest, indent=2).encode()
        tar.addfile(info(manifest_path(bundle_name), len(data)), io.BytesIO(data))
