# Model bundles: a published JEPA model as one file

Implemented in workbench 0.6.1. Code: `src/giskard_wb_api/runs/bundle.py`. It follows the trainer's
[jepa_prototype_report_restore.md](jepa_prototype_report_restore.md) and the publication format in
[lambda_workspace.md](lambda_workspace.md).

A bundle is one gzipped tar file (`.tar.gz`) holding everything needed to use a run's model elsewhere, for example to
write the prototype report on a Mac. The server assembles it and stores it in the bundle location.
The trainer does no remote IO:
- **Files are resolved through provenance.** Each file is read from the object that holds it:
  - a loose file;
  - a member of an indexed archive (trainer 0.9.0+), read as a byte range, so one checkpoint
    doesn't mean reading its whole 1 GB window;
  - a file owned by an ancestor run, the base or the cache store.
- **Files are checked.** Each one is verified against its SHA-256 as it streams into the tar. A
  mismatch fails the bundle and leaves no object behind.
- **Nothing passes through the server's disk.** The tar is streamed straight into the bundle
  location, using about 128 MiB of memory.

## Setup

Set `storage.bundle_locations` in the values file, like the other location lists: each entry is
a location or `{location, label?, description?}`. The first is the default, and automatic bundles
go there. Without any, bundles are off.

```yaml
config:
  storage:
    bundle_locations:
      - label: Bundles (R2)
        location: r2:giskard-results/bundles
```

`GET /api/options` lists them as `bundleLocations`, with `default: true` on the first.

## When bundles are built

- **Automatically,** once a run's publication is recorded with exit code 0. Each lineage the run
  trained and verified gets the default bundle; a lineage whose verification failed gets none.
- **On request,** with any options and in any bundle location: `POST /api/runs/{id}/bundles`.

The same bundle is never built twice in one location. A request for one that is ready or being
built there returns it.
A failed one is rebuilt, and so is one a server restart interrupted.

## What a bundle holds

The `.tar.gz` holds members at their dataset-relative paths. Members are sorted and normalized,
and the gzip header carries no name or time, so the same files give the same bytes. It also holds the bundle's own description at
`bundles/<name>.json`: every file with its size, SHA-256 and source object, the verification
result, and the report command.

| Option | Default | Adds | On T41 `j41a_plus150_plus50` |
|---|---|---|---|
| (always) | | The brancher, split manifests, recorder `metrics.jsonl`, summary, verification record and prototype semantics/calibration, plus the training run's `brancher_artifact_manifest.json` and `run_manifest.json`, each if published | 9 files, 85 MB (22.5 MB gzipped) |
| `history` | `none` | `sampled`: one resume checkpoint per prototype-refresh interval, enough for the report's PC history (see below)<br>`all`: every checkpoint of the lineage (`<stem>.refresh_checkpoints/*.ckpt`) | `sampled`: +10 files, 0.46 GB (epochs 345, 350 … 390)<br>`all`: +122 files, 9.2 GB |
| `ancestors` | `false` | With a history: the same selection back through the chain of forks and continuations to the clade anchor (see below) | `sampled`: +76 files, 2.5 GB (epochs 15, 20 … 390)<br>`all`: +629 files, 44 GB |
| `dataset` | `false` | The base's `vroot.h5`, `meta.json` and `source/…` | +1.9 GB |
| `caches` | `false` | Every context cache the run hit or built. This is a superset of what the report reads | +31 GB |
| `lineage` | The run's own | Another lineage, by its checkpoint directory, e.g. `j41a_plus150_jepa_k6` | |

The name says what's inside: `<artifact label>.<run id 8>[.sampled-history[-<pick>][-m<margin>]\|.history][.ancestors][.dataset][.caches].tar.gz`, e.g.
`j41a_plus150_plus50.43aa5d33.tar.gz`.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/api/runs/{id}/bundles` | | `{runId, enabled, bundles: [...]}`; a ready bundle has a presigned `url` |
| `POST` | `/api/runs/{id}/bundles` | `{lineage?, history?: 'none'\|'sampled'\|'all', sampling?, ancestors?, dataset?, caches?, location?}` | `202` with the bundle's record |
| `GET` | `/api/runs/{id}/bundles/choices?pick=&margin=&seed=&metric=` | | For a build dialog: each lineage that can be bundled, with what each option holds, sampled histories picked as the query says (below) |

A bundle record:

```json
{
  "name": "j41a_plus150_plus50.43aa5d33.tar.gz", "lineage": "j41a_plus150_plus50_jepa_k6",
  "artifactLabel": "j41a_plus150_plus50", "trainingName": "p41a_plus150_plus50",
  "verification": "pass",
  "options": {"history": "none", "dataset": false, "caches": false},
  "location": "r2:giskard-results/bundles/",
  "object": {"store": "r2", "bucket": "giskard-results", "key": "bundles/j41a_plus150_plus50.43aa5d33.tar.gz"},
  "files": 9, "contentBytes": 84689830,
  "state": "ready", "size": 22508524, "sha256": "19c639e5…",
  "requestedAt": "…", "finishedAt": "…",
  "url": "https://…", "expiresAt": "…"
}
```

`state` is `building`, `ready` or `failed`. A failed bundle has an `error`.
A `sampled` history bundle also has `historyEpochs`, the epochs of its checkpoints. An
`ancestors` bundle has `ancestry`: `[{lineage, throughEpoch}]`, nearest ancestor first.
`contentBytes` is the files' total before compression; `size` and `sha256` are the stored `.tar.gz`'s.

Errors:
- `409 bundles_disabled`: no bundle location is configured.
- `422 invalid_bundle`: `location` isn't one of the bundle locations' ids.
- `409 no_bundle`: the run has no recorded incremental publication, or no brancher for the
  lineage.
- `404`: there is no such lineage.

## Using a bundle

Extract it into a prepared dataset directory that has a compatible `context_cache/`, or into an
empty one for a bundle built with `dataset` and `caches`:

```sh
tar -xzf j41a_plus150_plus50.43aa5d33.tar.gz -C datasets/t41/local/targets-823fc8d53720f3c6
```

Then run the command in `bundles/<name>.json` (`reportCommand`). Without `history`, the report's
prototype-change section has nothing to compare against. Run it with a report config containing
`prototype_change_history: {enabled: false}`. With `sampled` or `all` history the report finds
the checkpoints in `branches/<stem>.refresh_checkpoints/` by itself.

A history bundle covers only the chosen lineage, i.e. the epochs that lineage trained. For a fork,
the epochs before the fork belong to the parent's lineage. To include them, add `ancestors`.

## Sampled history

`history: sampled` follows the trainer's
[jepa_checkpoint_retention_for_pc_history.md](jepa_checkpoint_retention_for_pc_history.md). For
each interval between successive prototype refreshes it keeps one numbered resume checkpoint, the
last ordinary epoch before the next refresh:
- **Refresh epochs** come from the lineage's `jepa.pre_refresh_epoch_NNNN.ckpt` /
  `jepa.post_refresh_epoch_NNNN.ckpt` and `refresh/epoch_NNNN/` names.
- **Kept checkpoints** are `jepa.resume_epoch_NNNN.ckpt` with `refresh_k < NNNN < refresh_k+1`,
  the largest such epoch per interval. Nothing is kept before the first refresh, since those
  states have no fitted prototypes, or after the last one.
- **At least two** are needed for an epoch-to-epoch comparison. With fewer, the request fails with
  `409 no_bundle`, and `choices` marks the option unavailable.

That's enough for the report's "Measured directions and automatic replacement analysis" page,
answering which PC tracked an outcome and whether that moved, at the interval's resolution. A
switch and reversal inside one interval can go undetected. For epoch-level timing, or the
before/after states of one refresh, use `all`.

On `j41a_plus150_plus50` (refreshes every 5 epochs from 341 to 391) it keeps epochs 345, 350 … 390:
10 checkpoints, 0.46 GB, against 9.2 GB for `all`.

### Choosing the epoch in each interval

The checkpoint right before or after a refresh can be unrepresentative. `sampling` says which
epoch of each interval to keep; the default is the last one, as above:

```json
{"history": "sampled", "sampling": {"pick": "median", "margin": 1, "metric": "val_alignment_loss"}}
```

| Field | Default | Meaning |
|---|---|---|
| `margin` | `0` | Only epochs more than `margin` epochs from both refreshes are eligible: `1` turns 345 into 344. If an interval has none, all its epochs are. |
| `pick` | `last` | `last`: the last eligible epoch.<br>`random`: one drawn from the eligible epochs with `seed`. The same seed gives the same draw, and each interval is drawn independently.<br>`median`: the eligible epoch whose `metric` is the median of the interval's values (the lower one for an even count). |
| `seed` | `0` | For `random`. |
| `metric` | `val_alignment_loss` | For `median`. Any numeric top-level field of the training run's per-epoch `runs/<training name>/branch/jepa_metrics.jsonl`, e.g. `context_predictor_to_future_centroid_top1`, `context_predictor_to_future_centroid_balanced_accuracy`, `prototype_nll_val`, `loss`. |

- **Metrics source:** with `ancestors`, each lineage's values come from its own training run's
  file, within its epochs.
- **Missing values:** an interval without values falls back to its last eligible epoch.
- **Errors:** `sampling` with another history gets `422 invalid_bundle`. So does a metric that
  no epoch has.
- **Recorded:** the bundle's `options.sampling` records the choice, and the name carries it,
  e.g. `j41a_plus150_plus50.43aa5d33.sampled-history-median-m1.tar.gz`. Different samplings
  are separate bundles.

On `j41a_plus150_plus50`, by pick:

| Sampling | Epochs |
|---|---|
| default | 345, 350, 355, 360, 365, 370, 375, 380, 385, 390 |
| `margin: 1` | 344, 349, 354, 359, 364, 369, 374, 379, 384, 389 |
| `random`, `seed: 1` | 344, 349, 354, 360, 362, 370, 373, 377, 382, 390 |
| `median` of `val_alignment_loss` | 342, 348, 352, 359, 363, 368, 375, 378, 384, 389 |

## Ancestors: history back to the clade anchor

A fork starts a new lineage directory, so a lineage's own checkpoints begin at its fork epoch. For
analysis across the whole training path, `ancestors: true` follows the chain of forks and
continuations back to the clade anchor:
- **The path** comes from the extension records of the run and its ancestors. Each fork contributes
  its parent lineage through the epoch it forked from. A continuation extends a lineage in place,
  so it adds nothing. For `j41a_plus150_plus50`:
  - `j41a_plus150_plus50_jepa_k6`: epochs 341–407 (its own);
  - `j41a_plus150_jepa_k6`: through epoch 340;
  - `j41a_jepa_k6`: through epoch 180, trained by the anchor and its continuation.
- **`sampled`** treats the whole path as one timeline of refreshes and resume checkpoints. An
  interval that spans a fork ends in the parent's checkpoint at the fork epoch.
- **`all`** takes every numbered checkpoint (`*_epoch_NNNN.ckpt`) of each ancestor within its
  epochs. Unnumbered ones (`jepa.latest.ckpt`, `jepa.best_*.ckpt`) are the ancestor's final
  states and are left out.
- **Placement:** ancestor checkpoints are placed in the chosen lineage's
  `branches/<stem>.refresh_checkpoints/`, where the report discovers checkpoints, so one report
  covers the whole path. Epochs along a path don't overlap, so names can't collide. The bundle's
  description records each moved file's published path as `source`.
- **Errors:** `ancestors` requires `history` other than `none` (else `422 invalid_bundle`). A
  lineage with no ancestors gets `409 no_bundle`.

On `j41a_plus150_plus50`, a sampled history with ancestors keeps 76 checkpoints, epochs 15, 20 …
390: 2.5 GB, against 44 GB for all of them.

## Choices

`GET /api/runs/{id}/bundles/choices` says what each option would hold, so a UI can show sizes
before building. Its query takes the sampling fields (`pick`, `margin`, `seed`, `metric`), and
sampled histories are picked accordingly:
- `options.sampling` echoes the sampling used.
- For `median`, each sampled entry has `metricValues`, the chosen epochs' values in order.

```json
{"runId": "…", "lineages": [{
  "lineage": "j41a_plus150_plus50_jepa_k6", "artifactLabel": "j41a_plus150_plus50",
  "own": true, "verification": "pass",
  "options": {
    "history": {
      "none":    {"available": true, "files": 9,   "bytes": 84696708},
      "sampled": {"available": true, "files": 19,  "bytes": 541200242, "epochs": [345, 350, 355, 360, 365, 370, 375, 380, 385, 390]},
      "all":     {"available": true, "files": 131, "bytes": 9299009124}
    },
    "ancestors": {
      "path":    [{"lineage": "j41a_plus150_jepa_k6", "throughEpoch": 340}, {"lineage": "j41a_jepa_k6", "throughEpoch": 180}],
      "sampled": {"available": true, "files": 85,  "bytes": 2568560648, "epochs": [15, 20, "…", 390]},
      "all":     {"available": true, "files": 638, "bytes": 44329488921}
    },
    "dataset": {"available": true, "files": 3,  "bytes": 1782606147},
    "caches":  {"available": true, "files": 12, "bytes": 31244894567}
  }}]}
```

- **History values** count the whole bundle, including the default files. So do the
  `ancestors` values, for that history with `ancestors: true`. A lineage without ancestors has
  an empty `path`, and both values are unavailable.
- **`dataset` and `caches`** count only what they add.
- **An unavailable option** has `{available: false, reason}`.
- **Sizes** are before compression.

The endpoint reads the run's provenance, and for `median` the training runs' epoch metrics. Call it when the dialog opens and when the sampling changes (debounced), but don't poll it.

## Storage

A bundle is a second copy of files that are already stored, kept so a model is one download:
- **Default bundles** are about 23 MB per model, gzipped from 85 MB.
- **Sampled-history bundles** add about 0.5 GB for a 50-epoch lineage with 5-epoch refreshes, or
  2.5 GB with `ancestors` over 390 epochs.
- **Full-history bundles** repeat all of the lineage's checkpoints (9.2 GB before compression for
  `j41a_plus150_plus50`), so build them only when they're wanted. Prefer `sampled`. Checkpoints and HDF5 caches
  compress far less than the default bundle does.

Nothing deletes bundles automatically.
