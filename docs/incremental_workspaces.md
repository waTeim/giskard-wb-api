# Incremental workspaces and clades

How the workbench runs giskard-trainer 0.7.1 and later. In an incremental workspace:
- **Staging:** the trainer stages its own verified inputs.
- **Publishing:** it publishes only the files the run created or changed.
- **Clades:** it groups related runs into clades.

The trainer does no S3 I/O itself; the job gives it a file-operation executable for that.

Background:
- [lambda_run_requirements.md](lambda_run_requirements.md): the requirements.
- [lambda_workspace.md](lambda_workspace.md): the trainer's side and its file-operation contract.

Code:
- `src/giskard_wb_api/runs/workspace.py`: the decision, store IDs and clade records.
- `src/giskard_wb_api/skypilot/task.py`: the job scripts and the helper.

## When a run is incremental

The server decides when it submits the run, and records the decision as the run's `workspace`. A
run is incremental when all of these hold:

| Condition | Otherwise |
|---|---|
| The trainer wheel is `giskard_trainer` 0.7.1 or newer, with entrypoint `giskard_trainer` | Full workspace |
| The dataset is a prefix holding a sealed `trainer-artifacts.json` | Full workspace |
| The results location's prefix ends in `runs/`, e.g. `r2:giskard-results/runs` | Full workspace |

A **full** workspace works as before: the job downloads the whole dataset and uploads the whole
output directory. `workspace.reason` says why the run wasn't incremental.

A child of an incremental run, from `POST /extend`, must itself be incremental: its parent's
outputs hold only the parent's own files.
- `extend` rejects a trainer older than 0.7.1 and a different `destination`.
- If the child's trainer is changed to an older one after `extend`, the run fails when it is
  submitted.

```json
"workspace": {
  "mode": "incremental",
  "base": "r2:giskard-datasets/t40-823fc8d5",
  "cache": "r2:giskard-results/cache/r2/giskard-datasets/t40-823fc8d5",
  "results": "r2:giskard-results",
  "parentRun": "a5b47825-…"
}
```

## Store IDs

The trainer records where every file is stored in its provenance, by **store ID**. A store ID has
the form `<store>:<bucket>[/<prefix>]`, where `<store>` is a store name from the server config.
The same ID must mean the same place on every node, and IDs never change after they're recorded.

| ID | Value | Holds |
|---|---|---|
| base | The run's dataset prefix | The sealed base dataset |
| results | The root of the results location (its prefix without `runs/`) | `runs/<id>/…` and `clades/<anchor>/clade.json` |
| cache | `<results root>/cache/<base store>/<base bucket>/<base prefix>` | That base's cache store: `<dataset fingerprint>/context_cache/<name>` |

A child must use its parent's base, cache and results IDs; otherwise its parent's provenance
doesn't resolve. The server gives a child its parent's cache ID.

### One cache store per base

Since workbench 0.4.3, each base has its own cache store. The trainer keys a cache store only by
dataset fingerprint, which comes from `vroot.h5`. Two bases can share a `vroot.h5` but differ in
their context caches, as T40 (`t40-823fc8d5`) and T41 (`t41-e71f442c`) do. They then hold
different files under the same cache names (`stage_a.464e425e…`, `v8_source.fb6a94a8…`), and a
T40 Stage B record would send a T41 run to a file T41 doesn't have. With one store per base, a
run only ever sees caches built for its own base.

Runs from before 0.4.3 used the fingerprint-only store `<results root>/cache` (on R2,
`r2:giskard-results/cache`), and their provenance names it. Their children keep it: the T40
clade `a5b47825` still uses `cache/a86c4942…/`, while a new T40 anchor uses
`cache/r2/giskard-datasets/t40-823fc8d5/a86c4942…/`.

## The job

The job runs the trainer with these arguments:

```
python -m giskard_trainer --base-store <base> --cache-store <cache> --results-store <results>
  --run-id <run id> [--parent-run <parent id>] --file-ops ~/giskard/file-ops
  --exit-record <file> [--publish-caches-early] --config … --output ~/giskard/work/output
```

- **Early cache publication** (trainer 0.7.2 and newer). The job adds `--publish-caches-early`, and
  the run's `workspace` shows `"publishCachesEarly": true`. The trainer then publishes each
  context cache to the shared cache store as soon as it's built, instead of only when it exits.
  A run that is stopped, reaches its time limit or is killed still leaves its finished caches for
  the next run. This costs some hashing and upload time during the run.

- **No dataset download.** The trainer stages its inputs: the base files, the parent's workspace
  and, on demand, caches. It verifies each against its SHA-256.
- **File-operation executable.** `~/giskard/file-ops` runs the job's S3 helper
  (`s3.py fileops stat|read|create <store id> <key> …`). It uses the job credentials of the store
  the ID names.
  - `read` streams 64 MB ranged GETs, eight in parallel, all pinned to the object's ETag.
  - `create` first checks the source file's size and SHA-256. It stores the digest as the
    object's `sha256` metadata, which `stat` returns.
  - `create` never overwrites. A single-part put uses `If-None-Match: *`, which R2 and MinIO
    both enforce; its success means the call created the object, so no check follows. A
    multipart upload is checked before and after.
  - **Warm server (0.5.3).** The trainer calls the executable once per file, one at a time.
    The job starts `fileops-server.py`, which imports boto3 once and runs each call in a fork
    on the caller's own stdin/stdout/stderr, passed over a Unix socket. `file-ops` is a
    stdlib-only client of it. This cuts a call's fixed cost from about 0.25 s to about
    0.015 s. Without the server, the client runs `s3.py` itself.
  - The reply is `created`, `existing` (same size and digest) or `conflict`.
- **Exit record.** Before it sends SIGTERM, the job writes `{"stopRequested",
  "runtimeLimitReached"}` to the exit-record file. The trainer copies it into
  `control/exit.json`.
- **Publishing.** The trainer publishes as it exits, writing `outputs/provenance.json` last. If
  that file is missing afterwards (after a hard kill, or a failed publication), the job retries
  once with `python -m train.lambda_workspace publish`, using the same immutable keys. If there
  is still no provenance, the run fails with `output upload failed`. The job writes
  `control/exit.json` only if the trainer didn't.
- **Hidden variable.** The job's own `GISKARD_RESULTS_STORE` variable is passed to the trainer
  empty. Trainer 0.7.1 would otherwise read it as `--results-store`.

## After the run: publication and clades

When an incremental run reaches a terminal state, the server:
1. **Records the publication.** It reads `outputs/provenance.json` and stores a summary as the
   run's `publication`:
   - the clade, parent and depth;
   - the exit code and upload counts;
   - the caches the run hit and built, and any cache conflicts;
   - the lineages (label, freeze epoch, `val_align`, taxonomy status);
   - the environment.

   A run that published nothing, e.g. because it failed while staging, gets `{"state":
   "missing"}`. If storage is unreachable, the server tries again on the next status poll.
2. **Rewrites the clade record.** The record is `clades/<anchor id>/clade.json` under the
   results root. It is built from all published members:
   - `id`, `datasetFingerprint` and `cachesUsed`, which the trainer reads to prefetch caches for
     later members;
   - the anchor's environment;
   - the member tree: run, parent, depth, mode, fork epoch, state and lineages.

`GET /api/runs/:id/clade` returns the same record for the clade the run belongs to. It returns
404 if the run has no published incremental outputs.

**Clade membership** comes from the trainer:
- A run without a parent founds its own clade.
- A fork or continuation of an incremental run joins its parent's clade.
- A child of a full-workspace run uses the parent's `outputs/dataset/` as its base, so it
  founds a new clade. It still uploads only its own new files.

## Extending incremental runs

`GET /checkpoints` and `POST /extend` work as described in
[run_extension.md](run_extension.md). For an incremental parent, the checkpoints come from
`outputs/provenance.json` rather than from a listing. It includes ancestors' histories, whose
files live in the ancestors' own outputs. The parent's resolved configs are read from wherever
its provenance says they are. A parent without `provenance.json` returns
`409 not_extendable`.

**Archived publications (giskard_trainer 0.9.0+).** The trainer publishes most files as
indexed tar archives (see [lambda_workspace.md](lambda_workspace.md)):
- **Checkpoints:** one archive per refresh window, plus a final archive.
- **Reports:** one archive per lineage.
- **Logs:** one archive per run segment.

The workbench handles them as follows:
- **Checkpoint paths stay logical.** Provenance records each archive's members (size, SHA-256
  and offset) and `archiveMembers` (path → archive). `/checkpoints` lists members by their own
  paths, without reading a tar, and a fork's `resume_from` names the member. The trainer fetches
  the archive that holds it.
- **The layout is recorded.** The run's `publication.layout` is `archives`.
- **Children need 0.9.0 or newer.** Continuing or forking an archived parent with an older
  trainer returns `422 not_extendable`.
- **Older parents still work.** Parents published file by file still work as parents of 0.9.0
  runs.

## Seeding a legacy Stage B cache

Datasets sealed before trainer 0.7.2 hold their Stage B cache under its statistics-keyed name, e.g.
`stage_b.bd83cf62….h5` in T40. The trainer looks the cache up by its recipe-keyed verification
record, `stage_b.<recipe hash>.verified.json`. If that record is in neither the base nor the
shared cache store, the trainer rebuilds Stage B and every cache keyed on it (V8, V9). See
[trainer_071_cache_questions.md](trainer_071_cache_questions.md) and
[trainer_cache_answers.md](trainer_cache_answers.md).

To seed the record once per dataset:
1. Put the record and the legacy HDF5 side by side in one directory. A record written by an
   earlier full-workspace run, in its `outputs/dataset/context_cache/`, will do.
2. Run the trainer's command:
   ```sh
   python -m train.lambda_workspace publish-stage-b-record --record <dir>/stage_b.<recipe>.verified.json \
     --base-store r2:giskard-datasets/t40-823fc8d5 \
     --cache-store r2:giskard-results/cache/r2/giskard-datasets/t40-823fc8d5 --file-ops <file-ops>
   ```
   It checks the HDF5 against the sealed inventory, then creates only the record, at
   `<cache store>/<fingerprint>/context_cache/`.

T40 (`t40-823fc8d5`) was seeded on 2026-12-01 with the record from run `67dd6e18`, in the old
shared store `cache/a86c4942…/`. On 2026-12-03 the same object was copied to T40's own store,
`cache/r2/giskard-datasets/t40-823fc8d5/a86c4942…/`. Bases sealed by trainer 0.7.2 or newer
(T41) carry their own record and need no seeding.

## Limits

- **Retention.** Checkpoints are kept in full, and nothing deletes a run's outputs while
  descendants refer to them. Retention and the clean-up of the full-copy runs from before 0.7.1
  are still to be decided.
- **Joining a clade.** A fresh run can't yet be asked to join an existing clade (the trainer's
  `--clade`).
- **Environment policy.** The trainer's default applies: it warns when a member's
  torch/numpy/CUDA versions differ from the anchor's.
- **Bandwidth cap.** A store's `job_max_mbps` cap applies to file-ops reads and multipart
  uploads, per call. It is not shared between concurrent calls.
