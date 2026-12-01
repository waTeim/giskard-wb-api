# Incremental workspaces and clades

How the workbench runs giskard-trainer 0.7.1 and later. In an incremental workspace:
- **Staging:** the trainer stages its own verified inputs.
- **Publishing:** it publishes only the files the run created or changed.
- **Clades:** it groups related runs into clades.

The trainer does no S3 I/O itself; the job gives it a file-operation executable for that.

Background:
- [LAMBDA_RUN_REQUIREMENTS.md](LAMBDA_RUN_REQUIREMENTS.md): the requirements.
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
  "cache": "r2:giskard-results/cache",
  "results": "r2:giskard-results",
  "parentRun": "980ec887-…"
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
| cache | `<results root>/cache` | The shared cache store, `<dataset fingerprint>/context_cache/<name>` |

A child must use its parent's base and results IDs. Otherwise its parent's provenance doesn't
resolve.

## The job

The job runs the trainer with these arguments:

```
python -m giskard_trainer --base-store <base> --cache-store <cache> --results-store <results>
  --run-id <run id> [--parent-run <parent id>] --file-ops ~/giskard/file-ops
  --exit-record <file> --config … --output ~/giskard/work/output
```

- **No dataset download.** The trainer stages its inputs: the base files, the parent's workspace
  and, on demand, caches. It verifies each against its SHA-256.
- **File-operation executable.** `~/giskard/file-ops` runs the job's S3 helper
  (`s3.py fileops stat|read|create <store id> <key> …`). It uses the job credentials of the store
  the ID names.
  - `read` streams 64 MB ranged GETs, eight in parallel, all pinned to the object's ETag.
  - `create` first checks the source file's size and SHA-256. It stores the digest as the
    object's `sha256` metadata, which `stat` returns.
  - `create` never overwrites. A single-part put uses `If-None-Match: *`, which R2 and MinIO
    both enforce. A multipart upload is checked before and after.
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
[RUN_EXTENSION.md](RUN_EXTENSION.md). For an incremental parent, the checkpoints come from
`outputs/provenance.json` rather than from a listing. It includes ancestors' histories, whose
files live in the ancestors' own outputs. The parent's resolved configs are read from wherever
its provenance says they are. A parent without `provenance.json` returns
`409 not_extendable`.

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
