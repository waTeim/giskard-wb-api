# Lambda run: environment and results requirements

Status: **implemented**, by giskard-trainer 0.7.1 ([lambda_workspace.md](lambda_workspace.md)) and the
workbench ([incremental_workspaces.md](incremental_workspaces.md)). This document was the proposal. This document describes what a training job on a Lambda
GPU node must do:
1. **Before training:** build the trainer's environment.
2. **After training:** save what the *next* run needs, and nothing else.

It introduces the **clade**, which organizes how related experiments reuse each other's artifacts.

Related: [storage.md](storage.md) (object storage contract),
[run_extension.md](run_extension.md) (fork and continue),
[a100-vs-a10-performance.md](a100-vs-a10-performance.md) (data-movement baseline).

## 1. Why

Today the job downloads one dataset prefix, runs the trainer, and uploads the trainer's whole
`output/`. The trainer's `output/dataset/` is a full working copy of the input dataset plus
everything the run wrote. So every run re-uploads the whole input.

Measured on t40 (dataset `t40-823fc8d5`, 44.6 GB, 21 objects):

| Run | Uploaded | Identical copies of its input | New |
|---|---|---|---|
| `77235651` (fresh, 4 epochs) | 200 objects, 46.2 GB | 20 objects, 44.6 GB | 179 objects, 1.53 GB |
| `980ec887` (fork of `77235651`) | 562 objects, 50.1 GB | 199 objects, 46.2 GB | 362 objects, 3.91 GB |

- In both runs `trainer-artifacts.json` is the only input file whose content changed.
- `giskard-results` holds 280.8 GB, of which about 265 GB is copies of the input.
- About 30 GB of the 44.6 GB input is caches the t40 config never reads: the `stage_b_v8`,
  `stage_b_v9*`, `*.temporal.f32` and `v9_targets` files. Each run downloads them anyway.

**Goal:**
- Each run uploads only its own new artifacts.
- Each new cache is stored once, where every run that can use it will find it.
- Every run starts from exactly the file set it needs, verified byte for byte.

## 2. Terms

| Term | Meaning |
|---|---|
| **Base dataset** | The prepared source the producer uploads: `vroot.h5`, `meta.json`, `source/`, and its `trainer-artifacts.json`. Immutable. Identified by its **dataset fingerprint**, the `dataset_fingerprint` field of `trainer-artifacts.json`. |
| **Cache** | A file under `context_cache/`. Its name is a content key: `stage_a.<hash>.h5`, where the hash covers the dataset fingerprint, row selection and config. The file records its own manifest, which the trainer checks on every hit. A cache is derived data: it can always be rebuilt, at a cost of up to about an hour of GPU time. |
| **Run artifact** | A file the run itself wrote: `branches/<label>…`, `runs/<run name>/…`, `training_configs/…`. This includes checkpoints, models, reports and resolved configs. It cannot be rebuilt without re-running the training. |
| **Inventory** | The trainer's `trainer-artifacts.json`: `{version, dataset_fingerprint, files: {path: {sha256, size}}}` over the whole working dataset. |
| **Workspace** | The directory the trainer trains in, `output/dataset/`. It holds the base dataset, the caches, ancestor run artifacts, and this run's artifacts. |
| **Provenance manifest** | New, written by the workbench. For every path in a run's final inventory, it records where the bytes are stored (see §5.3). |
| **Clade** | A group of runs that descend from one **anchor run** (§3). |

## 3. Clades

The term is borrowed from evolutionary biology: a clade is an ancestor together with all of its
descendants. Here:
- **The anchor run** is a run started from a base dataset rather than from another run. It founds
  the clade. The clade's ID is the anchor's run ID.
- **Members** are the anchor plus every run derived from a member by fork or continue. Members
  form a tree, and each one records its parent.
- **A fresh run** (not an extension) founds a new clade by default. It can instead join an
  existing clade, as a sibling experiment from the same base, if it names that clade and uses the
  same dataset fingerprint.

### What the clade is for

1. **Reuse.** A member's run artifacts are available to every later member, without copying.
   - A fork of a fork needs its grandparent's checkpoints, because they are listed in its
     parent's inventory. Today it gets them by downloading the parent's full copy. With clades,
     it fetches them from the member that wrote them.
2. **Retention.** Members point at each other's files, so files are deleted per clade, never per
   run. The rules are in §6.
3. **Evolution record.** The clade tree is the history of a family of models: which epoch each
   fork branched from, with which overlay, trainer and environment, and with what result
   (`val_align`, freeze epoch, lineage status). The UI can show it as a tree.
4. **Environment pinning.** Cache keys are sensitive to numerical differences between nodes. On
   2026-11-24, an A6000 node with torch 2.15+cu132 missed a stage B cache that an A10 node with
   torch 2.13+cu129 had hit (see [storage.md §3.1](storage.md)). A clade records the environment
   its anchor ran in, so members can reproduce it and reuse its caches (R-E7).

### Clade record

The server keeps the record in its DB. It also writes a copy to
`<results>/clades/<anchor id>/clade.json`, so the storage tree can be understood without the DB:

```json
{
  "id": "<anchor run id>",
  "name": "t40 phased smoke",
  "datasetFingerprint": "a86c4942…",
  "base": {"store": "r2", "bucket": "giskard-datasets", "prefix": "t40-823fc8d5/"},
  "environment": {"trainer": "giskard_trainer-0.6.1", "python": "3.10.12", "torch": "2.13.0+cu129",
                  "numpy": "…", "gpuType": "A10"},
  "members": [
    {"runId": "77235651…", "parent": null, "mode": "anchor", "state": "succeeded",
     "lineages": ["j40c_phased_smoke"]},
    {"runId": "980ec887…", "parent": "77235651…", "mode": "fork", "fromEpoch": 2, "moreEpochs": 5,
     "state": "succeeded", "lineages": ["j40c_phased_smoke_plus5"]}
  ],
  "cachesUsed": ["stage_a.464e42….h5", "stage_b.bd83cf….h5", "v8_source.fb6a94….h5", "v8b_targets.38292d….h5"]
}
```

Each run also gets a `clade` field: `{id, parent, depth}`.

## 4. Storage layout

| Location | Contents | Written by | When |
|---|---|---|---|
| `r2:giskard-datasets/<dataset>/` | Base dataset (and today also its caches) | Producer | Once |
| `r2:giskard-cache/<dataset fingerprint>/context_cache/<name>` | Every cache any run used or built, under its content-key name | Job | Only if the object is absent (§5.3) |
| `r2:giskard-results/runs/<run id>/outputs/` | **Only this run's own new or changed files**, plus `trainer-artifacts.json` and `provenance.json` | Job | Each run |
| `r2:giskard-results/runs/<run id>/control/` | `exit.json`, `STOP` | Job, server | As now |
| `r2:giskard-results/clades/<anchor id>/clade.json` | Clade record (§3) | Server | When a member is created or finishes |

**Why the cache store is keyed by fingerprint, not by clade:** a cache's name already identifies
its content. Two clades on the same base dataset that build the same cache produce the same name,
so sharing one cache store across clades is safe and avoids storing it twice. The clade only
*records* which caches it uses, through `cachesUsed`. Clade-scoped caches remain an option if
retention needs them (open question Q3).

## 5. Requirements

### 5.1 Creating the environment (job start)

| ID | Requirement |
|---|---|
| R-E1 | Install the trainer as today (wheel, venv, torch backend, GPU check). Also write the environment line (python, numpy, torch, h5py, CPU, GPU and driver) to `outputs/environment.json`, not only to the log. |
| R-E2 | Download the base dataset. |
| R-E3 | Download the caches into `context_cache/`. For a clade member, download the clade's `cachesUsed` from the cache store. For a new anchor, download all caches for the fingerprint, or only the configured ones once the trainer supports on-demand caches (T3). The base dataset's own `context_cache/` is used as a fallback source until the caches move to the cache store. |
| R-E4 | **For an extension:** reconstruct the parent's final workspace. For every path in the parent's `trainer-artifacts.json`, look up its source in the parent's `provenance.json` and fetch it from there: the base dataset, the cache store, or the member run that wrote it. The parent's provenance already resolves every path, so no walk up the tree is needed. |
| R-E5 | **Verify before training.** Every file placed in the workspace must match the size and sha256 its source inventory gives. The trainer's `artifact_workspace.verify(root, manifest)` already does this: run it on the reconstructed parent workspace against the parent's inventory. On a mismatch, fail before training starts with a clear message. Never train on unverified inputs. |
| R-E6 | Before downloading, check that the sum of all object sizes fits on the node's disk (`skypilot.disk_size_gb`), allowing for the trainer's copy into `output/dataset/`. |
| R-E7 | **Environment check.** If the node's environment differs from the clade's in a way that can change cache keys (torch or numpy version, torch backend), print a warning in the log. Then do one of two things, by setting: pin the clade's versions (`trainer_requirements`), or accept that caches may be rebuilt. |
| R-E8 | Record the input inventory the trainer started from (`inputs/trainer-artifacts.json`, i.e. the parent's or the base's). Saving needs it (§5.2). |
| R-E9 | Write a `[giskard] downloaded …` line for each source, as today, so data movement stays measurable. |

### 5.2 Saving results (job end)

Runs after the trainer exits, **whatever the exit code**: success, failure, stop or runtime limit.

| ID | Requirement |
|---|---|
| R-S1 | **Have a current inventory.** Trainer 0.6.1 reseals `trainer-artifacts.json` only when it exits with code 0. Otherwise the inventory in the workspace is the stale input one. Until the trainer always seals (T1), the job calls `seal(output/dataset)` itself from the trainer's venv after any exit. It skips files the trainer may have been writing when it was killed, as T1 describes. |
| R-S2 | **Classify every file** in the final inventory against the input inventory (R-E8): **inherited** (same path and sha256: don't upload), **new cache** (under `context_cache/`, not inherited: R-S3), or **run artifact** (anything else: upload to `runs/<id>/outputs/dataset/<path>`). A path whose sha256 changed counts as new and is uploaded. |
| R-S3 | **New caches go to the shared cache store, once.** Check whether `giskard-cache/<fingerprint>/context_cache/<name>` exists. If not, upload it. If it does, compare its size and the stored sha256 (S3 metadata `sha256`). On a match, skip the upload. On a mismatch, don't overwrite: upload the file to the run's outputs and report a cache conflict, because a content-addressed name with two contents is a bug in the trainer or the environment. |
| R-S4 | **Files outside the inventory** (logs, files outside `output/dataset/`, files written after the seal) are uploaded to the run's outputs. When unsure, upload. Losing a run artifact costs a re-run; an extra upload costs a few MB. |
| R-S5 | **Write `provenance.json`** to the run's outputs. It lists every path in the final inventory and where its bytes are stored. Inherited paths copy the source from the input provenance, so the manifest is complete in one step. Upload it last; its presence marks that the upload finished. |
| R-S6 | **Record cache use.** Add to `provenance.json` the caches the run hit and built, from the trainer's record (T2). Until T2 exists, take them from the `cache hit:` / `cache build:` log lines, and mark the list `"source": "log"`. The server merges them into the clade's `cachesUsed`. |
| R-S7 | **Record the result.** The server updates the clade record from the run's outputs: state, lineages, freeze epoch, final `val_align`, and taxonomy lineage status. |
| R-S8 | Keep `exit.json`, and add counts per class: objects and bytes for inherited, new cache, run artifact and unknown. Uploads are then measurable per run. |
| R-S9 | **Checkpoint retention** is applied when saving, per the clade's policy (§6). The default is to keep everything until that policy is decided. |

```json
// runs/<id>/outputs/provenance.json
{
  "version": 1,
  "runId": "980ec887…",
  "clade": "77235651…",
  "datasetFingerprint": "a86c4942…",
  "files": {
    "vroot.h5": {"sha256": "…", "size": 147000000, "from": {"base": "r2:giskard-datasets/t40-823fc8d5/"}},
    "context_cache/stage_a.464e42….h5": {"sha256": "…", "size": 5098000000, "from": {"cache": "r2:giskard-cache/a86c4942…/"}},
    "branches/j40c_phased_smoke_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0002.ckpt": {"sha256": "…", "size": 44300000, "from": {"run": "77235651…"}},
    "branches/j40c_phased_smoke_plus5_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0007.ckpt": {"sha256": "…", "size": 44300000, "from": {"run": "980ec887…"}}
  },
  "caches": {"hit": ["stage_a.464e42….h5", "…"], "built": ["stage_b.ce98c6….verified.json"], "source": "trainer"},
  "uploaded": {"runArtifact": {"objects": 362, "bytes": 3910000000}, "newCache": {"objects": 1, "bytes": 2000},
               "inherited": {"objects": 199, "bytes": 46200000000}}
}
```

### 5.3 Integrity rules

- Every object is immutable once written. Nothing is overwritten in place: not the cache store,
  not a run's outputs, and not a base dataset.
- Every placement is checked against an inventory sha256: by `verify` at the start (R-E5), and by
  the cache conflict check at the end (R-S3).
- A run whose `provenance.json` is missing has an incomplete upload. The run cannot be extended,
  and `GET /checkpoints` reports it as `incomplete`.

## 6. Retention

- **Pinned files.** A run's files may not be deleted while any member's `provenance.json` points
  at them. Deletion is therefore decided per clade.
- **Deleting a clade** deletes every member's outputs. It deletes no caches: a cache is deleted
  only when no clade's `cachesUsed` lists it.
- **Checkpoint thinning** (a decision for you and the trainer owner). Checkpoints are 93% of a run's
  own files. A 200-epoch run is about 20 GB: 200 resume checkpoints of about 44 MB each, plus 40
  refresh pairs of about 115–156 MB. A per-clade policy, for example:
  - keep every *k*-th epoch's resume checkpoint, the last *m* before the freeze, the freeze epoch,
    and `jepa.resume.latest.ckpt`;
  - never thin a checkpoint that a member forked from.

  Thinning only takes effect when the inventory itself omits the thinned files, because `verify`
  requires every file it lists. So it needs trainer support (T4).
- **Migration of today's runs.** For each of the six 46 GB runs:
  - delete the objects in `outputs/dataset/` that match the input inventory by path, size and
    sha256;
  - write a `provenance.json` that points those paths at the base dataset;
  - place `980ec887` in `77235651`'s clade.

  This frees about 265 GB. It deletes data, so it runs only with explicit approval and after each
  object has been checked against the inventory.

## 7. What the trainer should provide

The workbench can do everything above with trainer 0.6.1 as it is, using the inventories and log
lines. These changes would make it exact and cheaper:

| ID | Request | Why |
|---|---|---|
| T1 | Seal the inventory on every exit, including SIGTERM and errors. Exclude or mark files that were partially written. | R-S1. Without it, the job seals for the trainer, and can't tell a half-written checkpoint from a good one. |
| T2 | Write a cache-use record, e.g. `runs/<run name>/context_cache_usage.json` listing the caches hit and built. | R-S6. Lets a clade download only the caches it uses: about 13.7 GB instead of 44.6 GB for t40. Avoids parsing logs. |
| T3 | Fetch a cache on demand from a cache directory or URL hook, instead of requiring all caches present at start. | Lets a new anchor download only the caches its config needs. |
| T4 | Optional, later: write only the needed ancestor files to the inventory (a "needs" list per fork or continue), and support thinned checkpoint sets. | A fork of a 200-epoch parent then downloads one checkpoint, not about 20 GB. Enables retention (§6). |
| T5 | Record the environment (torch and numpy versions, device) in each cache's manifest. | Explains cache misses between nodes (R-E7). |

## 8. Expected effect (t40, today's sizes)

| | Now | With §5 | With T2 |
|---|---|---|---|
| Upload per fresh run | 46 GB | 1.5–4 GB | same |
| Download per extension | 46–50 GB, growing with each generation | 46 GB + ancestor run artifacts | about 14 GB + ancestor run artifacts |
| Storage per new run | 46–50 GB | its own artifacts only | same |
| Existing results | 281 GB | about 16 GB after migration | same |

## 9. Open questions

| | Question |
|---|---|
| Q1 | May a fresh run join an existing clade (sibling experiment), or does each fresh run always found its own? Proposed: optional join, same fingerprint required. |
| Q2 | Should a clade pin the trainer wheel and torch version for all members, or only warn (R-E7)? |
| Q3 | Should the cache store be shared by fingerprint (proposed) or scoped per clade? |
| Q4 | What checkpoint retention policy should clades use, and should it be set per clade or deployment-wide? |
| Q5 | Should the existing caches move from `giskard-datasets/<dataset>/context_cache/` into `giskard-cache/`, so the base dataset holds only source files? |
