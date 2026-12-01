# Trainer 0.7.1: questions about context-cache reuse in incremental workspaces

Status: open, for the giskard-trainer maintainers. Raised 2026-12-01 after workbench run
`d53c69d1` (SkyPilot managed job 40, Lambda A10). The run was killed and marked failed.

## What happened

The run used the same dataset and configs as the 0.6.0 benchmark runs:
- **Dataset:** `r2:giskard-datasets/t40-823fc8d5`.
- **Configs:** `path-config-40c.yaml` and `short-train.yaml`.

It ran in an incremental workspace (see [INCREMENTAL_WORKSPACES.md](INCREMENTAL_WORKSPACES.md)).

- **Staging worked.** The trainer fetched only what it needed, about 6.9 GB instead of the full
  44.6 GB copy: the base files, `v8_source`, `v8b_targets` and the Stage A cache. Every cache hit
  came from the base.
- **The caches that already existed were not reused.** The base holds a Stage B cache and a V8
  model-context cache, both listed in its sealed `trainer-artifacts.json`. The 0.6.0 runs got cache
  hits on both. 0.7.1 instead started building new ones:

| Cache | 0.6.0 (job 35, full workspace) | 0.7.1 (job 40, incremental) |
|---|---|---|
| Stage B | `stage_b.ce98c617….verified.json` audit passed, then **hit** on `stage_b.bd83cf62….h5` | **build** of `stage_b.ce98c617….h5` (8 min) |
| V8 model context | hit (`stage_b_v8.dc742faf….h5` is in the base) | **build** of `stage_b_v8.4a5b9de1….h5`, with no progress output; killed after about 10 min |
| `r2:giskard-results/cache/` | — | empty, so no fallback was possible |

The V8 build printed nothing after its first line. From the job log it looked like a hang.

## What we think the cause is

From the 0.7.1 source:

1. **Stage B fallback only scans local files.** `track_b_context._prepare_stage_b` looks for the
   recipe's portable name, `stage_b.<stable_hash(recipe)>.h5` (here `ce98c617…`), through
   `cache_io.available`. When that file doesn't exist, `_unverified_stage_b` falls back to the
   existing `bd83cf62…` cache with:
   ```python
   for path in sorted(portable_path.parent.glob("stage_b.*.h5")):
   ```
   - In a full workspace the whole dataset is on disk, so the glob finds `stage_b.bd83cf62….h5`.
   - In an incremental workspace, base files are staged only when `cache_io.available` asks for
     them by name. The glob sees an empty directory, so the trainer builds a new cache.
2. **V8 follows from Stage B.** In `v6_context`, the V8 cache identity hashes a manifest that
   includes `base_stage_b_hash`. A newly built Stage B (`ce98c617…` instead of `bd83cf62…`)
   changes the V8 identity (`4a5b9de1…` instead of `dc742faf…`), so the V8 cache is rebuilt too.
   We expect the same for the V9 caches (`stage_b_v9.*`, about 11 GB per variant) and anything
   else keyed on the Stage B hash.

So one name-based lookup turns into roughly 20+ GB of cache rebuilding on the first run of every
clade on this dataset. Every later 0.7.1 run on an older-style dataset would hit the same problem.

## Questions

### Q1. Is the diagnosis right?
Is the local `glob` in `_unverified_stage_b` the only reason the base's `stage_b.bd83cf62…` was
missed? Are there other directory scans (`glob`, `iterdir`, `os.listdir`) that would miss files
which haven't been staged yet? We found only this one in `giskard_features/`.

### Q2. How should a legacy-named cache be found in an incremental workspace?
Possible fixes:
- (a) The glob also enumerates staged-but-not-downloaded entries: the base's
  `trainer-artifacts.json` file list plus the clade's `cachesUsed`. Only the chosen file would be
  fetched, not every candidate's 6.7 GB.
- (b) The base's `context_cache/` includes the `stage_b.<recipe hash>.verified.json` record that
  0.6.0 writes. It names the legacy `bd83cf62…` artifact, so `read_record()` hits without a scan.
  If this is the fix, should the dataset be re-sealed with that record, and is there a command
  for it (e.g. `artifact_workspace seal`)? Runs 33–38 each wrote this record to their own outputs.
- (c) Something else, e.g. an alias index in the manifest.

Which fix do you intend, and in which trainer version?

### Q3. Is `_cache_manifest` safe to call on a legacy candidate during the scan?
Choosing a candidate reads its HDF5 manifest. Under incremental staging, would that download the
whole 6.7 GB file just to inspect it? If so, can the manifest information be recorded in the
sealed inventory?

### Q4. Should the cache be rebuilt under the new name anyway?
Is `stage_b.<recipe hash>` meant to replace the legacy names over time? If so:
- Is a one-time rebuild per dataset expected? Its outputs would go to the shared cache store
  (`cache/<fingerprint>/context_cache/`) and later clades would hit them there.
- What is the expected rebuild time on an A10 for Stage B + V8 + V9 on T40? We need it to size
  `maxRuntimeMinutes`.

### Q5. Progress output for long builds
The V8 model-context build, and probably V9 too, prints one line and then nothing for many
minutes. Can it report progress the way the Stage B normalization does (rows, %, rate, ETA)? Then
operators can tell a long build from a hang.

### Q6. Interrupted builds and publication
If the job's time limit stops the trainer partway through a cache build:
- Is a partly written `.tmp` ever published?
- Are caches that finished building before the stop published as `built`?

We want a killed first run to still pay for the caches it completed.

### Q7. Logging lookups
Can the trainer log, per cache, the names it tried and where it looked (base, cache store, parent)
before it says `cache build`? Today a miss can only be explained by reading the source.

## Workbench side (no change needed for now)

The file-ops executable, store IDs, staging and the server's publication handling behaved as
designed up to the kill. The publication was recorded as `{"state": "missing"}`, which is correct
for a run killed before it published. Once the trainer answers Q2, we will rerun the same test
(`inc-run.json`: 4 epochs, A10, 90 min) and then the fork test.
