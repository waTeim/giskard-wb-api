# Imports: bringing locally built datasets and runs into the workbench

Implemented in workbench 0.5.0. Code: `src/giskard_wb_api/imports/`. API and UI: the Imports
section of [frontend_brief.md](frontend_brief.md).

Datasets and runs are often built on a local machine (a Mac) and then continued on Lambda, or the
other way round. An import moves them into place:
1. You upload to a staging location.
2. The workbench checks what you uploaded.
3. On commit, the workbench transfers it, writes the inventory and provenance, and registers the
   dataset or run.

Rules:
- **The trainer does no remote IO.** Locally it's used only for `artifact_workspace seal`. The
  workbench does every transfer.
- **Nothing in R2 is uploaded twice.** Base files and unchanged parent files are referenced, not
  copied.
- **Nothing half-done is visible.** Inventories, provenance and run records are written last.
- **Staged objects are kept.** You delete them yourself, e.g. `mc rm --recursive --force`.

## Setup

The server config `storage.staging_locations` turns imports on. It's a list of locations, each a
`[store:]bucket[/prefix]` string or `{location, label, description}`, like the other location
lists:

```yaml
config:
  storage:
    staging_locations:
      - label: Staging (MinIO)
        location: minio:giskard-staging
```

An import names its staged folder by `prefix`, plus `location` (a staging location id) when
several locations could match.

## Two kinds

| Kind | You stage | The workbench produces |
|---|---|---|
| `dataset` | A sealed base directory: `trainer-artifacts.json` and every file it lists | A new base at `<dataset location>/<name>-<id8>/`, where `<id8>` is the first 8 hex characters of the staged inventory's SHA-256 |
| `run` | The run's own files (`branches/`, `runs/<name>/`) and the trainer's `environment.json` | A finished, published incremental run. It can be continued or forked like any other run |

A run import either:
- **Anchors a new clade** on a base (`dataset`, with `trainer`, `config` and `compute`); or
- **Joins its parent's clade** as a child (`parentRunId`). Use this for a local continuation of a
  Lambda run. `trainer`, `config` and `compute` default to the parent's; `extension` records
  `fork`/`continue` and `fromEpoch`.

`config` is required because a continuation on Lambda starts from its parent's configs.

`assets` works as on a run: files the configs refer to by base name, such as a regime map. They
live in an approved config location (e.g. `giskard-artifacts/configs/regime-map-41a.json`, with
`regime_map_path: regime-map-41a.json` in the config). The imported run records them, so its
continuations and forks inherit them. A child import defaults to its parent's assets.

## Example: T41

```sh
# 1. The base (sealed locally; the trainer only writes trainer-artifacts.json)
mc mirror export/t41 dsadmin/giskard-staging/t41/
# POST /api/imports {kind: dataset, name: t41, staging: {prefix: t41/}, destination: r2:giskard-datasets/}

# 2. The run, from the trainer's workspace
cd datasets/t41/local/targets-823fc8d53720f3c6
mc mirror branches dsadmin/giskard-staging/t41-p41a/branches
mc mirror runs     dsadmin/giskard-staging/t41-p41a/runs
mc cp <trainer output>/environment.json dsadmin/giskard-staging/t41-p41a/environment.json
# POST /api/imports {kind: run, name: …, staging: {prefix: t41-p41a/},
#   dataset: {bucket: giskard-datasets, prefix: t41-e71f442c/, store: r2}, trainer, config, compute}
```

### Packed runs (trainer 0.9.0+)

You can stage the export from `artifact_workspace pack` instead of loose `branches/` and `runs/`
directories:

```sh
python -m train.artifact_workspace pack --dataset <run dataset> --run-id p41b --output export/p41b
mc mirror export/p41b dsadmin/giskard-staging/t41-p41b/      # base files may be left out
mc cp <trainer output>/environment.json dsadmin/giskard-staging/t41-p41b/environment.json
```

Its `trainer-artifacts.json` is read and checked:
- **Fingerprint:** it must be the base's (or the parent's).
- **Index:** it must be consistent. Each archive lists its members, and each `archiveMembers`
  entry names an archive that holds it.
- **Every file is accounted for:** each staged file must be listed, at its listed size. Each
  listed file must be staged, be in the base or be inherited.

**On commit:**
- **Verification:** each file is checked against the SHA-256 the packed inventory states. A
  mismatch fails the commit.
- **Records:** the run's inventory and provenance keep the archive index.
- **Discovery:** checkpoints inside archives are found through the index.
- **Layout:** the run is recorded with `publication.layout: archives`, so continuing it needs
  trainer 0.9.0 or newer.

A child import, packed or loose, inherits its parent's archives and index.

## Lifecycle

```
create ──► checking ──► ready ──(commit)──► transferring ──► completed
              │  ▲                               │
              ▼  │(check)                        ▼
           rejected                     failed ──(commit)──► resumes
```

`DELETE` forgets an import that isn't checking or transferring; its staged objects stay. After a
server restart, an interrupted check becomes `rejected` (check again), and an interrupted transfer
becomes `failed` (commit again to resume).

### Check
The check is fast: it hashes nothing, except for a run file at the same path as a parent's.

**Every import:**
- **Ignored:** Finder files (`.DS_Store`, `._*`).
- **Rejected:** invalid paths, and the trainer's temporary writes (`*.tmp`).

**Dataset imports:**
- the inventory must be valid and fingerprinted;
- every file it lists must be staged, at its listed size;
- no files may be staged beyond those listed;
- the destination prefix must be unused.

**Run imports:**
- **`environment.json`** must be present, with torch and numpy versions. Without it the import is
  refused; the trainer has to write one.
- **Base paths** (`vroot.h5`, `meta.json`, `source/`, `context_cache/`, the inventory): if
  staged, they're skipped when the base has them at the same size. A cache the base lacks is a
  problem; import a new dataset first.
- **Files at a parent's path** are hashed. Identical ones are skipped, as inherited; changed ones
  are transferred. All checkpoints of one model have the same size, so size alone can't tell
  them apart.
- **Lineages and checkpoints** are found with the parser behind `/checkpoints`. If none are
  found, that's a problem.
- **Resolved configs** that refer to local absolute paths (`/Users/…`) produce a warning: a run on
  Lambda can't read those paths.

### Commit
- **Streaming:** each file is streamed from staging to its destination, about 128 MiB of memory
  per transfer. Its SHA-256 is computed on the way.
- **Datasets:** each object is checked against its inventory SHA-256, which is also stored as
  object metadata. A mismatch deletes the copy and fails the import.
- **Nothing is overwritten:** an object already at a destination is kept only if its content is
  identical. Progress is saved after every file, so a retry resumes.
- **Staging changes:** if a staged file changed size since the check, the commit fails. Check
  again.
- **Runs:**
  1. The own files go to `runs/<new id>/outputs/dataset/`.
  2. Then `outputs/dataset/trainer-artifacts.json`: the base or parent files plus the own files.
  3. Then `outputs/provenance.json`, in the trainer's format. Base files point to the base,
     inherited files to their run, and own files to the new run. The environment comes from
     `environment.json`, and the anchor environment from the parent's clade. It also carries an
     `imported` block.
  4. Then the run record: state `succeeded`, `origin: {kind: 'import', importId}`, its
     publication, and `clades/<anchor>/clade.json`.

The cache store of an imported anchor is its base's own (see
[incremental_workspaces.md](incremental_workspaces.md)). A child keeps its parent's.
