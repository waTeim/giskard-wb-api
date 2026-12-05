# Lambda training workspaces

A job assembles a private working dataset under `dataset/` inside its output directory,
verifies its inputs, and publishes an inventory of the files available to its descendants. Unchanged files keep a
reference to their original owner. An external facility can perform all storage I/O through
the three file operations below. The same entrypoints also work with ordinary directories.

## Launch a run

Install `dist/giskard_trainer-0.9.1-py3-none-any.whl` in the worker's training environment.
Pass the workspace settings on the command line and the training settings in the file named by `--config`.

| Argument | Meaning |
| --- | --- |
| `--base-store` | Sealed, portable dataset containing `trainer-artifacts.json`. |
| `--cache-store` | Shared cache store. The workspace scopes keys by dataset fingerprint. |
| `--results-store` | Results store. The workspace adds `runs/<id>/` and reads `clades/<anchor>/clade.json` when present. |
| `--run-id` | Unique ID for this job. |
| `--output` | Fresh writable job directory, separate from the stores. |
| `--config` | Training YAML or JSON file. A relative path can refer to a file in the assembled dataset. Repeat this option to apply config layers from base to override. |
| `--file-ops` | Optional path to the external file-operation executable. With this option, the facility interprets the store identifiers. For mounted stores, pass directory paths directly. |
| `--publish-caches-early` | Publish completed caches during incremental training. A later anchor can reuse committed objects after worker loss. The default publishes when the run is finalized. |
| `--publish-workers N` | Maximum concurrent independent transfers during staging and publication. The default is 16. Use 1 for serial transfers. |
| `--publication-layout archives\|files` | Incremental jobs default to indexed, uncompressed tar archives. Select `files` for the previous per-file layout. Both layouts support any positive worker count. |

For a sealed base on a mounted filesystem, replace the example paths and `RUN_ID` with the
values for your job. This command stages the inputs, trains, seals the result and publishes it.

```sh
python -m giskard_trainer \
  --base-store /stores/base --cache-store /stores/cache --results-store /stores/results \
  --run-id RUN_ID --output /scratch/jobs/RUN_ID --config /configs/train.yaml
```

Allow disk space for the staged input, caches built or fetched later, and accumulating
checkpoints. A launcher delegating transfers through this interface can skip its full-tree
download and upload.

To publish an initial base from local files, run the following once. A job can use an
existing sealed base directly.

```sh
python -m train.artifact_workspace assemble --copy --dataset /data/prepared --output /scratch/staged-base
python -m train.lambda_workspace publish-base --directory /scratch/staged-base --destination /stores/base
```

Newly sealed inventories can map a Stage B recipe directly to a legacy HDF5 and its
digest. When a recipe lacks a verification record, the trainer can fetch that single
candidate and audit it. For an older sealed base, seed an existing verification
record from a producer directory containing the matching HDF5. This hashes the
local HDF5 against the sealed inventory and transfers the small verification record.

```sh
python -m train.lambda_workspace publish-stage-b-record \
  --record /data/prepared/context_cache/stage_b.RECIPE_HASH.verified.json \
  --base-store /stores/base --cache-store /stores/cache
```

An asset bundle adds checkpoints, config layers or a regime map to the base. Preserve their
dataset-relative paths in a local directory. To bind the bundle to the base fingerprint and
publish it for reuse, run the following command.

```sh
python -m train.lambda_workspace seal-assets --directory /data/additions \
  --base-store /stores/base --destination /stores/assets
```

Add `--asset-store /stores/assets` to the launch command to include the bundle. Repeat the
option to combine bundles. Conflicting inputs fail verification before training.

For a fork or continuation, the parent ID selects the published workspace. Each inventoried
file resolves directly to the base, shared cache or run that produced it. The child's training
config selects the checkpoint and resume mode. Give the child a fresh ID and output directory.

```sh
python -m giskard_trainer \
  --base-store /stores/base --cache-store /stores/cache --results-store /stores/results \
  --parent-run RUN_ID --run-id CHILD_ID --output /scratch/jobs/CHILD_ID --config /configs/resume.yaml
```

A fresh job can pass `--clade ANCHOR_ID` to join a family on the same dataset fingerprint.
The clade's `cachesUsed` list can prewarm files. Other caches are requested on demand from the
shared store, then from the sealed base, and built locally on a miss. The default environment
policy warns about differences in torch, numpy or backend. `--environment-policy require-match`
stops staging on a mismatch.

## File-operation contract

To use an external facility, pass `--file-ops /path/to/executable` to each trainer or
workspace command that accesses its stores. The executable can be written in any language.
The worker invokes it directly with separate arguments. `STORE` is the exact configured store identifier. `KEY` is a
canonical relative POSIX file path, including any run or fingerprint prefix. Identifiers
must keep their meaning across hosts because provenance records them. Local workspace paths
and the source path passed to `create` are ordinary files on the worker.

| Invocation | Successful stdout | Facility responsibility |
| --- | --- | --- |
| `stat STORE KEY` | One JSON object such as `{"size":3,"sha256":"<64 lowercase hex digits>"}`, or JSON `null` for an absent file. | Report the byte size and stored SHA-256. If only existence and size are known, return `"sha256":null`. A shared cache needs a trusted digest to be fetched. |
| `read STORE KEY` | Raw file bytes on stdout, streamed to EOF. | Read the complete file. A missing file or interrupted read returns a nonzero exit status. |
| `create STORE KEY SOURCE SIZE SHA256` | One of `created`, `existing`, or `conflict`, with an optional trailing newline. | Atomically create from the absolute local `SOURCE` path. Verify its byte count and digest before exposing a new file. For an existing key return `existing` only for a verified match, otherwise `conflict`. Concurrent writers must preserve the winner. |

Exit zero only for the documented outcomes. Send diagnostics and progress to stderr.
An access or transport error must exit nonzero, including after a partial stream.
A successful `create` means other jobs can read the complete bytes. The trainer waits for
each operation, verifies downloaded dataset, asset and cache bytes against their expected
size and SHA-256, and installs each verified file by atomic rename. A cache conflict
preserves the alternate bytes in the producing run.

For a facility that stages or mounts directories, omit `--file-ops` and pass the
directory paths directly. Use stable absolute paths across workers for provenance lookup.
The local publisher uses atomic hard-link creation within each destination directory.

## Published files and recovery

| Location | Contents |
| --- | --- |
| Cache store, `<fingerprint>/context_cache/<name>` | Shared derived file. |
| Results, `runs/<id>/inputs/` | Initial inventory and provenance, fetched cache receipts, asset records, and submitted and resolved configs. |
| Results, `runs/<id>/outputs/dataset/` | New or changed run artifacts and the final `trainer-artifacts.json`. |
| Results, `runs/<id>/outputs/` | Environment, cache use, logs kept in the job output, and `provenance.json`. |
| Results, `runs/<id>/control/exit.json` | Exit status, inventory digest and counts of files and bytes per class. |

After all data creates succeed, the publisher writes `outputs/dataset/trainer-artifacts.json`,
then `outputs/provenance.json`, then `control/exit.json`. The exit record completes the
publication. The provenance records ancestry, environment, cache hits and builds, conflicts,
and lineage summaries for Workbench. Each verified brancher summary supplies a
`lineages[].verification` result of `pass` or `fail`, alongside the independent
`taxonomyLineageStatus`. Strict reload failures publish the summary and fail the job.
In the verification JSON, `taxonomy_lineage.artifact_export_epoch` is the last
training epoch completed before export. The summary's `state_identity.selected_epoch`
identifies the weights chosen for export. Checkpoints are kept in full.
The trainer also writes `runs/<training name>/context_cache_usage.json` inside the dataset.
New cache metadata records producer torch and numpy versions and device.

### Checkpoint, report and log archives

To restore a published model on a reporting host with an existing cache, follow the [JEPA prototype report transfer and assembly guide](jepa_prototype_report_restore.md).

Each lineage publishes a `window_0016-0020.tar`-style archive for each refresh window.
Its endpoints are the first and last epochs contributed by this job, including a partial
window after an interruption or a mid-window continuation. It contains the refresh snapshots,
numbered resume checkpoints and freeze candidates. `final_<epoch>.tar` holds latest aliases
and final-state checkpoints, including Phase C candidates. Brancher weights, taxonomy,
normalizers and split manifests are individual files.

Reports and probes go in `branches/<lineage>.brancher.pt.trainer.tar`. The recorder reads
`metrics.jsonl` and `resolved_config.json` at startup, so those two files stay individual.
The run log archive is `runs/<training-name>.logs.<job-id>.tar`. Each continuation starts
a new segment for archived logs. Download the ancestor segments in run order for the full
history of an append-only log. A first continuation of a legacy loose-file run starts with
the logs staged by that run. The resolved JEPA config, cache usage, adaptive state, latest
resume pointer, regime map and frozen regime model stay individually accessible. Ancestor archives
retain their original owner. A replacement report or checkpoint archive with an inherited
name gets a job-ID suffix.

The published inventory and provenance use the same index. `files[archive]` records its
byte size and SHA-256. `files[archive].members[dataset_relative_path]` records the member's
size, SHA-256 and byte offset to the first payload byte. `archiveMembers[path]` gives the
current archive for each logical path across generations. In provenance, the archive's
`from` field identifies its store or producing run. A checkpoint browser can enumerate
`archiveMembers` without reading any tar. All tar paths are relative to the dataset root.
Members are sorted, with mode 0644 and zero uid, gid and mtime.

The trainer resolves the configured resume checkpoint when it is opened. An automatic
continuation fetches the archive holding `jepa.resume.latest.ckpt`. An explicit epoch
checkpoint fetches its window. Phase C loads additional candidate archives only when its
checkpoint registry names a candidate there. Loose files and verified caches stage through
the existing file operations. For standalone `train.lambda_workspace prepare`, the default
stages the latest checkpoint; use `--fork-epoch E` to stage a numbered checkpoint and its
available Phase C candidates through that epoch. Select that numbered checkpoint in the
training config as well.

Use `--publication-layout files --publish-workers 1` for the legacy serial object layout.
Changing the worker count alone preserves archive bytes and provenance. A retry reads the
layout recorded during staging and can use a different worker count. Each concurrent archive
upload holds one temporary tar on the job disk. Lower the worker count to reduce scratch
space requirements. Shared-cache conflicts
still preserve a run-owned copy of the conflicting bytes.

On a Mac or other local machine, these commands export a stopped run, verify it and restore it in a fresh directory.

```sh
python -m train.artifact_workspace pack --dataset /data/run --run-id my-run --output /exports/packed
python -m train.artifact_workspace verify --dataset /exports/packed
python -m train.artifact_workspace assemble --dataset /exports/packed --copy --output /scratch/restored
```

`pack` resolves a native dataset's prepared targets and makes its source link portable.
Use `--interrupted` to preserve incomplete files as recovery evidence. `assemble` restores
the active members to their original paths and verifies their bytes. A packed export can
also serve as a sealed base for incremental jobs.

With `--publish-caches-early`, the worker validates each completed cache and waits
for its immutable create before proceeding. This moves some hashing and transfer
time into training. Publication keeps objects that depend on a conflicting cache
private to the producing run. The worker records early outcomes in
`inputs/early-caches.json` for final accounting and publication retries.
A job interrupted mid-transfer can still require a rebuild. A fresh anchor can
reuse committed shared files as soon as their required dependencies are available.

The wrapper seals after success, training failure or SIGTERM. Detected partial writes are
saved for recovery and excluded from the inventory inherited by children. After a hard kill
or failed publication, a supervisor with the surviving job disk can stop all writers and retry
with the original run ID, output directory, stores and actual exit code. This example uses
`143` for a job that exited on SIGTERM.

```sh
python -m train.lambda_workspace publish \
  --base-store /stores/base --cache-store /stores/cache --results-store /stores/results \
  --run-id RUN_ID --output /scratch/jobs/RUN_ID --exit-code 143
```

The supervisor can supply `--exit-record FILE` with its `stopRequested` and
`runtimeLimitReached` flags. Retry uses the same immutable keys and accepts verified matches.
Provisioning, clade records and retention policy belong to the launcher and Workbench.
[Lambda environment and results requirements](lambda_requirements.md)
