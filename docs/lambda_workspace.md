# Lambda training workspaces

A job assembles a private working dataset under `dataset/` inside its output directory,
verifies its inputs, and publishes an inventory of the files available to its descendants. Unchanged files keep a
reference to their original owner. An external facility can perform all storage I/O through
the three file operations below. The same entrypoints also work with ordinary directories.

## Launch a run

Install `dist/giskard_trainer-0.7.1-py3-none-any.whl` in the worker's training environment.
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
stops staging on a mismatch. [Worked extension example](jepa_run_extension.md#incremental-lambda-workspace)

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

The publisher creates `outputs/provenance.json` **last**. Its presence marks a complete
publication that another run can extend. The manifest records ancestry, environment, cache
hits and builds, conflicts, and lineage summaries for Workbench. Checkpoints are kept in full.
The trainer also writes `runs/<training name>/context_cache_usage.json` inside the dataset.
New cache metadata records producer torch and numpy versions and device.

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
