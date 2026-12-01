# Object storage contract

This document is for projects that **place artifacts in object storage** (trainer wheels,
datasets, training configs) for giskard-wb-api to run, and for projects that **consume run
outputs**. It covers which stores and locations are used, how keys must be named, what the server
and training job do with each object, and which permissions each party needs.

The server never uploads trainers or datasets and has no upload API. A producer writes objects to
the store directly, then passes their `bucket` and `key` (or `prefix`), and optionally the `store`,
to `POST /api/runs`.

Values in this document such as `giskard-artifacts/wheels` are the defaults from
[`config.yaml.example`](../config.yaml.example). Each deployment sets its own values in its
`minio`, `stores` and `storage` config sections, so confirm them with the operator.

## 1. Stores and locations

### Stores

The server works with one or more named **S3-compatible stores**. Each has its own endpoints and
keys:

- `minio`: defined by the `minio:` config section, e.g. a home or in-cluster MinIO.
- Any others under `stores:`, e.g. `r2` for Cloudflare R2.

A typical split:

| Store | Holds | Why |
|---|---|---|
| `minio` | Trainer wheels, configs, compact dataset sources | Small, written often, close to the people producing them |
| `r2` | Expanded (prepared) datasets, run results | Large, read by every run; no egress fees and fast to reach from Lambda.ai |

### Locations

| Purpose | Config key | Example value | Written by | Read by |
|---|---|---|---|---|
| Trainer wheels | `storage.allowed_trainer_locations` (list) | `giskard-artifacts/wheels` | **Producer** | Server (existence check), job (download) |
| Datasets | `storage.allowed_dataset_locations` (list) | `giskard-datasets` | **Producer** | Server (existence check), job (download) |
| Config objects (optional) | `storage.allowed_config_locations` (list, may be empty) | `giskard-artifacts/configs` | **Producer** | Server (existence check), job (download) |
| Run results | `storage.results_location` (single) | `giskard-results/runs` | **Server and job only** | Server (listing, presigned links), consumers |

A location is written `[store:]bucket[/prefix]`, e.g. `r2:giskard-datasets/expanded`; a leading
`s3://` after the store is accepted. A prefix always ends in `/` (the server adds it), and a bare
bucket means the whole bucket. Without a store, the location is in the **default store**:
`storage.default_store` if set, else the only store, else `minio`.

A list may mix stores, e.g. `allowed_dataset_locations: [datasets, r2:giskard-datasets]`.

**Allowlist matching is a plain string prefix test:** a reference is accepted when its store and
bucket equal the location's and its key (or dataset prefix) **starts with** the location's
prefix. With `giskard-artifacts/wheels`, these keys are accepted:

- `wheels/my_trainer-1.0.0-py3-none-any.whl`
- `wheels/team-a/my_trainer-1.0.0-py3-none-any.whl`

and `wheelsX/…` and `other/…` are rejected.

Producers should never write under `storage.results_location`, because the server and job own
that tree (see section 5).

### Which store a reference is in

Every reference (`trainer`, `dataset`, `config.object`) accepts an optional `"store"`:

- **Given:** the reference must match an approved location in that store.
- **Omitted:** the server uses the one store whose approved locations match. If locations in
  several stores match (for example, the same bucket name in two stores), the request fails with
  `dataset matches approved locations in several stores (minio, r2); set store`.

The resolved store is saved on the run, so `GET /api/runs/:id` always shows it. Runs created
before stores existed have none and use the default store.

## 2. Naming rules

The API checks every reference strictly before it touches storage. A reference that breaks a rule
is rejected with `422 invalid_run`.

**Store:** `^[a-z][a-z0-9_]{0,31}$`, and it must be configured on the server.

**Bucket:** `^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$`, which is the S3 bucket naming rule (3–63 chars,
lowercase).

**Object key** (wheel, single-object dataset, config object):
- 1–1024 characters.
- No leading `/`, no trailing `/`, no `//`.
- No `.` or `..` path segments.
- No control characters (0x00–0x1F, 0x7F) and no backslash.

**Dataset prefix:** empty (the whole bucket, if the allowlist permits it) or a key prefix that
follows the rules above and **ends in `/`**.

**Trainer wheel:** the key's last segment must match `[A-Za-z0-9_.+!-]+\.whl`, and should be a
valid [wheel filename](https://packaging.python.org/en/latest/specifications/binary-distribution-format/)
(`{name}-{version}(-{build})?-{python}-{abi}-{platform}.whl`), because `pip install` checks it.

**Recommended layout:** use immutable, versioned keys and never overwrite one in place. A run reads
its inputs when it starts, which may be long after it was created, and a queued run that is
retried re-downloads them.

```
minio:giskard-artifacts/wheels/<project>/<name>-<version>-py3-none-any.whl
minio:giskard-artifacts/configs/<project>/<name>-<version>.yaml
minio:datasets/<dataset>/...                     compact source (e.g. vroot.h5, meta.json)
r2:giskard-datasets/<dataset>/<build-hash>/...   prepared dataset (source + context_cache/)
```

## 3. Artifact types and how each one is used

### 3.1 Trainer wheel

Referenced as `"trainer": { "bucket", "key", "entrypoint" }`.

- `entrypoint` is the Python module run with `python -m`. It must match
  `^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$` (max 200 chars) and defaults to
  `giskard_trainer`.
- **Install:** on the GPU node, the job downloads the wheel under its original filename and reads
  its `Requires-Python`.
  - If the node's Python satisfies it (Lambda's image has Python 3.10), the venv uses that Python
    with `--system-site-packages`, so the image's PyTorch/CUDA stack stays visible. Avoid pinning a
    `torch` version the image doesn't provide unless you want pip to download it.
  - Otherwise the venv gets a uv-managed Python that satisfies it (3.12, else 3.11 or 3.13, else
    the newest allowed), and PyTorch comes from the PyTorch index that matches the node's NVIDIA
    driver (uv `--torch-backend auto`; a few GB, a few minutes of setup).
  - On a GPU node, setup fails if PyTorch is installed but cannot use the GPU, instead of letting
    training fall back to the CPU. The log shows the GPU, driver and PyTorch build.
  - Then `pip install <wheel>`. Dependencies are resolved from PyPI by default, so the node needs
    internet access.
  - The deployment can pin the environment for every run: `skypilot.trainer_requirements` (extra
    requirements installed with the wheel, e.g. `torch==2.13.0`) and `skypilot.torch_backend`
    (e.g. `cu129` in place of `auto`). With `auto`, a node with a newer driver gets a newer PyTorch
    build. On 2026-11-24 an A6000 node (PyTorch 2.15+cu132, 14 vCPU) missed the t40 stage B cache
    that an A10 node (2.13+cu129, 30 vCPU) hit; the key hashes the fitted normalizer statistics,
    so any numerical difference in the fit rebuilds the cache (about an hour on the GPU). The setup
    log line `[giskard] env:` records the numpy/torch versions and CPU of each node.
- **Invocation:**

  ```
  python -m <entrypoint> --dataset <dir> --config <file> [--config <file> ...] --output <dir>
  ```

  A run with several configs (§3.3) passes `--config` once per config, in order. A trainer that
  only takes one `--config` should only be given single-config runs: argparse would silently
  keep the last one. The paths are also exported as `GISKARD_DATASET_DIR`, `GISKARD_OUTPUT_DIR`
  and, for a single config, `GISKARD_CONFIG_PATH`. `GISKARD_RUN_ID` holds the run's UUID.
- **Signals:** on a stop request or when the runtime limit is hit, the trainer gets `SIGTERM`, and
  then `SIGKILL` after `runs.stop_grace_seconds` (default 600). It should checkpoint into the
  output directory and exit `0` (`143` is also accepted after a stop).
- **Exit code:** non-zero means the run is `failed`. Outputs are uploaded either way.

### 3.2 Dataset

Referenced as either of:

- `"dataset": { "bucket", "prefix" }` (a folder). The server requires **at least one object**
  under the prefix. The job downloads every object under it into `GISKARD_DATASET_DIR`, keeping
  the path relative to the prefix: `datasets/reviews/v3/train/a.parquet` with prefix
  `reviews/v3/` lands at `<dataset dir>/train/a.parquet`. Keys ending in `/` (folder markers) and
  keys containing a `..` segment are skipped.
- `"dataset": { "bucket", "key" }` (a single object). The object is downloaded to
  `<dataset dir>/<basename of key>`.

The whole dataset is copied to the node's local disk (`skypilot.disk_size_gb`) before training
starts, so size datasets with that in mind. The job log reports each transfer's size, duration and
throughput, e.g. `[giskard] downloaded 812 objects, 40213.5 MB in 212.4 s (1515 Mbit/s) [r2:giskard-datasets]`.

**Prepared datasets.** If the trainer derives a large working set from a compact source (for
example a `context_cache/` built from `vroot.h5`), and the derivation is deterministic, build it
once on CPU and upload source plus derived data as one immutable prefix, ideally in a store near
the GPUs (`r2`). Name the prefix after the build's hash so a change of build parameters gets a
new prefix. The trainer should use the derived data when it is present instead of rebuilding it,
which would otherwise be paid for at GPU rates on every run.

### 3.3 Training config

`config` is one entry, or a list of 1 to 8 entries applied in order (base first, overrides
last; e.g. a shared baseline object plus a small inline experiment). Each entry is one of:

- `{ "format": "json", "value": {...} }` or `{ "format": "yaml", "value": "..." }` (inline; all
  of a run's inline configs together are limited to `runs.max_inline_config_bytes`, default
  256 KiB). The server writes them to `<results_location>/<run-id>/inputs/config.json|yaml`
  (`config-<n>.json|yaml` for entry *n* of a list) when the run starts.
- `{ "object": { "bucket", "key" } }`, an object in an `allowed_config_locations` location.

The trainer receives each config as a local file named `<n>-<base name of the key>`, e.g.
`1-baseline.yaml`, `2-config-2.yaml` (characters other than letters, digits, `.`, `_` and `-`
become `_`). Name config objects with a `.json`, `.yaml` or `.yml` extension so the trainer can
tell the format. How the files combine is up to the trainer; `giskard_trainer` 0.3.0 and later
merge mappings recursively, with later files winning.

**Assets.** Files a config refers to by a relative path (e.g. `regime_map_path:
regime-map-40a.json`) go in the run's optional `assets` list, up to 16 `{store?, bucket, key}`
objects in an `allowed_config_locations` location. The job downloads each one into the same
directory as the configs under the key's base name, so the relative path resolves there. Base
names must be unique, use only letters, digits, `.`, `_` and `-`, and must not start with
`<digits>-` (that is how config files are named).

## 4. When the server checks inputs

The server's own key for each store is used for these checks:

1. **On create and update:** the reference must be in an allowlisted location. Then the server
   sends `HeadObject` for the wheel, a single-object dataset and a config object, and
   `ListObjectsV2` (MaxKeys=1) for a dataset prefix, in the reference's store. A missing object
   returns `422 invalid_run` with a message like
   `trainer object minio:giskard-artifacts/wheels/x.whl does not exist`. If the store can't be
   reached, the call returns `502 storage_unavailable`.
2. **On start:** the same checks run again.
3. **On the GPU node:** the job, using the job key, downloads the inputs at setup and run time.
   This can be much later than the start call because the job may wait in a queue. If the object
   is gone or changed by then, the job fails or trains on the new content.

**Producer rule:** finish uploading an object before giving its reference to the API. Keep it
unchanged until every run that uses it has finished.

## 5. Results layout (owned by the server and job)

For each run, under `storage.results_location` (for example `r2:giskard-results/runs/`), in
the results store:

```
<results_location>/<run-id>/
  inputs/config[-<n>].json|yaml  server: staged inline config(s)
  control/STOP                server: graceful-stop marker, which the job polls every 15 s
  control/exit.json           job: {"exitCode", "stopRequested", "runtimeLimitReached", "uploadExitCode"}
  outputs/...                 job: everything the trainer wrote to --output, same relative paths
```

Incremental runs ([INCREMENTAL_WORKSPACES.md](INCREMENTAL_WORKSPACES.md)) use a different
layout, which needs a results location whose prefix ends in `runs/`. Every object is created
once and never overwritten, except `clade.json`:

```
<results root>/runs/<run-id>/
  inputs/...                  trainer: initial inventory and provenance, configs, fetched caches
  outputs/dataset/...         trainer: only new or changed files, plus the final trainer-artifacts.json
  outputs/provenance.json     trainer, written last: where every file of the workspace is stored
  control/exit.json           trainer: exit status, inventory digest, upload counts
<results root>/cache/<dataset fingerprint>/context_cache/<name>   trainer: shared caches
<results root>/clades/<anchor run-id>/clade.json                  server: clade record
```

- Outputs are uploaded when the trainer exits, even if it failed or was stopped. Nothing is
  uploaded while it is still running.
- `GET /api/runs/:id/results` returns the listing of `outputs/` with its `store`, `bucket` and
  `prefix` (refreshed by `POST /api/runs/:id/collect`, at most 10,000 objects). Each entry has a
  presigned GET URL signed for the results store's `public_endpoint`, which expires after
  `storage.presign_ttl_seconds` (default 900).
- Consumers with their own credentials for the results store can read `outputs/` directly. The
  run's `results` field gives the exact `store`, `bucket` and `prefix`.
- Result objects are kept until someone deletes them; on R2 a lifecycle rule (e.g. expire bulky
  logs after 30 days) keeps storage costs down.
- Deleting a run through the API does **not** delete its objects.

## 6. Endpoints, credentials and bandwidth

Each store (the `minio` section and every entry of `stores`) has three endpoints:

| Key | Used by | Must be reachable from |
|---|---|---|
| `endpoint` | Server (checks, listing, staging config, stop marker) | The server pod |
| `public_endpoint` (default: `endpoint`) | Host in presigned download URLs | Browsers and result consumers |
| `job_endpoint` (default: `public_endpoint`) | Training job | Lambda.ai GPU nodes over the internet |

For Cloudflare R2 all three are `https://<account-id>.r2.cloudflarestorage.com`, with
`region: auto`.

- Addressing is path-style (`https://host/bucket/key`) when `force_path_style: true` (the default).
  Signatures are SigV4 with the store's `region`.
- Checksums are only sent when an operation requires them, for compatibility with stores that
  reject newer boto3 defaults.
- The job gets endpoints and keys **only for the stores its run uses**, as
  `GISKARD_S3_<STORE>_*` variables (keys as SkyPilot secrets, which SkyPilot redacts).
- **Bandwidth cap:** a store's `job_max_mbps` limits the job's transfers with that store (all
  concurrent transfers share it), e.g. to leave headroom on a home uplink. Without it, transfers
  run at full speed with 16 parallel streams.
- Producers can write through whichever endpoint they can reach.
- **Server-side keys:** each store's keys can live in their own Kubernetes Secret
  (`secrets.stores.<name>.existingSecret` in the chart), e.g. for R2:

  ```bash
  bin/create_secret.py store r2 --from-env-file r2.env \
      --endpoint https://<account-id>.r2.cloudflarestorage.com --verify giskard-datasets
  ```

  This creates `r2-credentials` with keys `access_key` / `secret_key` (`--job --force` adds
  `job_access_key` / `job_secret_key`).

### Required permissions

| Principal | Needs |
|---|---|
| **Producer** (your project) | Write (`s3:PutObject`, plus `s3:ListBucket` if it checks for existing keys) on its trainer, dataset and config locations. No access to the results location is needed. |
| **Server key** of each store (`access_key`) | `s3:ListBucket` + `s3:GetObject` on that store's trainer, dataset and config buckets; `s3:ListBucket`, `s3:GetObject`, `s3:PutObject` on `results_location` if it is in this store. |
| **Job key** of each store (`job_access_key`, default: the server key) | `s3:ListBucket` + `s3:GetObject` on that store's input buckets (ListBucket is required for prefix datasets); `s3:GetObject` + `s3:PutObject` on `results_location` if it is in this store. This key is sent to the GPU nodes, so keep it read-only on inputs where the store allows it. |

[`QUICKSTART.md` §2](QUICKSTART.md#2-minio) has a working `mc` policy example for MinIO. R2 API
tokens grant one permission level (read, or read and write) on the buckets they list, so read-only
inputs with writable results need two tokens. With a single read-write token, an R2 bucket lock
rule on the dataset bucket stops jobs from overwriting or deleting datasets.

## 7. Checklist for a producer

1. Ask the operator for the deployment's stores and their endpoints, the
   `allowed_trainer_locations`, `allowed_dataset_locations` and `allowed_config_locations`, and
   get a write-scoped key for each store you upload to.
2. Build the trainer as a wheel with a valid filename. It should expose a module that accepts
   `--dataset DIR --config FILE --output DIR`, handles `SIGTERM`, and writes everything it wants
   kept to the output directory.
3. Upload the wheel, dataset and (optionally) config under versioned keys inside those locations.
   Don't overwrite them later. For a large prepared dataset, use the store near the GPUs.
4. Create the run with those references, for example:

   ```json
   {
     "name": "reviews-v3",
     "trainer": { "bucket": "giskard-artifacts", "key": "wheels/my_trainer-1.0.0-py3-none-any.whl", "entrypoint": "my_trainer" },
     "dataset": { "store": "r2", "bucket": "giskard-datasets", "prefix": "reviews/v3/" },
     "config":  { "object": { "bucket": "giskard-artifacts", "key": "configs/my_trainer/reviews-v3.yaml" } },
     "compute": { "gpuType": "H100", "gpuCount": 8, "maxRuntimeMinutes": 240 }
   }
   ```

5. A `422 invalid_run` lists every problem in `details`, such as a location that isn't approved,
   a missing object or a bad filename.

## Source of truth

If this document and the code disagree, the code is right:

- `src/giskard_wb_api/runs/validation.py`: naming rules.
- `src/giskard_wb_api/runs/service.py`: allowlist and existence checks, config staging, stop
  marker, results listing.
- `src/giskard_wb_api/skypilot/task.py`: job setup and run scripts, download and upload behaviour,
  results layout.
- `src/giskard_wb_api/storage.py`: the server's S3 clients, one per store.
- `src/giskard_wb_api/config.py`: stores, location syntax and the default store.
- `config.yaml.example`: every config key and its default.
