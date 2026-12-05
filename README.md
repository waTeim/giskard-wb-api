# giskard-wb-api — Giskard training-run API

A Python (FastAPI) HTTP API for creating and controlling Giskard training runs.
Runs execute as **SkyPilot managed jobs on Lambda.ai**. Inputs and outputs live in
**MinIO**. Callers authenticate with **OIDC bearer access tokens**. The spec is in
[docs/giskard-wb-api.md](docs/giskard-wb-api.md).

To deploy it on Kubernetes with Keycloak and MinIO and run a first job, follow
[docs/quickstart.md](docs/quickstart.md). Projects that put trainers, datasets or configs in
MinIO, or read run outputs, should see [docs/storage.md](docs/storage.md).

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[test]'            # add ,local-sky to run a SkyPilot API server locally
cp config.yaml.example config.yaml  # then fill in OIDC, MinIO, allowlists, SkyPilot endpoint
giskard-wb-api --config config.yaml # or: python -m giskard_wb_api --config config.yaml
pytest
```

Requires Python ≥ 3.11. SkyPilot is pinned to 0.14.0, the same release as the Helm chart's
SkyPilot dependency.

### Docker image

Build settings live in `config.mk`, which is not committed. Run `make config` to create it from
`config.mk.example`, then edit it. Any setting given on the command line overrides `config.mk`.

```bash
make config                                 # create config.mk; set REGISTRY etc. there
make build                                  # giskard-wb-api:<pyproject.toml version> and :latest
make push                                   # build, then push (REGISTRY from config.mk)
make push REGISTRY=ghcr.io/your-org TAG=dev # one-off override
docker run -p 8080:8080 -v giskard-data:/data \
  -v "$PWD/config.yaml:/etc/giskard-wb-api/config.yaml:ro" ghcr.io/your-org/giskard-wb-api:latest
```

The image reads `/etc/giskard-wb-api/config.yaml` unless you pass `--config`. It contains the
SkyPilot client only, so `skypilot.api_server_endpoint` must point at a SkyPilot API server that
has the Lambda.ai credentials. Set `server.database_path` to a file under the `/data` volume, e.g.
`/data/giskard-wb-api.db`.

### Configuration

All settings come from one YAML file, passed with `--config` (default
`/etc/giskard-wb-api/config.yaml`). [`config.yaml.example`](config.yaml.example) documents every
key. The server does not read environment variables. It validates the whole file at startup and
refuses to start if a key is unknown, missing or invalid, listing every problem.

Object storage is one or more named S3-compatible stores: the `minio` section, plus any under
`stores` (for example Cloudflare R2 for large datasets and results). Locations are written
`[store:]bucket[/prefix]`. See [docs/storage.md](docs/storage.md).

Credentials (`minio.access_key`, `minio.secret_key`, `minio.job_access_key`,
`minio.job_secret_key`, the same four under `stores.<name>.`, and
`skypilot.service_account_token`) can be written inline, which is convenient for local
development. Alternatively, put each one in its own file in `secrets_dir`, named by its config
key (for example `secrets/minio.secret_key` or `secrets/stores.r2.secret_key`). A credential may
not be given both ways.

### Kubernetes (Helm)

The chart in `chart/` deploys the server:

- `values.config` is rendered into a ConfigMap and mounted as `/etc/giskard-wb-api/config.yaml`.
  Changing it rolls the pod.
- Credentials come from a Secret mounted as files at `/etc/giskard-wb-api/secrets`, the server's
  `secrets_dir`, one file per config key (`minio.access_key`, `minio.secret_key`, and so on).
  Use `secrets.existingSecret` with any key names, and map them in `secrets.keys` (for example
  `minio.access_key: accesskey`); only mapped keys are mounted. Or let the chart create the
  Secret from `secrets.values`.
- A store can instead have its own Secret, mounted into the same directory:
  `secrets.stores.<name>.existingSecret` (keys `access_key` / `secret_key` by default, remapped
  with `secrets.stores.<name>.keys`). This keeps a Secret shared with other systems unchanged.
  `bin/create_secret.py store <name>` creates one (`bin/create_secret.py lambda` creates the
  Lambda.ai Secret).
- The pod has no environment variables for the server; the chart passes
  `--config /etc/giskard-wb-api/config.yaml`.
- The database is stored on a PVC at `/data`.
- The Ingress gets its TLS certificate from cert-manager. Set the issuer with
  `ingress.certManager.issuer` and `ingress.certManager.issuerKind`.
- The chart runs exactly one replica with the `Recreate` strategy, because of SQLite.
- The official SkyPilot chart (`skypilot`, from https://helm.skypilot.co, version 0.14.0) is a
  dependency. It deploys the SkyPilot API server, which holds the Lambda.ai key and runs the
  managed-jobs controller. giskard-wb-api stays a lightweight client of it.
  - SkyPilot is limited to Lambda.ai. The jobs controller runs inside the API server pod
    (`jobs.controller.consolidation_mode`), not as a separate VM on Lambda. SkyPilot gets no
    Kubernetes access and creates no RBAC, so installing needs only namespace-level rights.
  - When installing without `make install`, first run `helm repo add skypilot https://helm.skypilot.co`
    and `helm dependency build chart`.
  - The API server needs the `lambda-credentials` Secret (key `api_key`). Create it yourself, or
    set `lambdaCredentials.create=true` and `lambdaCredentials.apiKey`.
  - The SkyPilot dashboard is not exposed by default, and in-cluster requests to SkyPilot are not
    authenticated. On a shared cluster, set `networkPolicy.enabled=true` so only giskard-wb-api pods can
    reach the API server. For debugging, use
    `kubectl port-forward svc/<release>-api-service 46580:80`. To expose the dashboard, enable `skypilot.ingress` together with
    `skypilot.auth.oauth` (OIDC). Then create a SkyPilot service account token and store it as
    `skypilot.service_account_token` in giskard-wb-api's Secret.
  - To use an existing SkyPilot deployment instead, set `skypilot.enabled=false` and
    `config.skypilot.api_server_endpoint`.
  - Keep the subchart version and `skypilot` in `pyproject.toml` on the same release.

```bash
cp values.yaml.example values.yaml                  # edit: image, OIDC, MinIO, hosts, secrets
kubectl create namespace giskard
kubectl config set-context --current --namespace giskard   # make install uses this namespace
bin/create_secret.py lambda --from-file lambda-api.key   # needs: pip install kubernetes
make install                                        # helm upgrade --install, see below
helm test giskard-wb-api -n giskard
```

`make install` registers the SkyPilot Helm repository if needed, fetches the chart dependencies
pinned in `chart/Chart.lock`, and runs `helm upgrade --install` in the current kubectl context's namespace. The release name,
values file and extra Helm arguments are `RELEASE`, `VALUES` and `HELM_ARGS`, set in
`config.mk` or on the command line (e.g. `make install HELM_ARGS="--wait --kube-context prod"`).
When `REGISTRY` is set, it deploys the image `make push` publishes (`IMAGE_NAME`:`TAG`),
overriding `image.*` in the values file.

## Architecture

```
HTTP (FastAPI) ── auth.py: OIDC access-token validation (PyJWT, issuer JWKS)
   │
   ├─ configs/routes.py → configs/service.py (saved configs; locked once used)
   │                         └─ configs/store.py  SQLite table next to runs (same database)
   └─ runs/routes.py → runs/service.py (state machine, authorization)
                          ├─ runs/store.py       SQLite: run definitions, job IDs, state
                          ├─ storage.py          Object stores via S3 API (boto3): checks, listing, presigned links
                          └─ skypilot/client.py  SkyPilot SDK, called on a thread pool
                               └─ skypilot/task.py builds the managed-job task (fixed scripts + env vars)
```

The server is asyncio-based. The SkyPilot SDK and boto3 are synchronous, so their calls run in
worker threads and the event loop keeps serving requests:

- SkyPilot calls use a dedicated pool of `skypilot.threads` threads. Each call is limited to
  `skypilot.request_timeout_seconds`. A call that times out is reported as failed, but its thread can't
  be interrupted and finishes in the background.
- A launch request returns immediately. The server then polls the request's status every 5 s,
  for up to `skypilot.launch_timeout_seconds`, instead of holding a thread while the GPU node is
  provisioned.

A poller (`runs.status_poll_interval_seconds`) reconciles active runs against SkyPilot. Every
run's state, launch request ID and job ID are persisted, so a restarted server picks up
where it left off.

## API

All endpoints need `Authorization: Bearer <access token>`. There are no roles: every
authenticated caller can see and control every run. Each run records its creator, keyed by
`(iss, sub)`, and `mine=true` lists only the caller's own runs.

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/runs` | Create a draft. `201` |
| `GET` | `/api/runs?limit&offset&mine=true` | List runs |
| `GET` | `/api/runs/:id` | Full definition and state |
| `PATCH` | `/api/runs/:id` | Only in `draft`, otherwise `409` |
| `DELETE` | `/api/runs/:id` | Only in `draft` or a terminal state. `204` |
| `POST` | `/api/runs/:id/start` | `202`. Idempotent: retries never submit twice |
| `POST` | `/api/runs/:id/stop` | `202`. Graceful stop (see below) |
| `POST` | `/api/runs/:id/abort` | `202`. Cancels the SkyPilot job |
| `GET` | `/api/runs/:id/status` | State, SkyPilot status, errors, cancellation outcome |
| `GET` | `/api/runs/:id/logs?tail=1000` | Job logs from SkyPilot |
| `POST` | `/api/runs/:id/collect` | `202`. Re-list outputs from MinIO in the background |
| `GET` | `/api/runs/:id/results` | Last collected listing, with presigned GET URLs |
| `GET` | `/api/runs/:id/checkpoints` | Resumable training checkpoints in a finished run's outputs ([run_extension.md](docs/run_extension.md)) |
| `POST` | `/api/runs/:id/extend` | New draft that forks or continues a finished run's training. `201` |
| `GET` | `/api/runs/:id/clade` | The clade of a finished incremental run: anchor, members, caches used ([incremental_workspaces.md](docs/incremental_workspaces.md)) |
| `GET`, `POST` | `/api/runs/:id/bundles` | A run's model as one `.tar.gz`, built by the server into one of `storage.bundle_locations` (automatically for verified models) ([model_bundles.md](docs/model_bundles.md)) |
| `GET` | `/api/options` | Configured GPUs, stores, source locations, results destinations, limits (for dropdowns) |
| `GET` | `/api/browse?kind&location&path&limit&cursor` | One folder level of an approved source location |
| `POST` | `/api/configs` | Save a config. `201` |
| `GET` | `/api/configs?limit&offset&mine=true` | List saved configs (without their content) |
| `GET` | `/api/configs/:id` | Full config, including `value` |
| `PATCH` | `/api/configs/:id` | Only while unlocked, otherwise `409 config_locked` |
| `DELETE` | `/api/configs/:id` | Only while unlocked, otherwise `409 config_locked`. `204` |
| `POST` | `/api/configs/:id/copy` | New unlocked copy; optional body `{ "name": "..." }`. `201` |

Create body:

```json
{
  "name": "sentiment fine-tune",
  "trainer": { "bucket": "giskard-artifacts", "key": "wheels/my_trainer-1.0.0-py3-none-any.whl", "entrypoint": "my_trainer" },
  "dataset": { "bucket": "giskard-datasets", "prefix": "reviews/" },
  "config":  { "format": "json", "value": { "epochs": 3 } },
  "compute": { "gpuType": "H100", "gpuCount": 8, "maxRuntimeMinutes": 240 }
}
```

- `dataset` can be `{ bucket, prefix }` or `{ bucket, key }`.
- `destination` (optional) is a results location `id` from `/api/options`.
- `config` can be `{ format: "json", value: {...} }`, `{ format: "yaml", value: "..." }`,
  `{ object: { bucket, key } }`, or `{ configId: "..." }` (a saved config, see below).
- Every object reference may also name its `store`. Without one, the server uses the one store
  whose approved locations match, and records it on the run.
- Buckets and prefixes must fall inside the `storage.allowed_*_locations` allowlists.
- GPU type and count must be listed in `runs.gpus`.
- The wheel, dataset and config object must exist. This is checked when the run is
  created or updated, and again at `start`.

### Options

`GET /api/options` returns what the server accepts, so a UI can offer dropdowns instead of
free-text fields. It never includes endpoints or credentials:

```json
{
  "gpus": [{ "type": "A100-80GB", "label": "NVIDIA A100 80 GB", "counts": [1, 2, 4, 8] }],
  "stores": [{ "name": "minio", "label": "minio", "default": true }],
  "trainerLocations": [{ "id": "minio:giskard-artifacts/wheels/", "label": "...", "store": "minio", "bucket": "giskard-artifacts", "prefix": "wheels/" }],
  "datasetLocations": [{ "id": "r2:giskard-datasets/expanded/", "label": "Expanded datasets (R2)", "description": "...", "store": "r2", "bucket": "giskard-datasets", "prefix": "expanded/" }],
  "configLocations": [],
  "resultsLocations": [{ "id": "minio:giskard-results/runs/", "label": "...", "store": "minio", "bucket": "giskard-results", "prefix": "runs/", "default": true }],
  "limits": { "maxRuntimeMinutes": 1440, "maxInlineConfigBytes": 262144, "maxConfigs": 8, "maxAssets": 16 },
  "defaults": { "entrypoint": "giskard_trainer" }
}
```

Labels come from the config file (`label` on a store, `{counts, label}` for a GPU,
`{location, label, description}` for a location). Without one, the label is the type, store name or
location `id`. To use a location in a run, copy its `store` and `bucket` into the reference and
start the key or prefix with its `prefix`, or pick the object with `/api/browse`.

A run chooses where its outputs go with `"destination": "<resultsLocations id>"`, on create or
in a draft `PATCH`. Without one, it uses the default (the first `storage.results_location`). The run
records the choice as `results.location`, next to the resulting `store`, `bucket` and `prefix`.

### Browsing locations

`GET /api/browse?kind=dataset&location=r2:giskard-datasets/expanded/&path=t40/` lists one
level (delimiter `/`) of an approved location, so the UI can offer the actual wheels, datasets and
config files:

- `kind` is `trainer`, `dataset` or `config`. `location` is an `id` from that kind's options list.
  Any other location returns `404`.
- `path` is a folder relative to the location's prefix: empty or ending in `/`, with no `..`.
- `limit` is 1 to 1000 (default 200). When `nextCursor` is returned, pass it back as `cursor`.

```json
{
  "kind": "dataset", "location": "r2:giskard-datasets/expanded/", "store": "r2", "bucket": "giskard-datasets",
  "path": "t40/", "prefix": "expanded/t40/",
  "folders": [{ "name": "context_cache", "path": "t40/context_cache/", "prefix": "expanded/t40/context_cache/" }],
  "objects": [{ "name": "vroot.h5", "key": "expanded/t40/vroot.h5", "size": 1048576, "lastModified": "2026-11-20T10:00:00.000Z" }]
}
```

A folder's `prefix` can be used as a dataset `prefix`, and an object's `key` as any object
reference's `key`, together with `store` and `bucket`. Browse into a folder by passing its `path`.

### Saved configs

Save a config once with `POST /api/configs` and point runs at it with `{ "configId": "..." }`:

```json
{ "name": "baseline", "description": "optional", "format": "yaml", "value": "epochs: 3\n" }
```

`format` and `value` follow the same rules as an inline run config: the same size limit, and the
content must be an object or mapping. A config can be edited and deleted until a run that uses it
is started. `start` then locks it, in the same transaction as the run's state change:
`locked: true`, `lockedAt`, and the run's ID added to `usedBy`. From then on `PATCH` and `DELETE`
return `409 config_locked`, the name included. A locked config can still be used by any number of
new runs. To change it, `POST /api/configs/:id/copy` and edit the copy. When it is submitted, each
run copies the config's content to its own `inputs/` prefix.

A draft run sees edits made to its configs until it starts. If a saved config is deleted before
the run starts, `start` returns `422` and the run stays in `draft`.

### States

`draft → submitting → queued → running → succeeded | failed`, plus:

- `stopping → stopped` after a stop request.
- `aborting → aborted` after an abort.

| Field | Meaning |
|---|---|
| `statusUncertain: true` | The last SkyPilot check failed or the job could not be found. `state` may be stale. |
| `cancellation` | Whether SkyPilot accepted the cancel. |
| `lastError` | The most recent error. |

A run only becomes `aborted` once SkyPilot reports `CANCELLED`. If the cancel call
fails, the run stays `aborting`, the error is recorded, and calling `abort` again
retries it.

## Trainer contract (the remote job)

**Setup.** The job downloads the wheel and creates a venv for it. If the node's Python (3.10 on
Lambda) satisfies the wheel's `Requires-Python`, the venv uses it with `--system-site-packages`, so
the Lambda stack's PyTorch stays visible. Otherwise the venv gets a uv-managed Python that does,
and PyTorch is installed from PyPI. Then it `pip install`s the wheel.

**Run.** The job downloads the dataset and config, then runs:

```
python -m <entrypoint> --dataset <dir> --config <file> [--config <file> ...] --output <dir>
```

A run's `config` may be a list of configs (for example a baseline object plus an inline
override); the job passes them in order as repeated `--config`. Files a config refers to by a
relative path (e.g. a regime map) go in the run's `assets` list and are placed next to the configs. The paths are also available as
`GISKARD_DATASET_DIR`, `GISKARD_OUTPUT_DIR` and, for a single config, `GISKARD_CONFIG_PATH`. When the trainer exits, everything in the output directory is
uploaded to `<storage.results_location>/<run-id>/outputs/`. This happens even when training
fails, so partial checkpoints are kept.

**Incremental workspaces.** A `giskard_trainer` 0.7.1+ run on a sealed dataset doesn't download
the dataset or upload its whole output. The trainer stages verified inputs and publishes only
its new files, through a file-operation helper the job provides. Related runs form clades that
share caches and checkpoints. See [incremental_workspaces.md](docs/incremental_workspaces.md).

**Graceful stop.** `stop` writes a marker object to `<run>/control/STOP`. The job checks
for it every 15 s. When it finds the marker, the job sends the trainer `SIGTERM` and then
`SIGKILL` after `runs.stop_grace_seconds`. Outputs are uploaded either way. The trainer should
handle `SIGTERM` by writing a checkpoint and exiting with code 0 (code 143 is also
accepted). A job that exits cleanly after a stop ends as `stopped`.

**Abort.** Calls `sky jobs cancel` and does not wait for a checkpoint.

**Runtime limit.** When `maxRuntimeMinutes` is reached, the trainer gets the same
SIGTERM-then-SIGKILL sequence, and the job exits with code 124 (state `failed`).

## Security notes

- Lambda.ai, SkyPilot and MinIO credentials stay on the server.
  - The job's MinIO key goes to SkyPilot as a task `secret`, which SkyPilot redacts.
  - SkyPilot errors and logs are scrubbed of the configured keys before they are stored
    or returned.
  - Request logs redact `Authorization`.
- Client input never becomes shell syntax.
  - The setup and run scripts are constants. Run values reach them only as
    always-quoted environment variables.
  - Object keys, module names and GPU types are validated against strict patterns
    and allowlists.
- ID tokens are rejected in two ways:
  - The audience check: ID tokens are issued for the client ID, not the API.
  - Explicit checks for `nonce`, `at_hash`, `typ: ID` and an `id_token+jwt` header.
  - Set `oidc.require_at_jwt_type: true` if your IdP issues RFC 9068 tokens.
- Results are listed only under the run's own prefix. Download links are presigned
  against `minio.public_endpoint` and expire after `storage.presign_ttl_seconds`.

## Limitations

- This is designed for a single server instance. SQLite runs in WAL mode, and background
  work is de-duplicated within one process.
- If the server crashes before SkyPilot acknowledges a launch request, the run is not
  resubmitted, to avoid creating duplicate jobs. The server looks for the job by its
  deterministic name (`giskard-<run-id>`). If it finds no job within 2 minutes, it marks
  the run `failed`.
- To retry a finished run, create a new one. `start` only accepts `draft` runs.
