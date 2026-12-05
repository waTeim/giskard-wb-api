# Giskard Workbench: frontend brief

Instructions for designing and building a single-page app (SPA) for the giskard-wb-api training-run
API. Everything about the API below is taken from the server's code; don't invent endpoints or
fields that aren't listed here.

## Product

Giskard Workbench lets a machine-learning engineer define a GPU training run, launch it on
Lambda.ai GPUs, watch it, stop it, and download what it produced. A run is:

- a **trainer**: a Python wheel already uploaded to MinIO (S3-compatible storage),
- a **dataset**: a MinIO prefix (a folder) or a single object,
- a **config**: inline JSON, inline YAML, or a MinIO object,
- **compute**: GPU type, GPU count and an optional runtime limit.

The server does the work; the app is a control panel. There is one user today (the operator), and
every signed-in user can see and control every run. The tone is a focused engineering tool: dense
but calm, readable at a glance, nothing decorative.

## Users and main tasks

1. See all runs and their state at a glance, newest first.
2. Create a run (usually by copying a previous one and changing a few fields), then start it.
3. Watch an active run: state, timings, live logs.
4. Stop a run gracefully (the trainer checkpoints) or abort it immediately.
5. Browse and download a finished run's outputs.
6. Edit or delete drafts; delete finished runs.

## Screens

### Sign-in
Redirects to Keycloak. There is no username/password form in the app.

### Runs list (home)
- Table: name, state badge, GPU (e.g. `8 × H100`), created by (`owner.name`, falling back to
  `owner.subject`), created, duration (`startedAt` to `finishedAt`, or to now while running).
- A filter toggle **All runs / My runs** (`mine=true`), and pagination (`limit`/`offset`, `total`).
- A **New run** button. Each row has a **Duplicate** action that opens the create form pre-filled.
- Refreshes on its own every 10 s while any visible run is active.

### Run detail
- **Header:** name, state badge, primary actions for the current state (see the state table), and an
  overflow menu (Duplicate, Delete).
- **Status panel:**
  - `message`, and `lastError` in an error style.
  - Timestamps: submitted, started, finished, last checked.
  - SkyPilot job ID and raw `skyStatus`, in small monospace, for debugging.
  - A visible warning when `statusUncertain` is true: "Status may be out of date: the last check
    against SkyPilot failed".
  - When `cancellation.accepted` is false, show `cancellation.error` and offer **Retry abort**.
- **Model bundles** (runs with a recorded incremental publication, when `GET /bundles` says
  `enabled`): a section listing the run's bundles by `name`. For each, show the state, the
  location (by its `options.bundleLocations` label), `size`,
  `verification` (warn on `fail`) and a **Download** link (`url`). Poll while one is
  `building`, and show `error` on a failed one. Offer **Build bundle**: lineage (default:
  the run's own), location (a dropdown of `options.bundleLocations`, `default` preselected;
  hide it when there is only one), **Checkpoint history**, "Include dataset" and "Include caches".
  Fill the dialog from `GET /bundles/choices` when it opens:
  - **Checkpoint history** is a radio group:
    - **None** (`none`, the default);
    - **Sampled — for PC history** (`sampled`), labelled with its epochs
      (e.g. "10 checkpoints: 345, 350 … 390"), and recommended when history is wanted;
    - **All checkpoints** (`all`), marked as the maximum.
  - **Sampling** controls, shown when Sampled is chosen:
    - "Pick" select: Last before refresh (`last`), Random (`random`, with a seed field and a
      re-roll button), Median of a metric (`median`);
    - "Stay N epochs from refreshes" (`margin`, 0–3 is typical);
    - "Metric" for median: a select of common ones (`val_alignment_loss` (default),
      `context_predictor_to_future_centroid_top1`,
      `context_predictor_to_future_centroid_balanced_accuracy`, `prototype_nll_val`) plus free
      text.

    On every change, refetch `GET /bundles/choices?pick=&margin=&seed=&metric=` (debounced) to
    show the picked epochs, and for median their `metricValues`. Send the same fields as
    `sampling` in the POST.
  - **Back to the clade anchor** (`ancestors: true`) is a checkbox, enabled when a history is
    chosen and `options.ancestors.path` is non-empty:
    - label it with the path, e.g. "Include j41a_plus150 (to epoch 340) and j41a (to epoch 180)";
    - show the size of the chosen history with ancestors: `options.ancestors.sampled` or `.all`,
      with `epochs` for sampled;
    - a ready bundle lists `ancestry`; show it.
  - **Sizes:** show each choice's size (`bytes`, before compression) next to it. Disable an
    option with `available: false` and show its `reason` as a tooltip.
  - **Dataset and caches:** their sizes are what each would add.

  Default bundles appear without any request, once a run publishes a verified model. A
  ready sampled bundle lists `historyEpochs`; show them.
- **Extend** (terminal runs, in the header): a dialog that calls `GET /checkpoints`, then
  `POST /extend`, and opens the new draft in the form for review. See
  [run_extension.md](run_extension.md) for the full behaviour.
  - **Continue** is offered when a lineage has `latest`.
  - **Fork** shows a lineage picker (only when there are several) and an epoch picker. Only
    `forkable` epochs are enabled, and `freezeEpoch` is marked. It also asks for "more epochs".
    Preselect the run's own lineage (`own: true`, listed first), not an ancestor's; label
    inherited ones as such, e.g. "j41a · inherited".
  - Both prefill compute from the parent. Prompt for a longer `maxRuntimeMinutes`, since the
    inherited limit is usually too short.
  - On a run with `extension`, show "Fork of <parent> at epoch E (+N)" or "Continuation of
    <parent>", linking to `extension.parentRunId`.
- **Clade tab:** shown when the run has `publication.clade` (see "Clades" below). It holds the
  family tree of the runs that share the run's training history.
- **Definition tab:** a read-only view of trainer, dataset, config and compute. Each config layer is shown
  in order, as formatted JSON or YAML, or as the object path. Drafts get an **Edit** button.
- **Logs tab:** a monospace log viewer, auto-refreshing every 5 s while the run is active.
  - A "lines" selector: 1000 (default), 5000 or 20000.
  - Follow-tail behaviour (stays scrolled to the bottom unless the user scrolls up), plus copy and
    wrap toggles.
  - Before a job exists the API returns `409 no_job`; show "Logs appear once the job is submitted".
- **Results tab:** a file list of `path`, size (human-readable) and last modified, each with a
  **Download** link.
  - A **Refresh listing** button that calls collect, and shows "Collecting..." while `collecting` is
    true.
  - `collectedAt` ("Listed 3 min ago"), a notice when `truncated` is true, and `error` if listing
    failed.
  - Empty state: "No outputs listed yet". Results are not listed automatically when a run ends, so
    the app calls collect once when it first sees a run in a terminal state with no `collectedAt`.

### Create / edit run (form, full page or wide drawer)
- **Name**: 1 to 128 characters.
- **Trainer**: bucket, wheel key (must end in `.whl`), and entrypoint (a Python module name,
  default `giskard_trainer`, collapsed under "Advanced").
- **Dataset**: a segmented control, **Folder (prefix)** or **Single object**, then bucket plus
  prefix (empty, or ending in `/`) or key.
- **Config**: an ordered list of layers (one by default), each a segmented control, **JSON**,
  **YAML** or **Object**. Layers can be added (up to 8), removed and reordered; later layers
  override earlier ones (typically a baseline object, then a small YAML override).
  - JSON and YAML get a code editor with syntax highlighting and inline parse errors. JSON must be an
    object; YAML must be a mapping. The limit is 256 KB for all inline layers together.
  - Object takes a bucket and key.
  - Send a single layer as a plain entry and several as a list.
- **Assets** (under "Advanced"): a list of bucket/key objects the configs refer to by file name.
- **Compute**: GPU type, GPU count, and max runtime in minutes (optional; leave empty for the
  server's maximum).
- Buttons: **Save draft**, and **Save and start**.
- Server-side checks the form can't do itself: the locations must be in the server's allowlists, the
  GPU type and count must be allowed, and the objects must exist. The API reports these as a `422`
  list of messages; show them in a summary above the buttons.

There is no API to browse buckets or upload files. Bucket, key and prefix are text inputs; remember
recently used values in localStorage and offer them as suggestions. There is also no endpoint listing
the allowed GPUs or locations, so the GPU type is a free-text input with suggestions (`H100`,
`A100-80GB`, `A10`), and the count is a number input.

### Confirmations
Built into the page (no browser dialogs):
- **Stop**: "The trainer gets SIGTERM within about 15 s, should save a checkpoint, and outputs
  are uploaded."
- **Abort**: "Cancels the job immediately. The trainer is not given time to checkpoint."
- **Delete**: "Deletes the run record. Outputs in MinIO are not deleted."

## Run states

`draft → submitting → queued → running → succeeded | failed`; also `stopping → stopped` and
`aborting → aborted`. `queued → unscheduled → (Start) submitting` when SkyPilot can't place the
job, e.g. no A10 in Lambda's catalog at that moment (workbench 0.6.1).

| State | Badge tone | Actions offered |
|---|---|---|
| `draft` | neutral | Start, Edit, Delete, Duplicate |
| `submitting` | in progress | Stop, Abort |
| `queued` | in progress | Stop, Abort |
| `running` | in progress (animated) | Stop, Abort |
| `stopping` | in progress / warning | Abort |
| `aborting` | warning | Retry abort only if `cancellation.accepted` is false |
| `succeeded` | success | Delete, Duplicate |
| `stopped` | neutral-success | Delete, Duplicate |
| `failed` | error | Delete, Duplicate |
| `aborted` | neutral | Delete, Duplicate |
| `unscheduled` | warning | **Start again** (primary), Edit, Delete |

Active states (the run must be polled) are `submitting`, `queued`, `running`, `stopping` and
`aborting`. Terminal states are `succeeded`, `failed`, `stopped` and `aborted`.

`unscheduled` is neither: nothing ran, so the run can be edited (e.g. another GPU type) and started
again with `POST /start`, keeping its parent, configs and trainer. It is the way to retry a fork or
continuation; Duplicate would lose the parent. Show `message` (it carries SkyPilot's reason) and
the count of `execution.previousAttempts`. Colour must not be the
only signal: badges carry the state's name, and in-progress badges also get an icon.

## Authentication

- **Identity provider**: Keycloak, using the OpenID Connect authorization code flow with PKCE (a
  one-time code check that replaces a client secret).
  - Use `oidc-client-ts` or an equivalent library.
  - The SPA is a public Keycloak client: no client secret ships to the browser.
- **Configuration**, read at runtime from `/config.json` served next to the app, so one build works
  in every environment:
  ```json
  {
    "apiBaseUrl": "https://giskard-api.example.com",
    "oidc": {
      "authority": "https://keycloak.example.com/realms/<realm>",
      "clientId": "giskard-ui",
      "scope": "openid profile"
    }
  }
  ```
- **Everything else** (sending tokens, refresh, error handling, CORS limits, presigned links,
  sign-out, Keycloak and server settings) is in [ui_auth.md](ui_auth.md), which is the
  authoritative reference.

## API

Base URL from config. JSON in and out. All `/api` endpoints require the bearer token.

| Method | Path | Success | Purpose |
|---|---|---|---|
| `GET` | `/api/runs?limit=50&offset=0&mine=true` | 200 `{runs, total, limit, offset}` | List runs, newest first. `limit` 1 to 200 |
| `POST` | `/api/runs` | 201 run | Create a draft |
| `GET` | `/api/runs/{id}` | 200 run | Full run |
| `PATCH` | `/api/runs/{id}` | 200 run | Change any top-level field (`draft` or `unscheduled` only) |
| `DELETE` | `/api/runs/{id}` | 204 | `draft` or terminal only |
| `POST` | `/api/runs/{id}/start` | 202 status | Start a draft or an `unscheduled` run. Safe to retry |
| `POST` | `/api/runs/{id}/stop` | 202 status | Graceful stop |
| `POST` | `/api/runs/{id}/abort` | 202 status | Immediate cancel |
| `GET` | `/api/runs/{id}/status` | 200 status | Lightweight state, for polling |
| `GET` | `/api/runs/{id}/logs?tail=1000` | 200 `{id, skyJobId, tail, logs}` | `logs` is one string. `tail` 1 to 20000 |
| `POST` | `/api/runs/{id}/collect` | 202 `{id, collecting, collectedAt?}` | Re-list outputs in the background |
| `GET` | `/api/runs/{id}/results` | 200 results | Last listing, with download URLs |
| `GET` | `/api/runs/{id}/checkpoints` | 200 checkpoints | Terminal runs only (`409` otherwise). Training histories and their resumable checkpoints, for the Extend dialog |
| `GET` | `/api/runs/{id}/clade` | 200 clade | The clade the run belongs to, with all its published members. `404 not_found` if it belongs to none. See "Clades" |
| `GET` | `/api/runs/{id}/bundles` | 200 bundles | The run's model bundles: one `.tar.gz` each, stored in the bundle location; ready ones carry a presigned `url`. `enabled: false` if no bundle location is configured. See [model_bundles.md](model_bundles.md) |
| `GET` | `/api/runs/{id}/bundles/choices?pick=&margin=&seed=&metric=` | 200 choices | For the Build bundle dialog (sampled histories picked as the query says; `options.sampling` echoes it, and a median adds `metricValues`): each bundleable lineage (`lineage`, `artifactLabel`, `own`, `verification`) with `options.history.{none,sampled,all}` (whole-bundle `{available, files, bytes}`; `sampled` adds `epochs`), `options.ancestors` (`path` of `{lineage, throughEpoch}`, and whole-bundle `sampled`/`all` reaching back to the clade anchor), `options.dataset` and `options.caches` (what they add). Unavailable options carry `reason`. Reads provenance (and, for median, epoch metrics): call when the dialog opens and on sampling changes (debounced); don't poll. See [model_bundles.md](model_bundles.md#choices) |
| `POST` | `/api/runs/{id}/bundles` | 202 bundle | Build a bundle. Body `{lineage?, history?: 'none'\|'sampled'\|'all', sampling?: {pick?: 'last'\|'random'\|'median', margin?, seed?, metric?}, ancestors?, dataset?, caches?, location?}` (`location`: a `bundleLocations` id; else the default). Returns the existing one if it is ready or building in that location. `409 bundles_disabled` / `409 no_bundle`, `422 invalid_bundle` for an unknown location, `404` for an unknown lineage |
| `POST` | `/api/runs/{id}/extend` | 201 run | New draft that forks or continues the run. Body `{mode: 'fork', fromEpoch, moreEpochs, lineage?, maxMovingEpochs?, artifactLabel?, runName?, name?, trainer?, compute?, destination?}` or `{mode: 'continue', name?, trainer?, compute?, destination?}`. `422 not_extendable` with the reason in `details` |
| `GET` | `/api/options` | 200 options | Dropdown data: GPUs and counts, stores, approved trainer/dataset/config locations, results destinations, limits. Fetch once per session |
| `GET` | `/api/browse?kind=&location=&path=&limit=&cursor=` | 200 listing | One folder level of a location, for file pickers |
| `GET` | `/api/configs?limit=50&offset=0&mine=true` | 200 `{configs, total, limit, offset}` | Saved configs, newest first, without `value` |
| `POST` | `/api/configs` | 201 config | Save `{name, description?, format, value}` |
| `GET` | `/api/configs/{id}` | 200 config | Full config, with `value` |
| `PATCH` | `/api/configs/{id}` | 200 config | Any subset of fields; `format` and `value` together. `409 config_locked` once used |
| `DELETE` | `/api/configs/{id}` | 204 | Unlocked only, otherwise `409 config_locked` |
| `POST` | `/api/configs/{id}/copy` | 201 config | Editable copy; optional body `{name}` |
| `GET` | `/healthz` | 200 `{ok: true}` | No auth |

### Create body (PATCH takes any subset of these fields)
```json
{
  "name": "sentiment fine-tune",
  "trainer": { "bucket": "giskard-artifacts", "key": "wheels/my_trainer-1.0.0-py3-none-any.whl", "entrypoint": "my_trainer" },
  "dataset": { "bucket": "giskard-datasets", "prefix": "reviews/" },
  "config":  { "format": "json", "value": { "epochs": 3 } },
  "compute": { "gpuType": "H100", "gpuCount": 8, "maxRuntimeMinutes": 240 }
}
```
- `dataset` is `{bucket, prefix}` or `{bucket, key}`.
- `destination` (optional) is a `resultsLocations` id; the default is used when omitted.
- `config` is `{format: "json", value: {...}}`, `{format: "yaml", value: "<yaml text>"}`,
  `{object: {bucket, key}}` or `{configId: "<saved config id>"}`, or a list of 1 to 8 of those, applied in order (base first, overrides
  last). The 256 KB inline limit applies to all inline entries together.
- `assets` (optional) is a list of up to 16 `{bucket, key}` objects the configs refer to by file
  name (e.g. a regime map); the job puts them next to the configs under their base names.
- `gpuCount` is an integer from 1 to 64.
- Requests are strict: numbers must be JSON numbers, not strings, and unknown fields are rejected.
  Omit optional fields rather than sending `null`.

### Options
`{gpus: [{type, label, counts}], stores: [{name, label, default}], trainerLocations, datasetLocations,
configLocations: [Location], resultsLocations: [Location & {default}], stagingLocations: [Location], bundleLocations: [Location & {default}], limits: {maxRuntimeMinutes, maxInlineConfigBytes, maxConfigs, maxAssets}, defaults: {entrypoint}}`,
where `Location` is `{id, label, description?, store, bucket, prefix}`. Show `label` in dropdowns and
`description` as help text. Picking a location fills the reference's `store` and `bucket` and prefills
the key or prefix with `prefix`. Pick the GPU count from the chosen GPU's `counts`. Offer
`resultsLocations` as a "Results destination" dropdown with the `default` entry preselected, and send the
chosen `id` as the run's `destination`. On a draft, preselect the one matching `run.results.location`.

### Browse (file picker)
`GET /api/browse?kind=trainer|dataset|config&location=<Location id>&path=<folder/>` returns
`{kind, location, store, bucket, path, prefix, folders: [{name, path, prefix}], objects: [{name, key, size, lastModified?}], nextCursor?}`.
Show it as a folder tree with breadcrumbs from `path`. Clicking a folder browses again with its `path`, and
"Load more" passes `nextCursor` as `cursor`. Selection fills the run field with `{store, bucket, key}` for
an object (trainer wheel, single-file dataset, config object, asset) or `{store, bucket, prefix}` for a
dataset folder. For trainers, only `.whl` objects should be selectable. Never let the user type a path
outside the chosen location: the API rejects it anyway (`404`/`400`).

### Saved config
`{id, name, description?, owner, createdAt, updatedAt, format: "json" | "yaml", value, locked, lockedAt?, usedBy: string[]}`.
`locked` becomes true when the first run that uses it starts. After that, show it read-only and offer
"Copy to edit". `usedBy` lists the run IDs that started with it.

### Run
Optional fields are omitted rather than sent as `null`.
```ts
type RunState = 'draft' | 'submitting' | 'queued' | 'running' | 'stopping' | 'stopped'
  | 'succeeded' | 'failed' | 'aborting' | 'aborted' | 'unscheduled';

type ConfigEntry =
  | { format: 'json'; value: object }
  | { format: 'yaml'; value: string }
  | { object: { store?: string; bucket: string; key: string } };

interface Run {
  id: string; name: string;
  owner: { issuer: string; subject: string; name?: string };
  createdAt: string; updatedAt: string;           // ISO 8601
  // `store` is optional in requests; the server fills it in on the saved run.
  trainer: { store?: string; bucket: string; key: string; entrypoint: string };
  dataset: { store?: string; bucket: string; prefix: string } | { store?: string; bucket: string; key: string };
  config: ConfigEntry | ConfigEntry[];  // a list is applied in order, base first
  assets?: { store?: string; bucket: string; key: string }[];  // files next to the configs
  compute: { gpuType: string; gpuCount: number; maxRuntimeMinutes?: number };
  results: { store?: string; bucket: string; prefix: string };
  execution: {
    state: RunState; message?: string; lastError?: string;
    skyJobName?: string; skyJobId?: number; skyStatus?: string;
    submittedAt?: string; startedAt?: string; finishedAt?: string; lastCheckedAt?: string;
    statusUncertain?: boolean; stopRequestedAt?: string; abortRequestedAt?: string;
    // Earlier attempts of an unscheduled run that was started again, oldest first.
    previousAttempts?: { skyJobId?: number; skyStatus?: string; submittedAt?: string;
                         finishedAt?: string; message?: string }[];
    cancellation?: { requestedAt: string; accepted: boolean; error?: string };
  };
  resultsListing: { collecting: boolean; collectedAt?: string; truncated: boolean; error?: string; objects: ResultObject[] };
  // Set on runs created by POST /extend.
  extension?: {
    mode: 'fork' | 'continue'; parentRunId: string;
    // fork only: what was forked and the values generated for the child
    parentArtifactLabel?: string; checkpoint?: string; fromEpoch?: number; moreEpochs?: number;
    artifactLabel?: string; runName?: string; minMovingEpochs?: number; maxMovingEpochs?: number; epochs?: number;
  };
  // Set on runs created by an import (never submitted to SkyPilot; state is 'succeeded').
  origin?: { kind: 'import'; importId: string };
  // Set when the run is submitted: how its inputs are staged and outputs saved.
  workspace?: { mode: 'full' | 'incremental'; reason?: string; base?: string; cache?: string; results?: string; parentRun?: string; publishCachesEarly?: boolean };
  // Set when an incremental run has finished: summary of its published provenance.
  // Set when an incremental run has finished (or was imported). 'missing': the run ended
  // without publishing (e.g. killed); 'invalid': its provenance.json couldn't be read (`error`).
  publication?: {
    state: 'published' | 'missing' | 'invalid'; checkedAt: string; error?: string;
    // The rest only when 'published':
    clade?: string;                  // the clade's id = its anchor's run id
    parent?: string | null;          // the run it continued or forked from; null for the anchor
    depth?: number;                  // 0 for the anchor, parent's depth + 1 otherwise
    exitCode?: number;               // the trainer's exit code (0 = finished normally)
    datasetFingerprint?: string; base?: string; cache?: string;   // store ids of the base dataset and cache store
    uploaded?: Record<'inherited' | 'runArtifact' | 'newCache' | 'reusedCache' | 'unknown', { objects: number; bytes: number }>;
    caches?: { hit: string[]; built: string[] }; cacheConflicts?: string[];
    lineages?: PublishedLineage[];
    environment?: Environment;        // where this run trained
    anchorEnvironment?: Environment;  // where the clade's anchor trained
    // 'archives' (giskard_trainer 0.9.0+): checkpoints, reports and logs are published as indexed
    // tar archives rather than one object per file. Extending such a run needs trainer 0.9.0+.
    layout?: 'files' | 'archives';
  };
}
```

### Clades
A **clade** is a family of runs that share one training history on one base dataset:
- **The anchor:** the first run, which trains from scratch.
- **Members:** every run that continues or forks from a member, directly or not.

The clade's `id` is the anchor's run id. Clades come from incremental runs (trainer 0.7.1+) and
from imported runs. A run with a full workspace is never in a clade. Background:
[incremental_workspaces.md](incremental_workspaces.md).

**How a run joins a clade:**
- **As the anchor:** an incremental run started fresh (not from `/extend`), or a run imported
  with a base `dataset`.
- **As a child:** a run created by `/extend` from a member and then run to completion, or a run
  imported with a `parentRunId`.
- **When:** only once it has **finished and published** (`publication.state === 'published'`).
  Drafts and running children are not members yet. Nor are runs that ended without publishing
  (`publication.state` `missing` or `invalid`).

`GET /api/runs/{id}/clade` answers for any run that is itself a member, with the whole clade.
Otherwise it returns `404 not_found` (a draft, a running run, a full-workspace run, or an
unpublished one).

```ts
interface Environment {             // as the trainer records it; any field may be null
  python?: string; torch?: string; numpy?: string; h5py?: string; trainer?: string;
  backend?: string;                 // 'cuda', 'cuda:0', 'mps', 'cpu'
  cuda?: string | null; cpu?: string; gpu?: string | null; driver?: string | null;
}
interface PublishedLineage {        // one training history written by the run, from its brancher summary
  label: string | null;             // artifact label, e.g. 'j41a'
  summary: string;                  // path of the summary file in the workspace
  freezeEpoch: number | null;       // epoch the prototypes froze at
  val_align: number | null;         // final validation alignment loss (lower is better)
  taxonomyLineageStatus: string | null;   // e.g. 'pass'
}
interface CladeMember {
  runId: string; name: string;
  parent: string | null;            // runId of the member it came from; null for the anchor
  depth: number;                    // 0 = anchor
  mode: 'anchor' | 'fork' | 'continue' | 'derived';   // 'derived': a child with no extension record
  state: RunState;                  // the run's current state (always terminal for members)
  exitCode: number | null;
  lineages: PublishedLineage[];
  // From the run's `extension`, for children made by /extend or imported as a child:
  fromEpoch?: number;               // fork: the parent's epoch it started from
  moreEpochs?: number;              // fork: epochs added
  artifactLabel?: string;           // fork: the new lineage's label (e.g. 'j41a_plus5')
  runName?: string;                 // fork: the new run folder name
}
interface Clade {
  version: 1;
  id: string;                       // = the anchor's runId
  name: string | null;              // the anchor's run name
  datasetFingerprint: string;       // identifies the prepared dataset (vroot.h5)
  base: string;                     // store id of the base dataset, e.g. 'r2:giskard-datasets/t41-e71f442c'
  cache: string;                    // store id of the cache store the clade uses
  environment: Environment | null;  // the anchor's
  members: CladeMember[];           // anchor first, then by depth, then by creation time
  cachesUsed: string[];             // context-cache file names any member hit or built
}
```

What the response is built from:
- **Members:** each comes from that run's stored `publication`, plus its `extension` for
  `mode`/`fromEpoch`/….
- **Order:** by depth, then creation time.
- **Freshness:** the response always reflects the database at the time of the request.
- **`state`:** the current run state, and always terminal.
- **The same record in storage:** it's also written to `clades/<id>/clade.json` in the results
  location, where the trainer reads `cachesUsed`.

UI (the Clade tab of a run, and optionally a clade link in the runs list):
- **Tree:**
  - Draw `members` as a tree, linking each `parent` to the member whose `runId` it names. The
    anchor is the root. Mark the current run.
  - Each node shows:
    - the run name, linking to the run;
    - its state;
    - its mode;
    - for a fork, "from epoch E (+N)";
    - per lineage: label, freeze epoch and `val_align`;
    - a badge when the run was imported (`origin` on the run, which needs `GET /api/runs/{id}`,
      or show it in the run page only).
  - Show `taxonomyLineageStatus` other than `pass` as a warning.
- **Header:**
  - the anchor's name;
  - the base (`base`, e.g. its last path segment `t41-e71f442c`);
  - the dataset fingerprint, shortened, with a copy button;
  - the anchor environment: torch, numpy, backend and GPU;
  - the number of members and the number of `cachesUsed`.
- **Environment drift:** warn on a member whose run's `publication.environment` differs from the
  clade's `environment` in `torch`, `numpy`, `backend` or `cuda`, e.g. "trained on mps, anchor on
  cuda". The trainer only warns about this too. It's needed for runs imported from a Mac.
- **Actions per node:** **Extend** (the existing dialog, on that run) and **Open**.
- **Children in progress:** they aren't members until they finish. To show them, list runs and
  take those whose `extension.parentRunId` is a member's `runId` and that have no published
  `publication`. Show them dashed, with their state. This is optional.
- **Comparing lineages:** a small table of every member's lineages sorted by `val_align` is
  useful.
- **Refreshing:** re-fetch when the tab opens and after a child run finishes. No polling is
  needed.

### Imports
Locally built datasets and runs are uploaded to a staging location
(`options.stagingLocations`, labeled like the other location lists; empty when imports are
disabled) and imported from there.
See [imports.md](imports.md).

| Method | Path | |
|---|---|---|
| `POST` | `/api/imports` | Create; 201 with the import in state `checking` |
| `GET` | `/api/imports?limit&offset` | `{imports, total, limit, offset}`, newest first |
| `GET` | `/api/imports/{id}` | One import; poll it while `checking` or `transferring` |
| `POST` | `/api/imports/{id}/check` | 202; check again (not while checking, transferring or completed) |
| `POST` | `/api/imports/{id}/commit` | 202; transfer (state `ready`, or `failed` to resume) |
| `DELETE` | `/api/imports/{id}` | 204; forgets the import. Staged objects are kept |

```ts
type ImportState = 'checking' | 'ready' | 'rejected' | 'transferring' | 'completed' | 'failed';
interface CreateImport {
  kind: 'dataset' | 'run';
  name: string;                       // dataset: names the new base prefix (<name>-<id8>/)
  // A staged folder: `location` is a stagingLocations id, `prefix` the folder's full prefix as
  // /api/browse?kind=staging returns it. `location` may be omitted when only one location matches.
  staging: { prefix: string; location?: string; store?: string; bucket?: string };
  destination?: string;               // dataset: a datasetLocations id (required if several); run: a resultsLocations id
  // run only. A new clade: dataset + trainer + config + compute. A child: parentRunId
  // (trainer, config and compute default to the parent's) and how it extended the parent.
  dataset?: { bucket: string; prefix: string; store?: string };
  parentRunId?: string;
  extension?: { mode: 'fork' | 'continue'; fromEpoch?: number; artifactLabel?: string };
  trainer?: Run['trainer']; config?: Run['config']; compute?: Run['compute'];
  assets?: Run['assets'];             // e.g. the regime map the configs name; a child defaults to its parent's
}
interface Import {
  id: string; kind: 'dataset' | 'run'; name: string; owner: Run['owner']; createdAt: string; updatedAt: string;
  state: ImportState;
  staging: { store: string; bucket: string; prefix: string };
  destination?: { store: string; bucket: string; prefix: string };   // dataset imports
  // The run the import will create (id fixed at creation), with the inputs a continuation inherits.
  run?: { id: string; name: string; parentRunId?: string; extension?: Run['extension'];
          trainer: Run['trainer']; dataset: Run['dataset']; config: Run['config']; compute: Run['compute'];
          assets?: Run['assets']; results: Run['results'] };
  check?: {
    checkedAt?: string;
    problems: string[];               // block the commit
    warnings: string[];               // e.g. local absolute paths in a resolved config
    files: { path: string; size: number; action: 'transfer' | 'skip' | 'ignore' | 'metadata'; reason?: string }[];
    transfer: { files: number; bytes: number };
    destination?: string; fingerprint?: string;      // dataset imports
    lineages?: object[];   // run imports: the `lineages` of GET /checkpoints (see run_extension.md)
  };
  transfer?: { startedAt: string; files: number; bytes: number; doneFiles: number; doneBytes: number;
               currentFileBytes?: number; finishedAt?: string; error?: string };
  result?: { runId: string } | { dataset: { store: string; bucket: string; prefix: string } };
}
```

UI: an **Imports** page.
- **List:** name, kind, state, size and a progress bar while transferring
  (`doneBytes + currentFileBytes` of `bytes`).
- **Create form:**
  - kind;
  - name;
  - a staging-folder picker (`/api/browse?kind=staging`);
  - for datasets, a destination;
  - for runs, either a base dataset plus trainer, configs, assets and compute (as on the run
    form), or a parent run with fork/continue and `fromEpoch`. A child's trainer, configs,
    assets and compute default to the parent's.
    - Offer an **Assets** picker like the run form's, for files the configs refer to by base
      name, such as a regime map.
- **Detail:**
  - the problems and warnings;
  - the file table, grouped by action;
  - the lineages found;
  - **Check again**, **Commit** (when `ready`, or `failed` to resume) and **Delete** buttons;
  - a link to the result: the run, or the new dataset prefix.

  An imported run shows a badge on its run page, linking back to its import.

### Status
The response of `/status`, `/start`, `/stop` and `/abort`:
```ts
interface RunStatus {
  id: string; state: RunState; statusUncertain: boolean;
  message?: string; lastError?: string; skyJobId?: number; skyJobName?: string; skyStatus?: string;
  submittedAt?: string; startedAt?: string; finishedAt?: string; lastCheckedAt?: string;
  stopRequestedAt?: string; abortRequestedAt?: string;
  cancellation?: { requestedAt: string; accepted: boolean; error?: string };
}
```

### Results
```ts
interface ResultObject { key: string; path: string; size: number; lastModified?: string; etag?: string }
interface Results {
  runId: string; store: string; bucket: string; prefix: string;
  collecting: boolean; collectedAt?: string; truncated: boolean; error?: string;
  objects: (ResultObject & { url: string; expiresAt: string })[];
}
```
Download URLs are presigned and expire after about 15 minutes (`expiresAt`). Fetch `/results`
again when the user opens the tab, and just before a download if `expiresAt` has passed. Open
downloads in a new tab, or set the `href` directly; don't fetch the file through JavaScript.

### Errors
Every error has the shape `{"error": "<code>", "message": "<text>", "details"?: ...}`.

| Status / code | Meaning | UI |
|---|---|---|
| 400 `invalid_request` | Malformed body or bad field. `details` is `[{path, message}]`, e.g. `path: "compute.gpuCount"` | Attach each message to its form field |
| 401 `unauthorized` | Token missing, expired or rejected | Refresh, then sign in again |
| 404 `not_found` | Run doesn't exist | A "Run not found" page with a link to the list |
| 409 `run_not_editable` / `run_active` / `invalid_state` | Action not allowed in the current state | Toast with `message`, then refetch the run |
| 409 `no_job` | Logs requested before a job exists | The logs empty state |
| 413 `payload_too_large` | Body over 1 MB | Form-level error |
| 422 `invalid_run` | Server checks failed. `details` is a list of strings, e.g. `"trainer is not in an approved MinIO location"`, `"compute.gpuCount for H100 must be one of: 1, 2, 4, 8"` | Error summary above the form buttons |
| 502 `storage_unavailable` / `stop_failed` / `logs_unavailable` | MinIO or SkyPilot couldn't be reached | Error with a Retry button |
| 500 `internal_error` | Bug or outage | Generic error with Retry |

## Polling

- **Runs list**: refresh every 10 s while any run on the page is active. Otherwise refresh only on
  focus.
- **Run detail**: poll `/status` every 5 s while the run is active. When the state changes,
  refetch the full run. Stop polling once the run reaches a terminal state.
- **Logs**: poll every 5 s while the run is active and the tab is visible.
- **Results**: after `collect`, poll `/results` every 2 s until `collecting` is false.
- **Pausing**: pause all polling while the browser tab is hidden.

## Visual and interaction guidelines

- Desktop-first, but usable at 400 px wide. On narrow screens, tables become cards.
- Support light and dark themes, following the system setting.
- Monospace for IDs, bucket/key paths, logs and config. Truncate long paths in the middle, show the
  full path on hover, and give them a copy button.
- Relative times ("12 min ago"), with the absolute time on hover. Durations as `1h 23m`.
- Disable action buttons while their request is in flight. Apply state changes from the
  `202` response at once (optimistic), then confirm by polling.
- Keyboard accessible, with visible focus. Text and badges meet WCAG AA contrast.

## Suggested stack

React with TypeScript and Vite; TanStack Query for fetching and polling; React Router; `oidc-client-ts`;
CodeMirror for the config and log views. It builds to static files, served from any static host or
an nginx container alongside `config.json`.

## Out of scope

Uploading wheels or datasets, browsing MinIO, roles and permissions, run metrics or charts (the API
has none), and cost tracking.
