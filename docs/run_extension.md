# Extending a run

Any finished run can be extended into a new draft run, in one of two ways:

- **Fork**: train on from the end of epoch *E*, with at least *N* more epochs of moving prototypes,
  as a new artifact. For example, the 40d run froze its prototypes at epoch 166. Forking its epoch-165
  checkpoint with 200 more epochs gives a child that trains epochs 166–365 with moving targets.
  It can freeze from epoch 366 and then goes on into Phase C. This is the recipe in
  [jepa_run_extension.md](jepa_run_extension.md), done by the server.
- **Continue**: resume a run that stopped, failed or ran out of time, from its newest checkpoint,
  with the same artifact, names and settings.

The child is an ordinary draft. You can review it, change it with `PATCH`, and start it with
`/start` like any other run.

## How it works

This section describes runs with a **full workspace**. An **incremental** parent (giskard-trainer
0.7.1+) publishes only its own files and a `provenance.json`. Its child keeps the parent's dataset
and names the parent run, and the trainer restores the parent's workspace from that provenance.
Checkpoints are listed from the provenance too. See
[incremental_workspaces.md](incremental_workspaces.md).

Every full-workspace run uploads its `outputs/dataset/`. That is the working copy of its input dataset, into which
the trainer wrote its checkpoints, reports and resolved configs. So it is itself a complete prepared
dataset, holding the whole training history. A child run:

| Field | Value |
|---|---|
| `dataset` | The parent's `<results prefix>dataset/`. Results locations are approved dataset locations for this reason |
| `trainer`, `assets`, `compute`, destination | The parent's, unless the request overrides them |
| `config` | The parent's config layers, followed by one generated YAML overlay (below) |
| `extension` | A record of what it was derived from: mode, parent run ID and, for a fork, the checkpoint and the values generated for it |

The child writes its own outputs, which again contain everything. So a child can be continued or
forked in turn, building a lineage.

**Disk and transfer:** with a full workspace, a child downloads and re-uploads the parent's whole
dataset, about 45 GB for t40, plus every checkpoint so far. Incremental workspaces avoid the
re-upload.

### Finding checkpoints

`GET /api/runs/:id/checkpoints` reads the parent's outputs and returns one **lineage** per JEPA
training history in them, i.e. per `branches/<label>_jepa_k<K>.refresh_checkpoints/` directory. A
run's own outputs have one lineage; a forked child's have its parent's and its own.

```json
{
  "runId": "…",
  "dataset": {"store": "r2", "bucket": "giskard-results", "prefix": "runs/…/outputs/dataset/"},
  "lineages": [{
    "checkpointDir": "j40d_jepa_k6",
    "artifactLabel": "j40d",
    "runName": "p40d",
    "epochs": 200, "minMovingEpochs": 66, "maxMovingEpochs": 166,
    "freezeEpoch": 166,
    "latest": {"path": "branches/j40d_jepa_k6.refresh_checkpoints/jepa.resume.latest.ckpt", "size": 44332727},
    "checkpoints": [
      {"epoch": 165, "path": "branches/j40d_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0165.ckpt", "size": 44284599, "forkable": true},
      {"epoch": 166, "path": "…/jepa.resume_epoch_0166.ckpt", "size": 44332727, "forkable": false}
    ]
  }]
}
```

Where the values come from:
- `artifactLabel`, `runName`, `epochs` and the moving-epoch window come from the
  `runs/<run name>/branch/resolved_jepa_config.json` whose label and `num_branches` match the
  directory.
- `freezeEpoch` is the epoch of a `jepa.taxonomy_selected_epoch_NNNN.ckpt`, and is absent if the
  prototypes never froze.
- A checkpoint is `forkable` when it comes before the freeze and the lineage's resolved config was
  found.
- `own` (incremental runs, workbench 0.6.1) is true for a lineage the run itself trained, and
  false for one it only inherited from an ancestor. The run's own lineages are listed first.

The parent must be in a terminal state, otherwise you get `409 invalid_state`. A run with no
checkpoints, such as an aborted run that uploaded nothing, returns no lineages.

### Forking

```http
POST /api/runs/:id/extend
{"mode": "fork", "fromEpoch": 165, "moreEpochs": 200}
```

The overlay layered last on the child:

```yaml
# giskard-wb-api extension overlay: fork
# fork run <parent id> j40d at epoch 165, +200 moving epochs
run:
  name: p40d_plus200
runtime:
  jepa_only: true
branches:
  jepa:
    artifact_label: j40d_plus200
    resume_mode: migrate
    epochs: 500
    prototype_stabilization:
      min_moving_epochs: 366
      max_moving_epochs: 466
    phase_c:
      resume_from: branches/j40d_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0165.ckpt
```

How each value is set:

| Key | Value |
|---|---|
| `phase_c.resume_from` | The epoch-*E* resume checkpoint, relative to the dataset root |
| `resume_mode` | `migrate`: the child inherits the weights, optimizer and RNG state, and starts a new selection history |
| `min_moving_epochs` | *E* + *N* + 1. The prototypes keep moving at least until then |
| `max_moving_epochs` | The parent's, shifted by the same amount as `min_moving_epochs`, which keeps the parent's window for reaching stability. Override with `maxMovingEpochs` |
| `epochs` | `max_moving_epochs` plus the parent's epochs after its window (its Phase C allowance), and at least 1 |
| `artifact_label`, `run.name` | The parent's, with `_plus<N>` added. If the dataset already uses the name, `_2`, `_3`, … is added. Override with `artifactLabel` and `runName` |
| `runtime.jepa_only` | `true`, as in the 40d instructions |

Request fields:

| Field | Required | Meaning |
|---|---|---|
| `mode` | yes | `"fork"` |
| `fromEpoch` | yes | *E*: a `forkable` checkpoint epoch |
| `moreEpochs` | yes | *N*: at least this many more moving-target epochs |
| `lineage` | when the outputs hold more than one | `checkpointDir` or `artifactLabel` of the history to fork |
| `maxMovingEpochs` | no | Absolute epoch by which stability must be reached; at least *E* + *N* + 1 |
| `artifactLabel`, `runName` | no | The child's names: letters, digits, `.`, `_`, `-` |
| `name`, `trainer`, `compute`, `destination` | no | Override what the child inherits |

The server refuses a fork with `422 not_extendable` and a reason in `details` when:
- the epoch has no checkpoint, or comes at or after the freeze;
- the lineage's resolved config is missing;
- a name is already used in the dataset;
- the trainer wheel is a `giskard_trainer` older than 0.6.1, which lacks migration;
- the parent already has 8 config layers.

Set `compute.maxRuntimeMinutes` for the moving epochs **and** the Phase C training after them. The
child inherits the parent's limit, which is usually too short.

### Continuing

```http
POST /api/runs/:id/extend
{"mode": "continue"}
```

```yaml
# giskard-wb-api extension overlay: continue
# continue run <parent id> from its latest checkpoint
branches:
  jepa:
    resume_mode: exact
    phase_c:
      resume_from: auto
```

The trainer restores `jepa.resume.latest.ckpt` of the artifact label the inherited configs give, and
continues from the last saved epoch boundary. That includes a forked child's label, because a
continue keeps the fork overlay. The parent must have written a `jepa.resume.latest.ckpt`. Continue
takes only `name`, `trainer`, `compute` and `destination`.

### Repeated extensions

Overlays carry their first line as a marker, so extending a child doesn't stack them:
- **Continuing** keeps an earlier fork overlay and replaces an earlier continue overlay.
- **Forking** drops all earlier overlays, because the new fork overlay sets every key they set.

## Limits

- The trainer, not the server, checks that a checkpoint is a completed Phase B epoch, matches the
  dataset fingerprint and is compatible with the configs. A bad choice fails at the job's start,
  after provisioning and the dataset download (~5–10 min).
- The server knows the giskard-trainer's JEPA layout and config keys. That knowledge is all in
  `src/giskard_wb_api/runs/extension.py`. If the trainer changes them, update that module and its
  tests.
- Extension doesn't apply to runs of other trainers, or to histories without resume checkpoints.
