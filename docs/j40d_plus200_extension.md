# Extend 40d JEPA training by 200 epochs with moving prototypes

The original `j40d` prototypes froze at epoch 166. This experiment forks the
**end-of-epoch 165 checkpoint** into training run `p40d_plus200` with artifact
label `j40d_plus200`. Migration carries over the parent’s optimizer state and
starts a new selection history for the child.

The 40d overlay sets `min_moving_epochs: 366` and `max_moving_epochs: 466`.
These are absolute epoch numbers. Phase B trains epochs **166–365** with moving
targets. On 40d’s five-epoch refresh schedule, **366** is the first refresh
eligible to freeze. A passing refresh freezes the targets before that epoch’s
optimizer step and starts Phase C. If stability has not been reached by epoch
466, training ends with a stabilization error. [40d extension overlay](../experiments/j40d-plus200.yaml)

## Inputs for the 40d fork

Use the prepared T40 dataset already on Lambda and the 11.4 MiB extension kit,
`dist/j40d-plus200-lambda.tar.gz`. The kit contains the checkpoint, configs,
regime map and trainer 0.6.1 wheel. The incremental launch below uses a
separately installed 0.7.1 wheel.

| Input | Requirement for 40d |
| --- | --- |
| Prepared dataset | Matching `vroot.h5`, `meta.json`, and the source timeline referenced by the HDF5 `/source` link. In a portable assembly the timeline is `source/vroot.h5`. The existing Lambda T40 dataset prefix is `r2:giskard-datasets/t40-823fc8d5/`. |
| Parent training state | `branches/j40d_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0165.ckpt`, relative to the **prepared** dataset root. This single parent file contains the module weights, optimizer state, RNG state, epoch and step counters, prototype labels and centroids, and refresh history. Its Phase C candidate registry is empty. |
| Original configuration | `configs/path-config-40d.yaml` and `configs/regime-map-40a.json`. The 40d config explicitly uses the 40a map. Keep these files together so the relative map path resolves. |
| Extension configuration | `configs/j40d-plus200.yaml` supplies the parent checkpoint, child names and new epoch bounds. `start-j40d-plus200.yaml` loads both YAML layers and selects JEPA-only training on CUDA in migration mode. |
| Trainer | `giskard_trainer-0.6.1-py3-none-any.whl`, Python 3.11 or newer, and a CUDA-enabled PyTorch environment on Lambda. Version 0.6.1 includes the pre-freeze schedule migration. |
| Optional cache | A matching `context_cache/` saves rebuilding Stage A/B features and normalization. Include the Stage B verification JSON when reusing the cache. |

### Launch the 40d fork on Lambda

With trainer 0.7.1 installed, pass the sealed T40 base and the cache and results directories
on the command line. Replace the example mount paths below with the worker's paths. The kit
supplies the parent checkpoint and config additions. For an external facility, pass
`--file-ops /path/to/executable` on each workspace and trainer command and use the facility's
store identifiers. [Worker setup and file-operation contract](lambda_workspace.md)

```sh
tar -xzf j40d-plus200-lambda.tar.gz dataset-additions
python -m train.lambda_workspace seal-assets --directory dataset-additions \
  --base-store /stores/t40-823fc8d5 --destination /stores/assets/j40d-plus200
python -m giskard_trainer \
  --base-store /stores/t40-823fc8d5 --cache-store /stores/cache --results-store /stores/results \
  --asset-store /stores/assets/j40d-plus200 --config start-j40d-plus200.yaml \
  --run-id j40d-plus200-001 --output /scratch/j40d-plus200-001
```

The launch YAML selects migration from epoch 165. Look for
`stage=phase_b next_epoch=166 global_step=212520`. If the child stops after writing a resume
checkpoint and publishing its provenance, use the command below with the child's
exact-resume YAML. [Resume the 40d child after an interruption](#resume-the-40d-child-after-an-interruption)

```sh
python -m giskard_trainer \
  --base-store /stores/t40-823fc8d5 --cache-store /stores/cache --results-store /stores/results \
  --parent-run j40d-plus200-001 --run-id j40d-plus200-002 \
  --config ./resume-j40d-plus200.yaml --output /scratch/j40d-plus200-002
```

### Add the 40d kit to a prepared T40 working copy

Use a writable working copy. Set `DATASET` to the directory containing the
**prepared** `vroot.h5` and `meta.json`. On the original checkout this is
`datasets/t40/local/targets-823fc8d53720f3c6/`. In a portable Lambda dataset,
it is the top-level dataset directory. Extract the archive in a separate
staging directory and preserve the paths under `dataset-additions/`.

```sh
DATASET=/absolute/path/to/prepared-t40
tar -xzf j40d-plus200-lambda.tar.gz
python -m pip install ./giskard_trainer-0.6.1-py3-none-any.whl
cp -R dataset-additions/. "$DATASET/"
```

If the portable working copy contains `trainer-artifacts.json` and will be
staged through Workbench, update its inventory **after** adding the files.

```sh
python -m train.artifact_workspace seal --dataset "$DATASET"
```

### Assemble T40 from the original checkout

To build a transferable dataset from the separate source and targets instead,
run the following with the wheel installed and the archive already extracted.
Set `DATASET` to a **new** output directory outside the source tree. The
assembler copies the timeline, rewrites its HDF5 link, picks up any adjacent
target cache, includes only the supplied run files, and seals the assembly.

```sh
T40=/absolute/path/to/Giskard/datasets/t40
TARGETS="$T40/local/targets-823fc8d53720f3c6"
DATASET=/absolute/path/to/new/t40-plus200
python -m train.artifact_workspace assemble --copy \
  --vroot "$TARGETS/vroot.h5" --meta "$TARGETS/meta.json" \
  --source-vroot "$T40/vroot.h5" \
  --artifact branches=dataset-additions/branches \
  --artifact configs=dataset-additions/configs \
  --artifact start-j40d-plus200.yaml=dataset-additions/start-j40d-plus200.yaml \
  --output "$DATASET"
```

## Verify the epoch-165 checkpoint and launch the fork locally

This read-only check verifies the parent file against its SHA-256, opens the
source timeline, and checks that the prepared dataset has the fingerprint saved
in the checkpoint. Run it on the training host before starting the job.

```sh
python - "$DATASET" <<'PY'
import hashlib
import sys
from pathlib import Path

import h5py
import torch

root = Path(sys.argv[1])
parent = root / "branches/j40d_jepa_k6.refresh_checkpoints/jepa.resume_epoch_0165.ckpt"
with parent.open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == (
        "5a8324edd49f87f57b91a64fd2e7a476c6725e6d697e5139183d6b2324c9a8dd")
ckpt = torch.load(parent, map_location="cpu", weights_only=False)
with h5py.File(root / "vroot.h5", "r") as data:
    assert isinstance(data["source"], h5py.Group)
    assert data.attrs["dataset_fingerprint"] == ckpt["resolved_jepa_config"]["track_b_context"]["dataset_fingerprint"]
assert ckpt["artifact_kind"] == "jepa_training_resume_checkpoint"
assert ckpt["current_stage"] == "phase_b" and ckpt["optimization_steps_within_epoch"] == 0
assert ckpt["prototype_freeze_state"]["active"] is False
print(ckpt["completed_epoch"], ckpt["next_epoch"], ckpt["global_optimization_step"])
PY
```

Expected output is `165 166 212520`. The prepared T40 fingerprint is
`a86c4942c637e8d4e254141b0bb68fcf4be1bca586ac20c8e4d391879a36b14c`.
Validate the configuration, then launch.
Configuration validation loads the checkpoint and resolves the options. During
startup the trainer also checks the actual split rows, regime map, feature
schemas, normalization, and immutable model settings before restoring state.

```sh
python -m train.train_paths_gen "$DATASET" --config "$DATASET/start-j40d-plus200.yaml" --validate-config
python -m train.train_paths_gen "$DATASET" --config "$DATASET/start-j40d-plus200.yaml"
```

On the original checkout, the equivalent first launch uses the base config,
overlay, and explicit migration flag directly. The trainer resolves the existing
`local/targets-*` directory when given `datasets/t40`.

```sh
python -m train.train_paths_gen datasets/t40 \
  --config datasets/t40/path-config-40d.yaml --config experiments/j40d-plus200.yaml \
  --device cuda --jepa-only --jepa-resume-mode migrate
```

The resume log should contain `stage=phase_b next_epoch=166 global_step=212520`.
The child run is `p40d_plus200`. Its checkpoints go under
`branches/j40d_plus200_jepa_k6.refresh_checkpoints/` and its selected model
is `branches/j40d_plus200_jepa_k6.brancher.pt`.

**Workbench with the assembled 40d dataset.** Select the kit’s 0.6.1 wheel with entrypoint
`giskard_trainer`, the assembled dataset prefix, and
`start-j40d-plus200.yaml` as the submitted config. The wrapper writes its
working dataset under the job’s output directory. Allow disk space for the
staged input, writable output dataset and accumulating checkpoints. Set the
job time limit for the moving epochs **and** subsequent Phase C training.

## Resume the 40d child after an interruption

Point `DATASET` at the dataset **written by the child**. For Workbench, stage
the prior full-copy job’s `outputs/dataset/` as the next input. For the incremental
Lambda launch above, `--parent-run j40d-plus200-001` restores that job’s workspace.
Keep the child’s entire refresh-checkpoint directory when moving hosts. Once Phase C starts, the resume
file refers to separate candidate checkpoints by name and checksum. Frozen-target
resume also verifies the reconstructed target-cache hashes.

Use the original two config layers and select `auto` in **exact** mode. This
restores `j40d_plus200_jepa_k6.refresh_checkpoints/jepa.resume.latest.ckpt`
under `branches/` and continues the child from its last saved epoch boundary.
On the original checkout, keep the two checkout config paths from the first
launch and use the same exact-resume flags shown below.

```sh
python -m train.train_paths_gen "$DATASET" \
  --config "$DATASET/configs/path-config-40d.yaml" \
  --config "$DATASET/configs/j40d-plus200.yaml" \
  --device cuda --jepa-only --jepa-resume-from auto --jepa-resume-mode exact
```

For Workbench, submit the following as `resume-j40d-plus200.yaml`. It inherits
the two layers and child identity from the staged launch config.

```yaml
extends: start-j40d-plus200.yaml
branches:
  jepa:
    resume_mode: exact
    phase_c:
      resume_from: auto
```

If `p40d_plus200` stops during Phase C, exact resume continues fitting the context
side against the child’s recorded frozen targets. [Phase C checkpoint details](jepa_phase_c.md)
