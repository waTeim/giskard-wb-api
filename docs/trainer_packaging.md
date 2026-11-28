# Trainer wheel

Building needs only Python 3.11 or newer and the build frontend. It does not
install or import Torch, NumPy, or other trainer runtime dependencies, so an
Intel Mac can build the wheel for use on an ARM Mac or Linux machine.

From the repository root, create a build environment and build:

```sh
python -m venv .venv-build
source .venv-build/bin/activate
python -m pip install -r requirements-build.txt
make wheel
```

The result is `dist/giskard_trainer-0.3.0-py3-none-any.whl`. The existing default
`make` target still regenerates protobuf stubs.
The build frontend installs the backend from `[build-system]` in an isolated
environment. Do not install `requirements.txt` or the trainer package into the
build environment: those install runtime dependencies. The wheel still declares
`torch>=2.5` and all other runtime requirements; pip installs them when the wheel
is installed on the training machine. Its `py3-none-any` tag means the wheel
contains platform-independent Python code; runtime dependencies must support
the destination platform.

Install the wheel into a virtual environment and run trainers as modules from
any directory:

```sh
python -m venv /tmp/giskard-trainer
/tmp/giskard-trainer/bin/python -m pip install "$PWD"/dist/giskard_trainer-0.3.0-py3-none-any.whl
cd /tmp
/tmp/giskard-trainer/bin/python -m train.train_paths_gen --help
/tmp/giskard-trainer/bin/python -m train.train_bands --synthetic
/tmp/giskard-trainer/bin/python -m train.train_paths_gen --synthetic
```

Use an absolute dataset directory when running outside the checkout. Existing
CLI arguments and configuration formats are unchanged. For CPU-only training,
install your platform's CPU PyTorch wheel into the environment before installing
the trainer wheel.

The distribution includes `train`, `giskard_features`, `etl`, `analysis`,
`analysis.lib`, and `lib`, preserving their existing import names. Shared features
are bundled, so a separate `giskard-features` installation is unnecessary.
Example YAML configurations and JavaScript report resources are included.
`train/__init__.py` makes sibling modules available under their historical
unqualified names, which are also used by existing checkpoints.

Datasets, model artifacts, notebooks, experiments, and service/deployment packages
are excluded. Tests are excluded except `train/test_assembly.py`, whose synthetic
data helper is required by the trainers' `--synthetic` commands. Dependencies
cover the current PyTorch trainer; archived TensorFlow/Keras and Spark utilities
still need their historical dependencies if used.

To check an installed wheel independently of the source tree, run the commands
above from `/tmp` with `PYTHONPATH` unset. The synthetic mode assembles data,
trains briefly, and exports a TorchScript model without a database.
`train_paths_gen --synthetic` builds a context_v3 dataset sized for the default
v9 objective and runs JEPA with its stabilization gates opened: it is a crash
test (about a minute on CPU), not evidence that the model learns.

## Layer experiment configs

Pass `--config` once for each YAML or JSON file, in order from base to experiment.
Both `train.train_paths_gen` and `giskard_trainer` accept repeated flags. To inspect the
effective settings before allocating a training host, run the following command.

```sh
python -m train.train_paths_gen --config baseline.yaml --config experiment.yaml --print-resolved-config
```

Later files override earlier values at the same key path. Nested mappings merge recursively,
lists replace the whole list, and an explicit `null` replaces the previous value. The trainer
validates the combined document, including its usual checks on aliases and incompatible
settings. Explicit training flags such as `--jepa-epochs` take precedence over all files.

For a Workbench run that stages a single config, put the base file at `configs/baseline.yaml`
in the dataset prefix and submit the following experiment config.

```yaml
extends: configs/baseline.yaml
runtime:
  jepa_only: true
branches:
  jepa:
    artifact_label: smoke_3ep
    epochs: 3
    phased_training_enabled: false
    prototype_stabilization:
      mode: continuous
    prototype_objective:
      early_stopping:
        enabled: false
```

`extends` accepts one file or an ordered list such as `[baseline.yaml, cpu.yaml]`. Each base
is applied before the file that names it. Relative base paths and `regime_map_path` resolve
beside the declaring file, with the staged dataset as the Workbench fallback. For a fresh
JEPA fit, use an artifact label that is absent from that dataset.

Training saves a merged YAML under `training_configs/` in the training dataset and records it
as the run's config source. This lets checkpoint and report tools read the settings after
the original layer files move. A single config without inheritance keeps its original path.

## Uploading for giskard-workbench

`make upload-wheel` builds the wheel and copies it to MinIO with the `mc` client
under the immutable key layout in [wb-storage.md](wb-storage.md). It then prints
the `trainer` bucket and key to use in `POST /api/runs`. Set up an `mc` alias with
a write-scoped key first:

```sh
mc alias set giskard https://<minio-endpoint> <access-key> <secret-key>
make upload-wheel                        # giskard-artifacts/wheels/giskard-trainer/
make upload-wheel MINIO_ALIAS=prod WHEEL_LOCATION=<bucket>/<prefix>
```

To avoid repeating those variables, copy `config.mk.example` to `config.mk`
(ignored by git) and edit it; the Makefile reads it if present, and values on
the command line still override it.

The target refuses to overwrite an existing key; bump `version` in
`pyproject.toml` before uploading a changed trainer.

## Assemble a portable training workspace

The assembler operates on local paths. An external scheduler can download or mount each
object from its own store. The compact source, prepared targets, context cache, and model
checkpoints can all come from different locations.

For example, suppose a CPU job prepared targets from a compact dataset and a previous GPU
job produced a context cache and a JEPA brancher. This command assembles them on the next host.

```sh
python -m train.artifact_workspace assemble \
  --vroot /mnt/targets/vroot.h5 --meta /mnt/metadata/meta.json \
  --source-vroot /mnt/compact/vroot.h5 \
  --cache-dir /mnt/derived/context_cache \
  --artifact branches=/mnt/previous-run/branches \
  --artifact paths_gen.latest.ckpt=/mnt/checkpoints/paths_gen.latest.ckpt \
  --output /scratch/training
python -m train.artifact_workspace verify --dataset /scratch/training
python -m train.train_paths_gen /scratch/training --config /mnt/configs/run.yaml
```

Here `--vroot` is the HDF5 file containing the prepared targets. `--source-vroot` supplies
the timeline referenced by its external `/source` link. The assembler rewrites that link in
a private copy to point at `source/vroot.h5` inside the workspace. Omit `--source-vroot` for
a self-contained dataset. For a compact source on its own, pass `--vroot` alone to prepare
the standard trainer targets. Passing `--dataset /path/to/previous-dataset` instead also
discovers a matching existing `local/targets-*` preparation and its cache.

A native dataset import includes its data and adjacent `context_cache/`. Repeated
`--artifact DEST=PATH` options select additional files or whole directories. Keep checkpoint
names and brancher sidecars together under their original dataset-relative paths. To import
individual cache objects, use `--artifact context_cache/<original-filename>=/mnt/objects/<key>`.
The trainer's usual config controls whether it resumes a checkpoint or loads a named brancher.
Matching data, split, feature configuration and trainer code determine cache hits.

Local assemblies link the compact timeline and cache files individually. Each job has a writable
cache directory and private writable targets and checkpoints. Keep the linked source objects
available and immutable for the lifetime of the workspace. For transport, add `--copy` to make
a self-contained tree. Private copies use filesystem cloning when available. A linked workspace
can also be exported before training.

```sh
python -m train.artifact_workspace assemble --dataset /scratch/training --copy --output /export/build-42
```

Upload the **contents** of `/export/build-42/` as one immutable dataset prefix. Each assembler
command prints one JSON object on stdout and exits nonzero on failure. Assembly requires a new
output path and publishes it after the checks pass. The versioned `trainer-artifacts.json`
records relative filenames, sizes, SHA-256 digests and the dataset fingerprint. Verification
also checks the trainer's Track B contract, HDF5 link targets, cache dependencies, and temporal
array sidecars. A producer can keep the manifest separately for the receiving host.

```sh
python -m train.artifact_workspace verify --dataset /staged/build-42 --manifest /control/build-42.json
```

After a successful native training run, `python -m train.artifact_workspace seal --dataset
/scratch/training` inventories the completed files. Run it once all writers have exited.
Assembling a sealed workspace imports its whole inventory and verifies the restored bytes.
To export only selected results from a run, use `--vroot`, `--cache-dir` and `--artifact`.

## Run from giskard-workbench

Workbench launches the installed wheel with its default entrypoint.

```sh
python -m giskard_trainer --dataset /staged/build-42 --config /staged/config.yaml --output /results
```

The corresponding `GISKARD_DATASET_DIR`, `GISKARD_CONFIG_PATH`, and `GISKARD_OUTPUT_DIR`
environment variables also work. A compact source can be staged as a single HDF5 object
under its original filename. The job verifies a supplied manifest and trains in a private
`/results/dataset/`. An unsealed staged dataset prefix can include cache files, branches and
checkpoints in their native locations. Use dataset-relative checkpoint and log paths. A
relative `regime_map_path` resolves beside the configuration first, then inside the workspace.

The results prefix includes a **complete dataset and cache**. Budget disk and upload bandwidth
for those files. A successful run writes a fresh manifest, so its `outputs/dataset/` prefix
can be staged directly for the next job. A failed or stopped run leaves the checkpoints and
caches already written under `--output`. SIGTERM exits with status 143. For recovery, select
the last completed checkpoint and its dependencies with the assembler. Track B JEPA exact
resume uses the content fingerprint recorded in its checkpoint. Older checkpoints without
that identity retain their original dataset-manifest compatibility requirements.
