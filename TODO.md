# TODO

## Use a separate, narrower MinIO key for training jobs

`minio.job_access_key` / `minio.job_secret_key` are not set, so Lambda.ai nodes get the server's
own key. That key can write to `giskard-artifacts/wheels`, so a trainer (or anything else on the
GPU node) could overwrite other people's wheels.

- Create a MinIO user for jobs with:
  - `s3:ListBucket` and `s3:GetObject` on the trainer, dataset and config locations
    (`giskard-artifacts/wheels`, `giskard-artifacts/configs`, `datasets`);
  - `s3:GetObject` and `s3:PutObject` on `giskard-results/runs/*`.
- Add its credentials to the Secret and map them in `values.yaml` under `secrets.keys`
  (`minio.job_access_key`, `minio.job_secret_key`).
- Check: with the job key, writing to `giskard-artifacts/wheels/` returns AccessDenied, and
  reading inputs and writing results still work.

## Prepared datasets: build `context_cache` on CPU, not on the GPU

The real trainer starts by building `context_cache` (about 40 GB) from the compact dataset
(`vroot.h5` + `meta.json`). That takes at least an hour, and on a GPU node it would be paid for
on every run. The build is deterministic, so do it once per dataset version on CPU.

- Export a self-contained, verified bundle locally with trainer 0.2.0 (see the trainer's
  `docs/trainer_packaging.md`, "Assemble a portable training workspace"):
  `python -m train.artifact_workspace assemble --dataset t40 --copy --output <export>`, then
  `verify --dataset <export>`. Upload the **contents** of `<export>` as one immutable prefix,
  e.g. `r2:giskard-datasets/t40-823fc8d5/`. The job then restores and checks it against
  `trainer-artifacts.json`.
- Alternative without the export: a prefix holding the compact `meta.json` + `vroot.h5` (1.6 GB,
  as in `datasets/t40`) plus `local/targets-823fc8d53720f3c6/{meta.json, vroot.h5, context_cache/,
  prototype_*}`. The prepared `vroot.h5` links to the compact one, so the targets folder alone is
  not enough.
- Leave `branches/` and `runs/` out for a fresh run: anything else in the staged targets folder
  is imported as run files.
- Check that the cache built by the older trainer still hits with 0.2.0 (cache hits depend on
  data, split, feature config *and trainer code*); a miss means a 1 h rebuild on the GPU.

## Trainer wheel 0.2.0

`giskard_trainer-0.2.0` (in `giskard-artifacts/wheels/giskard-trainer/`) has the contract
entrypoint: `python -m giskard_trainer --dataset --config --output` (module `giskard_trainer`,
the server's default). It copies the dataset into `<output>/dataset/`, trains there with
`train.train_paths_gen`, and seals the workspace on success. Remaining:

- **Results size:** every run uploads a complete dataset + cache copy (~42 GB) plus
  `branches/` and `runs/`, so possibly ~170 GB per run to R2 (~$2.50/month each). Decide on a
  lifecycle rule, or ask the trainer project to make the dataset copy in outputs optional.
- **Disk:** staged input (~42 GB) + private copy (~42 GB) + outputs + the torch venv on the
  256 GB `disk_size_gb`. Watch the first real run.
- **Stop:** SIGTERM raises `SystemExit(143)` without a final checkpoint (only completed
  checkpoints survive). The job maps 143 after a stop to `stopped`; after the runtime limit it is
  `failed`.
- `psycopg[binary]` is still a dependency; the packaging doc says synthetic mode needs no
  database. Confirm the real path does not either (no database is reachable from Lambda).

## Deploy named stores and move datasets/results to R2

Code done (not yet deployed): named stores (`stores:`), `[store:]bucket[/prefix]` locations, an
optional `store` on every reference, per-store job credentials, `job_max_mbps` bandwidth caps and
transfer timing in job logs. Remaining:

- Build and push a new image (`make push`), then `helm upgrade` with the new chart.
- Put the R2 token (`giskard-io`, read-write on `giskard-datasets` and `giskard-results`) in its
  own Secret (`minio-creds` is shared with other systems): `bin/create_secret.py store r2
  --from-env-file r2.env --endpoint https://<account-id>.r2.cloudflarestorage.com --verify
  giskard-datasets`, then in `values.yaml`: `secrets.stores.r2.existingSecret: r2-credentials`.
- In `values.yaml` add `config.stores.r2` (`endpoint: https://<account-id>.r2.cloudflarestorage.com`,
  `region: auto`), add `r2:giskard-datasets` to `allowed_dataset_locations`, and set
  `results_location: r2:giskard-results/runs`.
- Optionally set `config.minio.job_max_mbps` to protect the home uplink.
- Optional: R2 bucket lock rule on `giskard-datasets` (the single token can delete datasets), and
  a lifecycle rule expiring bulky result logs.
- Rerun the smoke test with the dataset in R2, and check the transfer lines in the job log.

## Run state stays `stopping` ~10 min after the trainer exits

Smoke run `d424b41e`: the trainer exited cleanly at 20:03:20 after the stop, outputs were uploaded,
but the API only reported `stopped` at 20:13:39. Probably SkyPilot finalising the managed job /
tearing down the cluster. Check what the managed-job status shows during that window, and whether
the server could report "trainer exited" sooner (e.g. from `control/exit.json`).

## `GET /runs/{id}/logs` blocks for queued runs

For a run whose SkyPilot job is still `PENDING`/`STARTING` (e.g. waiting for Lambda capacity),
`tail_logs(follow=False)` does not return until the job starts. Polling logs of queued runs (as
the GPU benchmark watcher did on 2026-11-24) ties up SkyPilot API-server workers, and status
checks then time out ("SkyPilot call timed out after 120 s"). Return an empty log (or 409
`not_started`) while the run is `queued`/`submitting`, and put a timeout on the logs call.

## GPU allowlist must match Lambda's catalog

Lambda sells `A100-80GB` only as 8× (`gpu_8x_a100_80gb_sxm4`). The chart default
`A100-80GB: [1, 2, 4, 8]` is active again in `values.yaml`, so 1/2/4 requests pass validation
and then fail SkyPilot prechecks.

- In `values.yaml`, set `A100-80GB: [8]` (or `null` to remove it); drop `A100: null`, which does
  nothing because the chart has no `A100` default.
- Consider checking `runs.gpus` against the SkyPilot catalog at startup, or fixing the chart default.

## GPU choice for the t40 JEPA model (benchmark 2026-11-24)

First-epoch times, trainer 0.3.1/0.3.2, `path-config-40c.yaml` + `short-train.yaml`, batch 256,
PyTorch 2.13.0+cu129 (pinned via `skypilot.trainer_requirements` / `torch_backend`):

| GPU (Lambda 1×) | CPU | epoch 1 | $/h | $/epoch | 200 epochs |
|---|---|---|---|---|---|
| A10 | (not logged) | 436 s | 1.29 | 0.16 | ~24 h, ~$31 |
| H100 PCIe | Intel Xeon 8480+ ×26 | 569 s | 3.79 | 0.60 | ~32 h, ~$120 |
| A100 40GB | AMD EPYC 7J13 ×30 | 581 s | 1.99 | 0.32 | ~32 h, ~$64 |
| A6000 | AMD EPYC-Rome ×14 | 704 s | 1.09 | 0.21 | ~39 h, ~$43 |

The model is host/launch-bound (bigger GPUs don't help), so the A10 is fastest and cheapest.
Keep `runs.gpus` at A10 unless the trainer changes. Trainer-side ideas, largest gain on big GPUs:
fused cuDNN GRU instead of `explicit_single_layer_grus`, CUDA graphs / `torch.compile`, larger
batches, and limiting the 0.3.1 cuDNN-off workaround (VAMP2 step 1.8 s vs 0.27 s ordinary,
~14% of each epoch). Optional: have the job log `nvidia-smi` utilisation to confirm.

Profiled 2026-11-24 (runs `8049e933` A10, `4e66b2f9` A100; wrapper wheel
`giskard-artifacts/wheels/profiling/giskard_trainer-0.4.0-py3-none-any.whl`, entrypoint
`giskard_profile`). Results are in `docs/a100-vs-a10-performance.md`, "Profiler results". In
short: GPU busy ~30%, ~19k launches per step, mostly from the cuDNN-off GRU in
`clean_context_representation`. Workbench-side follow-up: consider `sudo nvidia-smi -lgc <max>` in
the setup for A100s, which ran at the 1,095 MHz application clock.

Batch-size sweep 2026-11-25 (`giskard_timing` entrypoint, same wheel; overlays
`giskard-artifacts/configs/bench/batch-{256,512,1024,2048}.yaml`). With today's trainer, the best is
about 1.8× on the A10 at batch 1024 and 2× on the A100 at 2048. The A10 is still cheapest and fastest.
Above 1024 the per-row CPU work (SAG loop) and the ~160 s end-of-epoch pause dominate. Details are in
`docs/a100-vs-a10-performance.md`, "Batch-size sweep".

## Done

- 2026-11-24: first complete real-trainer run on Lambda.ai (run `fff5ae17`, `gpu_1x_a10`,
  trainer 0.3.1, t40 bundle from R2, `path-config-40c.yaml` + `short-train.yaml`, regime map
  asset): 4 JEPA epochs (~440 s each), trainer exit 0, `seal` wrote a 196-file manifest, 46 GB
  uploaded to `r2:giskard-results` in 245 s, state `succeeded`.

- 2026-11-22: end-to-end smoke test on Lambda.ai (`gpu_1x_a10`, us-east-1) with
  `wheels/smoke/giskard_smoke-0.0.1`: install, dataset/config download from `datasets.wat.im`,
  CUDA, output upload, results listing and presigned links (run `24cd53e7`, succeeded), and
  graceful stop (run `d424b41e`, stopped, checkpoint uploaded). No clusters left running.
