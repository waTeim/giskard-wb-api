# t40 JEPA training performance: baseline and history

**Baseline:** giskard-trainer 0.6.0 · t40 JEPA brancher · Lambda.ai · 2026-11-29

This is the reference for future performance work on the trainer and the workbench. The
[baseline](#baseline-trainer-060-2026-11-29) section is current. The [history](#history-trainer-03x04x-2026-11-24-25)
section keeps the November 0.3.x/0.4.0 measurements that led to the 0.5.0 and 0.6.0 fixes; its
conclusions about GPU choice and batch size no longer hold.

Evidence labels: **[measured]** from job logs or run outputs · **[inferred]** follows from the
measurements · **[conjecture]** plausible, needs checking.

## Summary

- **[measured]** An ordinary epoch on an A10 at batch 256 takes **~115 s** of trainer `time=`, down
  from 491 s on 0.3.1 (4.3×). The 0.5.0 cuDNN fix (`clean_forward_mode`) did most of that. 0.6.0's
  GPU K-means cut the K-means selection in a prototype refresh from 132 s to **2.6–5.5 s**, so the whole
  refresh now takes 13–18 s.
- **[measured]** **Batch 1024 is no longer faster.** It does 4× fewer steps per epoch but takes about
  the same time on both GPUs. With the learning rate unchanged, it also ends 4 epochs at more than
  twice the `val_align` (0.076–0.079 vs 0.031, where lower is better).
- **[measured]** **The A100 is no faster than the A10** (about 10% slower at batch 256, 3% faster at
  1024) and costs 1.54× as much per hour. **The A10 at batch 256 is the configuration to use** and the
  baseline for comparisons.
- **[measured]** Only half of the trainer's own time is in `time=`. The brancher took 708 s, of which
  344 s were the three training epochs' `time=`. The other ~364 s are validation, diagnostics,
  checkpoints, the freeze epoch and the export. They aren't broken down, and they are now the largest
  unexplained cost.
- **[measured]** Data movement is ~6 min per run. 44.6 GB comes down and 46.2 GB goes back up, at
  ~1.7–2.9 Gbit/s. The upload is almost all the input dataset, re-uploaded because the trainer
  writes into the dataset directory.

## Baseline (trainer 0.6.0, 2026-11-29)

### Setup

Four runs of the same job. They used wheel `giskard_trainer-0.6.0`, the t40 dataset
`r2:giskard-datasets/t40-823fc8d5/`, and the configs `path-config-40c.yaml` + `short-train.yaml`,
with `bench/batch-1024.yaml` (`branches.jepa.batch_size: 1024`) for the batch-1024 runs. They all ran
Python 3.12.16, NumPy 2.5.5 and PyTorch 2.13.0+cu129 (driver 570, selected by `uv --torch-backend
auto`), on one GPU, with `refresh_kmeans.device: auto`, which resolves to `cuda`.

| GPU | Host CPU | $/h |
|---|---|---:|
| A10 24 GB | Intel Xeon Platinum 8358 ×30 | 1.29 |
| A100 SXM4 40 GB | AMD EPYC 7J13 ×30 | 1.99 |

`short-train.yaml` runs 4 JEPA epochs:
- **Epochs 1, 2 and 4** train, at 1,288 steps per epoch for batch 256 or 322 for batch 1024.
- **Epoch 3 does no optimizer steps.** It refreshes the prototypes, compares the fit with epoch 2's
  and freezes the targets. It logs no `time=`.
- Prototypes refresh every epoch here (`refresh_frequency: 1`); production refreshes every 5.

The training data held in memory is about 11 GB: 329,671 training and 174,718 validation windows of
135 × 41. This is the stage A and B caches (4.9 + 6.4 GB) and will grow with the dataset.

### Per-epoch results

All values are **[measured]** from the trainer's log lines. "Epoch N" is the trainer's `time=` for
that epoch. Epoch 2's time includes the first refresh; the second refresh is in epoch 3.

| Run | GPU | Batch | Epoch 1 | Epoch 2 | Epoch 4 | `val_align` epochs 1 → 4 | top-1 / balanced, epoch 4 | $/epoch (epoch 4) |
|---|---|---:|---:|---:|---:|---|---|---:|
| `77235651` | **A10** | **256** | 96.7 s | 132.3 s | **114.8 s** | 0.0526 → **0.0311** | 0.428 / 0.428 | **$0.041** |
| `67dd6e18` | A10 | 1024 | 102.3 s | 128.8 s | 113.2 s | 0.1540 → 0.0763 | 0.436 / 0.382 | $0.041 |
| `f0d2ea7c` | A100 | 256 | 105.6 s | 143.7 s | 126.9 s | 0.0531 → **0.0307** | 0.435 / 0.440 | $0.070 |
| `b650e0c0` | A100 | 1024 | 98.5 s | 125.2 s | 109.9 s | 0.1565 → 0.0792 | 0.432 / 0.374 | $0.061 |

For comparison, the A10 at batch 256 on 0.5.0 (`b0ff84a7`) took 95.1 s, 257 s and 113 s for epochs
1, 2 and 4. Its epoch 1 loss was 0.2434 and `val_align` 0.0526, so 0.6.0 changed only the refresh.

### Prototype refresh

| Run | Refresh | K-means selection | Candidates / Lloyd iterations | Rest of refresh | Total |
|---|---|---:|---|---:|---:|
| `77235651` A10 b256 | epoch 2 / 3 | 5.41 s / 2.79 s | 20 / 689 · 21 / 585 | 12.95 s / 12.74 s | 18.4 s / 15.5 s |
| `67dd6e18` A10 b1024 | epoch 2 / 3 | 5.37 s / 3.10 s | 20 / 669 · 21 / 649 | 11.18 s / 11.43 s | 16.5 s / 14.5 s |
| `f0d2ea7c` A100 b256 | epoch 2 / 3 | 5.48 s / 2.57 s | 20 / 649 · 21 / 576 | 11.40 s / 11.83 s | 16.9 s / 14.4 s |
| `b650e0c0` A100 b1024 | epoch 2 / 3 | 5.29 s / 2.77 s | 20 / 774 · 21 / 774 | 10.13 s / 10.43 s | 15.4 s / 13.2 s |

The 0.5.0 baseline was 132 s and 113 s of selection, with ~20 s of the rest of the refresh.

- **Exact results.** `77235651` reproduced `b0ff84a7` bit for bit: the same selected candidate,
  family and reason, the same Hungarian mapping, and identical assignment and centroid hashes and
  iteration counts for all 20 and 21 candidates. The CPU fallback replayed both saved refreshes the
  same way in 10.7 s and 9.2 s (`train/replay_jepa_refresh.py`).
- **Breakdown of `77235651`'s first refresh** (`timing_sec`):
  - seeding 2.29 s (K-means++ on the CPU, kept there for exact results)
  - initial candidate runs 4.15 s
  - continuation 0.26 s
  - pairwise and family analysis 1.0 s
  - of the rest of the refresh: checkpoints 2.64 s, reports and images 0.6 s, embedding 0.3 s
- **[inferred]** The first refresh's extra ~1.7 s in the initial runs is the Triton kernels
  compiling on first use. Later refreshes take ~2.6–3.1 s.
- **[measured]** About 9 s of each refresh's "rest" isn't covered by the breakdown.

### Whole run

| Run | Queued (submit → running) | Running (to finished) | Dataset download | Brancher (`total_brancher_sec`) | of which epoch `time=` | Upload |
|---|---:|---:|---:|---:|---:|---:|
| `77235651` A10 b256 | 321 s | 1,522 s | 213 s | 708 s | 344 s | 147 s |
| `67dd6e18` A10 b1024 | 261 s | 1,458 s | 142 s | 704 s | 344 s | 152 s |
| `f0d2ea7c` A100 b256 | 264 s | 1,476 s | 131 s | 741 s | 376 s | 154 s |
| `b650e0c0` A100 b1024 | 272 s | 1,408 s | 125 s | 697 s | 334 s | 154 s |

The times come from the workbench timestamps, the `[giskard]` download/upload lines and
`runs/p40c_phased_smoke/branch/stage_timing.json`.

**[inferred]** About 450 s of each running phase is in none of these columns: trainer start-up,
loading about 11 GB of caches (`context_full_lob_read_sec` is only 19 s of it), and work after the
brancher.

#### Data movement

- **[measured]** The download is 21 objects, 44.6 GB, at 1.7–2.9 Gbit/s.
- **[inferred]** This run's log reports cache hits only on `stage_a` (4.9 GB), `stage_b` (6.4 GB)
  and the small v8 source/target caches. The `stage_b_v8`, `stage_b_v9` and `*.temporal.f32` caches
  (~28 GB) are downloaded but not referenced by this config.
- **[measured]** The upload is 200 objects, 46.2 GB, about 150 s. Only ~1.5 GB of it is new output:
  checkpoints, reports and metrics. The rest is the dataset, uploaded back because the trainer writes
  into the dataset directory, which is uploaded whole.

### 200-epoch estimate (A10, batch 256)

| Item | Low | High |
|---|---:|---:|
| Training epochs (200 × 115 s `time=`) | 6.4 h | 6.4 h |
| Refreshes (40 at every 5 epochs × ~16 s) | 0.2 h | 0.2 h |
| Per-epoch work outside `time=` | none | 200 × ~113 s = 6.3 h |
| Queue, setup, download, upload, start-up | 0.4 h | 0.4 h |
| **Total** | **~7 h ($9)** | **~13 h ($17)** |

The high column assumes all ~339 s of non-`time=` brancher work in this run recurs for each of the 3
training epochs: 364 s, less 25 s of data reads. The low column assumes none of it does.

**[conjecture]** The truth is in between. Part of it is clearly one-off: the freeze epoch, the Phase C
candidate evaluation and the export. A per-epoch wall time narrows this range (see
[next steps](#next-steps)). Set `compute.maxRuntimeMinutes` to the high figure plus margin, about
900, until it is measured.

### What this shows

1. **Steps are no longer host-bound in the old way.** **[inferred]**
   - At batch 256, ~1,288 steps fit in ~115 s, about 89 ms per step averaged over ordinary and
     scheduled steps. The 0.5.0 run measured 50 ms ordinary and 170 ms scheduled.
   - At batch 1024 an epoch takes the same time with 4× fewer steps, so a step's cost is now roughly
     proportional to its rows. A bigger batch no longer spreads a fixed cost.
   - The 0.4.0 fit was 155 ms + 0.47 ms/row on the A10. The fixed part has mostly gone; the per-row
     part, the SAG graph's per-row loop being the main 0.4.0 suspect, is what's left.
2. **The A10 remains the right GPU.** **[measured]** The A100 matches the A10 to within ±10% at
   either batch, so it costs 50–70% more per epoch. **[inferred]** Neither GPU is compute-bound, and
   the A100's slower host CPU still shows at batch 256.
3. **Batch 1024 changes training, not speed.** **[measured]** At the same learning rate it converges
   more slowly per epoch (`val_align` 0.076 vs 0.031 after 4 epochs) and gives lower balanced
   accuracy (0.38 vs 0.43). Larger batches are worth revisiting only after the per-row cost is
   reduced, and only with learning-rate scaling, which is the model owner's call.
4. **The next big cost is outside `time=`.** **[measured]** Up to half of the brancher's 708 s isn't
   training steps. In 0.4.0 the end-of-epoch pause was 150–190 s. **[inferred]** It must now be under
   ~100 s, since the brancher total bounds it, but it isn't measured on its own.

### Next steps

Ranked by expected value. Each should be measured against the A10 batch-256 rows above.

| # | Change | Owner | Expected effect |
|---|---|---|---|
| 1 | **Log wall time per epoch**, including end-of-epoch validation, diagnostics and checkpoints (e.g. `epoch_wall_s` next to `time=`), and break down the ~9 s unexplained per refresh | Trainer | Narrows the 7–13 h estimate. Shows whether validation or checkpointing is the next target |
| 2 | Upload only the trainer's outputs, not the dataset directory | Workbench, with a trainer flag or output dir | ~44 GB and ~2.5 min less per run. Grows with the dataset. **But** [run extension](run_extension.md) uses a parent's uploaded dataset as the child's input, so this needs the child's dataset to be assembled from the original dataset plus the parent's `branches/` and `runs/` |
| 3 | Download only the caches a config uses | Workbench (dataset prefix or manifest), or trainer reports what it needs | **[inferred]** ~28 GB and ~1.5 min less per run |
| 4 | Shrink the refresh checkpoints (115–156 MB each for a <1 MB model; they carry the full embedding arrays) | Trainer | Fewer GB written and uploaded per refresh; matters at 40 refreshes per run |
| 5 | Profile one ordinary step at batch 256 on 0.6.0 (`torch.profiler`, export the trace and analyse it offline) | Either | Shows what the per-row cost is now: SAG, augmentation or data gathering |
| 6 | Vectorise SAG and do batch gathering and augmentation on the GPU, then CUDA graphs / `torch.compile` | Trainer | **[conjecture]** The remaining route to faster steps and to larger batches paying off |
| 7 | Move K-means++ seeding to the GPU | Trainer, model owner decides | Saves ~2.3 s per refresh (~1.5 min per run); gives up exact equality with the CPU path. Low priority |

### Reproducing the baseline

Create the run with `POST /api/runs` (body below), then start it with `POST /api/runs/:id/start`.
For batch 1024, append `{"object": {"store": "minio", "bucket": "giskard-artifacts", "key":
"configs/bench/batch-1024.yaml"}}` to `config`. For the A100, set `"gpuType": "A100"`.

```json
{
  "name": "bench A10 trainer 0.6.0 (t40, short-train, b256)",
  "trainer": {"store": "minio", "bucket": "giskard-artifacts",
              "key": "wheels/giskard-trainer/giskard_trainer-0.6.0-py3-none-any.whl",
              "entrypoint": "giskard_trainer"},
  "dataset": {"store": "r2", "bucket": "giskard-datasets", "prefix": "t40-823fc8d5/"},
  "config": [
    {"object": {"store": "minio", "bucket": "giskard-artifacts", "key": "configs/path-config-40c.yaml"}},
    {"object": {"store": "minio", "bucket": "giskard-artifacts", "key": "configs/short-train.yaml"}}
  ],
  "assets": [{"store": "minio", "bucket": "giskard-artifacts", "key": "configs/regime-map-40a.json"}],
  "compute": {"gpuType": "A10", "gpuCount": 1, "maxRuntimeMinutes": 60}
}
```

What to record:
- The `[jepa-trainer] epoch=` lines, i.e. `time=`, `val_align` and top-1/balanced.
- The `[refresh]` lines.
- `stage_timing.json`.
- The `[giskard] downloaded`/`uploaded` lines.
- The run's `startedAt`/`finishedAt`.

To check that a trainer change leaves the refresh untouched, replay the saved pre-refresh
checkpoints of a baseline run with `python -m train.replay_jepa_refresh --device cuda|cpu
jepa.pre_refresh_epoch_000{2,3}.ckpt`.

### Gaps in the baseline

- One run per configuration. Lambda nodes of one type can differ in host CPU, and download speed
  varied 1.7–2.9 Gbit/s between runs.
- The 4-epoch config has 3 training epochs and refreshes every epoch. A production run's phases,
  evaluation frequency and checkpoint count differ.
- Peak GPU memory wasn't captured. On 0.4.0 it was 1.4 GB at batch 256 and 4.8 GB at batch 1024.
- Per-step timing (ordinary vs scheduled) wasn't captured for 0.6.0. The 0.5.0 figures were 50 ms
  and 170 ms on the A10.

---

## History (trainer 0.3.x–0.4.0, 2026-11-24/25)

These measurements led to the cuDNN fix in 0.5.0 and the GPU refresh in 0.6.0. Absolute times are
superseded. The A100's and the larger batches' poor showing here was due to host overhead that
0.5.0 removed.

### Four GPUs (trainer 0.3.1/0.3.2)

Same job and configs as the baseline, on Python 3.12.16, NumPy 2.5.5 and PyTorch 2.13.0+cu129. All
**[measured]**:

| GPU | Host CPU (vCPUs) | Ordinary step | VAMP2 step | Epoch 1 | Epoch 2 | Epoch 4 | $/h | $/epoch |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A10 24 GB** | Intel Xeon Platinum 8358 (×30) | **0.268 s** | **1.79 s** | **436 s** | **616 s** | **491 s** | 1.29 | **0.16** |
| H100 PCIe 80 GB | Intel Xeon Platinum 8480+ (×26) | 0.347 s | 2.50 s | 569 s | 751 s | 636 s | 3.79 | 0.60 |
| A100 SXM4 40 GB | AMD EPYC 7J13 (×30) | 0.362 s | 2.44 s | 581 s | 764 s | 638 s | 1.99 | 0.32 |
| RTX A6000 48 GB | AMD EPYC Rome (×14) | 0.433 s | 2.99 s | 704 s | 913 s | 764 s | 1.09 | 0.21 |

Runs: A10 `fff5ae17`, A100 `4f8424d2`, H100 `fccf49a3`, A6000 `0c62ee55`. **[inferred]** The step
was not limited by GPU arithmetic: the A100 and H100 were 30% slower than the A10, not several times
faster. Epoch 2 was ~180 s longer than epoch 1 on every GPU because of the CPU prototype refresh.

### Profiler results (trainer 0.4.0)

`torch.profiler` over 40 ordinary JEPA steps from optimizer step 305 (A10 `8049e933`, A100
`4e66b2f9`). The profiler roughly doubles host time per step. All **[measured]**:

| Per step | A10 (Intel 8358) | A100 (AMD 7J13) |
|---|---:|---:|
| Step without profiler (steps 200–300) | 317 ms | 415 ms |
| Step with profiler | 579 ms | 717 ms |
| GPU busy (union of kernel intervals) | 86 ms | 124 ms |
| Kernel launches | 18,700 | 20,700 |
| Mean kernel duration | 5.0 µs | 6.3 µs |
| CPU per `cudaLaunchKernel` | 4.3 µs | 6.0 µs |
| GRU forward with cuDNN **off**: calls / CPU / launches | 4.2 / 77 ms / 3,430 | 4.2 / 91 ms / 3,430 |
| GRU forward with cuDNN on: calls / CPU / launches | 6.0 / 1.3 ms / 26 | 6.0 / 1.4 ms / 26 |
| Backward `MmBackward0` + `ThnnFusedGruCellBackward0` + `TBackward0` | 255 ms | 345 ms |
| Backward `CudnnRnnBackward0` | 5 ms | 6 ms |
| SM clock while training (median / max) | 1,695 / 1,695 MHz | 1,095 / 1,320 MHz |

Findings:
1. **The step was host-bound.** The GPU was busy for about 27–30% of each step.
2. **Most of the launches came from one place.** `clean_context_representation` disabled cuDNN on
   every step, so the GRUs ran one time step at a time.
3. **Fixed in 0.5.0.** `clean_forward_mode` keeps the dropout-free GRUs in training mode with cuDNN
   on, which gave 4.6× on epoch 1.
4. **Why the A100 was slower.** It paid 25–40% more for every host-side cost on its AMD EPYC 7J13,
   and it ran at its 1,095 MHz application clock.

Not yet acted on: lock the A100's clock in the job setup (`sudo nvidia-smi -lgc 1410,1410`).
Irrelevant while the A10 is the chosen GPU.

### Batch-size sweep (trainer 0.4.0, SAG on)

Only `branches.jepa.batch_size` changed. Each run stopped after epoch 1. All **[measured]**:

| GPU | Batch | Median step | Rows/s | Epoch 1 | Speed-up | Pause after epoch 1 | Peak GPU mem | `val_align` after epoch 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A10 | 256 | 275 ms | 932 | 442 s | 1.00× | 160 s | 1.4 GB | 0.055 |
| A10 | 512 | 383 ms | 1,337 | 302 s | 1.46× | 154 s | 2.4 GB | 0.090 |
| A10 | 1024 | 632 ms | 1,620 | 245 s | 1.80× | 187 s | 4.8 GB | 0.160 |
| A10 | 2048 | 1,326 ms | 1,544 | 251 s | 1.76× | 154 s | 9.6 GB | 0.156 |
| A100 | 256 | 355 ms | 720 | 568 s | 1.00× | 157 s | 1.4 GB | 0.052 |
| A100 | 512 | 459 ms | 1,115 | 361 s | 1.57× | 145 s | 2.4 GB | 0.088 |
| A100 | 1024 | 752 ms | 1,362 | 291 s | 1.95× | 170 s | 4.8 GB | 0.158 |
| A100 | 2048 | 1,479 ms | 1,385 | 276 s | 2.06× | 146 s | 9.6 GB | 0.153 |

Runs: A10 `2ec89d79` `9eb1de16` `030e88af` `60b17f80`; A100 `31320d4e` `45fde415` `77030d0c`
`d4a1d593`. The pause is the time between epoch 1's last step and epoch 2's first: validation and
diagnostics, outside `time=`.

What the sweep showed:
- **The step split into a fixed part and a per-row part.** **[inferred]** Fitting it gave
  155 ms + 0.47 ms/row on the A10, and 225 ms + 0.52 ms/row on the A100. The fixed part was the
  cuDNN-off GRU, removed in 0.5.0. The per-row part fitted the SAG graph's CPU loop over rows.
- **Larger batches still help, but less.** On 0.6.0 the fixed part is gone, so batch 1024 no longer
  helps (see the baseline).

### Hypotheses from 0.3.x, and where they stand

| Hypothesis | Status |
|---|---|
| Per-kernel latency and clock speed dominate | Confirmed as part of the cause; largely removed by the 0.5.0 cuDNN fix |
| Single-thread host speed limits the launch path | Confirmed: the A100's AMD host was 25–40% slower per launch. Still visible at batch 256 on 0.6.0 |
| A host sync every step serialises the CPU and GPU | Unchecked. `torch.cuda.set_sync_debug_mode("warn")` would show it |
| Batches gathered and augmented on the CPU | Unchecked. The 11 GB of training data fits on the A100 and H100; in bf16 on the A10 |
| `explicit_single_layer_grus` steps through time in Python | Ruled out by the profile: with cuDNN on, a GRU forward is 26 launches, so each layer is one `nn.GRU` call. The per-timestep path came from cuDNN being off |
| CPU prototype fit costs ~180 s per refresh | Fixed in 0.6.0 (GPU K-means, 13–18 s per refresh) |

---

Data sources: giskard-wb-api job logs and run outputs (`stage_timing.json`, `jepa/metrics.jsonl`,
`jepa/refresh/prototype_refresh_epoch_*.json`) for the runs named above. Prices are Lambda on-demand
rates from SkyPilot's catalog.
