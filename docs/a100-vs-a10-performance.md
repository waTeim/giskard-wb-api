# Why an A100 trains the t40 JEPA model slower than an A10

giskard-trainer 0.3.2 · t40 JEPA brancher · Lambda.ai · 2026-11-24

An A100 (40 GB) has several times the compute of an A10. On this model it took 1.3× as long per
epoch and cost twice as much per epoch. This note sets out what was measured, what that rules out,
the likeliest explanations, and changes to the trainer that could make larger GPUs pay off. It is
meant as the brief for reading the trainer code.

Evidence labels: **[measured]** from job logs · **[inferred]** follows from the measurements ·
**[conjecture]** plausible, needs checking in the code or a profile.

## Summary

- **[measured]** An ordinary training step takes 0.27 s on the A10 and 0.36 s on the A100. The H100 is
  no better (0.35 s). The A6000 is slowest (0.43 s).
- **[inferred]** The step is not limited by GPU arithmetic. If it were, the A100 and H100 would be
  several times faster than the A10, not 30% slower.
- **[measured, profile]** The step is host-bound: the GPU is busy for about 30% of it. There are about
  19,000 kernel launches per step. Most come from the GRU running one time step at a time, because
  `clean_context_representation` disables cuDNN on every step (see "Profiler results"). The A100 node
  is slower per launch (6.0 vs 4.3 µs) and ran at its 1,095 MHz application clock.
- **[conjecture]** Removing launch and sync overhead (CUDA graphs or `torch.compile`), keeping data on
  the GPU, and raising the batch size are the changes most likely to make larger GPUs worthwhile. A
  profile of ~50 steps on each GPU type would confirm the cause before any code changes.

## Profiler results (2026-11-24, trainer 0.4.0)

`torch.profiler` (CPU + CUDA, no stacks) over 40 ordinary JEPA steps from optimizer step 305, one
run per GPU (A10 `8049e933`, A100 `4e66b2f9`). The profiler roughly doubles host time per step, so
compare the two columns with each other, and the unprofiled times with the benchmark. All
**[measured]**:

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
| Reduce kernels | 2,220 (11 ms) | 4,210 (25 ms) |
| SM clock while training (`nvidia-smi`, median / max) | 1,695 / 1,695 MHz | 1,095 / 1,320 MHz |

What this shows:

1. **The model is host-bound.** Even without the profiler, the GPU is busy for only about 27% of the
   A10's step, and about 30% of the A100's. The rest of the time it waits for the CPU to queue
   kernels.
2. **Most launches come from the GRU running with cuDNN disabled.** Then PyTorch runs the GRU one
   time step at a time (`aten::_thnn_fused_gru_cell`): 135 steps × 2 directions per layer, plus the
   matching per-step `mm`/`t` in backward. That path takes about 57% of the profiled step. The same
   layers with cuDNN cost about 1 ms forward and 5 ms backward.
3. **Where it happens.** `train/jepa_context_generalization.py:clean_context_representation` switches
   modules to eval mode and wraps the pass in `torch.backends.cudnn.flags(enabled=False)`, because
   cuDNN's eval-mode RNN can't backpropagate. It runs on **every** step, at
   `train/train_paths_gen.py:21898`, for the clean context pass. That accounts for 3 of the 4.2 slow
   calls per step. The rest is the VAMP2 panel (`train/jepa_vamp2.py:102`, every 32 updates).
4. **Why the A100 is slower.** Every host-side cost is 25–40% higher on its AMD EPYC 7J13 (launch
   4.3 → 6.0 µs). Its GPU also ran at its 1,095 MHz *application* clock, not its 1,410 MHz boost, so
   these latency-bound tiny kernels each take longer (5.0 → 6.3 µs). It also launches about 2,000 more
   reduce kernels per step, likely because PyTorch picks a different reduction strategy for the
   A100's 108 SMs than for the A10's 72.

### Fixes suggested by the profile

| Change | Expected effect | Risk |
|---|---|---|
| In `clean_context_representation`, keep `nn.GRU` modules in training mode and leave cuDNN on; put only the other modules in eval mode. The encoder's GRUs are single-layer (`num_layers=1`), so `nn.GRU` applies no dropout and train and eval compute the same function. | Removes about 3/4 of the per-timestep GRU work: about 40% of the step, so roughly **1.5–1.8×** on every GPU. | Low. cuDNN and native kernels round differently (≈1e-6), so results aren't bit-identical with 0.4.0. |
| The same for the VAMP2 panel (`jepa_vamp2.py`): GRUs in training mode with cuDNN on, so both passes still use the same kernel. | Most of the remaining slow-path work; the VAMP2 step drops from ~1.8 s toward the ordinary step time. | Low, for the same reason; the replay check (`assert_close`, `atol=0`) still compares like with like. |
| Lock the A100's clock in the job's setup: `sudo nvidia-smi -lgc 1410,1410` (or `-ac 1215,1410`). | Up to about 1.3× for the GPU-side part on the A100. | Workbench-side change, per GPU type. |
| After that: CUDA graphs / `torch.compile(mode="reduce-overhead")`, fewer host syncs, larger batches (see below). | As in the remedies table. | As in the remedies table. |

## Batch-size sweep (2026-11-25, trainer 0.4.0, SAG on)

Only `branches.jepa.batch_size` changed, through a one-line overlay on `path-config-40c.yaml` +
`short-train.yaml`. There was no learning-rate scaling or other tuning. Each run timed every JEPA
optimizer step through epoch 1 without a profiler, then stopped. All **[measured]**:

| GPU | Batch | Median step | Rows/s | Epoch 1 (trainer `time=`) | Speed-up | Pause after epoch 1 | $/epoch incl. pause | Peak GPU mem | `val_align` after epoch 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A10 | 256 | 275 ms | 932 | 442 s | 1.00× | 160 s | $0.22 | 1.4 GB | 0.055 |
| A10 | 512 | 383 ms | 1,337 | 302 s | 1.46× | 154 s | $0.16 | 2.4 GB | 0.090 |
| A10 | 1024 | 632 ms | **1,620** | **245 s** | **1.80×** | 187 s | $0.15 | 4.8 GB | 0.160 |
| A10 | 2048 | 1,326 ms | 1,544 | 251 s | 1.76× | 154 s | **$0.14** | 9.6 GB | 0.156 |
| A100 | 256 | 355 ms | 720 | 568 s | 1.00× | 157 s | $0.40 | 1.4 GB | 0.052 |
| A100 | 512 | 459 ms | 1,115 | 361 s | 1.57× | 145 s | $0.28 | 2.4 GB | 0.088 |
| A100 | 1024 | 752 ms | 1,362 | 291 s | 1.95× | 170 s | $0.25 | 4.8 GB | 0.158 |
| A100 | 2048 | 1,479 ms | 1,385 | 276 s | 2.06× | 146 s | $0.23 | 9.6 GB | 0.153 |

Runs: A10 `2ec89d79` `9eb1de16` `030e88af` `60b17f80`; A100 `31320d4e` `45fde415` `77030d0c`
`d4a1d593`. The pause is the time between the last step of epoch 1 and the first step of epoch 2
(end-of-epoch validation and diagnostics). It is not part of the trainer's `time=`, and it doesn't
depend on batch size. `val_align` (lower is better) is after one epoch, i.e. after 4–8× fewer
updates at the larger batches; it says nothing yet about the quality reached after full training.

What this shows:

1. **With today's code, larger batches give at most about 1.8× on the A10 and 2× on the A100.** Both
   level off above batch 1024. At batch 2048 the A10 is slightly slower than at 1024.
2. **The A10 stays faster and cheaper at every batch size.** The A100's larger GPU doesn't help,
   because both GPUs stop scaling at about the same rate (1,600 vs 1,400 rows per second). If the GPU
   were the limit, the A100 would keep scaling well past the A10.
3. **Step time splits into a fixed part and a per-row part.** Fitting
   `step ≈ fixed + per_row × batch` to batches 256 and 1024 gives about 155 ms + 0.47 ms/row on the A10,
   and 225 ms + 0.52 ms/row on the A100. At 2048 the step is 20% above the line, so something grows
   faster than the batch. **[inferred]** The fixed part is mainly the cuDNN-off GRU, whose kernel
   count depends on the time steps rather than the batch. The per-row part fits the SAG graph's Python
   loop over every row on the CPU, and its O(B²) matrices explain the extra cost at 2048.
4. **The end-of-epoch pause is a large fixed cost.** At about 150–190 s, it is 40–75% of the training
   time per epoch once the batch is ≥1024. It has to shrink too, or large batches are worth much less
   over 200+ epochs.
5. **Memory is not a constraint:** 9.6 GB at batch 2048, on the A10's 24 GB.

**[conjecture]** What each fix should do: fixing the cuDNN-off clean pass cuts the fixed part, which
helps most at small batches. Vectorising SAG on the GPU cuts the per-row part, which is what is
blocking larger batches now. With both fixes, batches of 1024–2048 should scale much further, and
that is when the A100's bigger GPU could start to pay off.

## What was measured

Four runs of the same job: the same wheel (0.3.1 on the A10, 0.3.2 on the others; 0.3.2 only changes
the cache check), the same t40 dataset, and the configs `path-config-40c.yaml` + `short-train.yaml`
(4 JEPA epochs). All used Python 3.12.16, NumPy 2.5.5 and PyTorch 2.13.0+cu129, one GPU per run. All
four reached the same accuracy (top-1 0.426–0.433), so they did equivalent work.

| GPU | Host CPU (vCPUs) | Driver | Ordinary step | VAMP2 step | Epoch 1 | Epoch 2 | Epoch 4 | $/h | $/epoch |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A10 24 GB** | Intel Xeon Platinum 8358, Ice Lake, 2.6 GHz base (×30)* | 570.148 | **0.268 s** | **1.79 s** | **436 s** | **616 s** | **491 s** | 1.29 | **0.16** |
| H100 PCIe 80 GB | Intel Xeon Platinum 8480+ (×26) | 570.148 | 0.347 s | 2.50 s | 569 s | 751 s | 636 s | 3.79 | 0.60 |
| A100 SXM4 40 GB | AMD EPYC 7J13, Milan (×30) | 570.148 | 0.362 s | 2.44 s | 581 s | 764 s | 638 s | 1.99 | 0.32 |
| RTX A6000 48 GB | AMD EPYC Rome (×14) | 580.105 | 0.433 s | 2.99 s | 704 s | 913 s | 764 s | 1.09 | 0.21 |

Step times are the trainer's own `step_s(ordinary/scheduled)` at update 1280. They drift up by about
5% by update 3840 on every GPU. Epoch 3 logs no time. Prices are Lambda on-demand rates from
SkyPilot's catalog. Runs: A10 `fff5ae17`, A100 `4f8424d2`, H100 `fccf49a3`, A6000 `0c62ee55`.

\* CPU recorded on a later A10 node of the same type (run `6ae4c2c4`); the benchmark run predates the
`[giskard] env:` line.

Ordinary step relative to the A10: H100 1.29×, A100 1.35×, A6000 1.62×.

### Model and step shape (from the job log)

- Context encoder `lob_gru`: 3 layers, width 64, residual adds and two skips, attention readout (9
  heads), `execution=explicit_single_layer_grus`. Total 139,318 parameters.
- Input windows of 135 time steps × 41 features; 329,671 training and 174,718 validation windows;
  batch size 256, so 1,288 steps per epoch.
- Several forward passes per step: clean and corrupted context views (feature masking, modality
  dropout, Gaussian noise), a future encoder and a predictor. The losses include alignment,
  reconstruction, future variance, prototype, consistency, statistics, SAG and VICReg.
- Every 32 updates, a VAMP2 panel step (1,024 rows, `torch.autograd.grad`) runs with cuDNN disabled,
  as of the 0.3.1 fix for the eval-mode RNN backward crash.
- The prototype labeller is fitted on the CPU (`prototype_fit_device=cpu`).

## What the numbers rule out

- **[inferred] GPU throughput is not the limit.** In rough terms, one step's arithmetic is tens of
  GFLOP: a width-64 GRU over 135 steps at batch 256, a few passes, forward and backward. An A10 does
  that in a few milliseconds. The measured step takes 268 ms, so the GPU is probably busy only a small
  fraction of the time. Faster GPUs make no difference to the rest.
- **[inferred] VAMP2 slows every GPU by about the same factor.** The VAMP2 step costs 6.7–7.2× an
  ordinary step on all four GPUs. It adds about 15% to each epoch everywhere, so it doesn't explain the
  A100's slowdown relative to the A10. Fixing it is still the easiest gain.
- **[inferred] The extra work in epoch 2 runs at about the same speed on three of the four nodes.**
  Epoch 2 (with prototype evaluation) is 180–183 s longer than epoch 1 on the A10, A100 and H100, and
  209 s longer on the A6000. Whatever runs there, probably the CPU prototype fit and the evaluation,
  isn't what makes the A100 slower.
- **[inferred] Software versions are ruled out.** All four nodes ran the same Python, NumPy and
  PyTorch builds. The A10, A100 and H100 nodes also had the same driver.
- **[inferred] CPU vendor alone doesn't explain it.** The Intel H100 node was as slow as the AMD A100
  node, so "AMD is slower" isn't enough.

## Likely explanations

Ranked by how well each fits the numbers. These can be told apart with the checks in the next
section.

### 1. Per-kernel latency dominates, and the A10 has the lowest

**[conjecture]** A recurrent model at batch 256 issues thousands of small kernels per step. Each gate
GEMM per time step is about 256×64 by 64×192: too small to fill a large GPU, so its time is set by
launch latency and clock speed, not SM count. The GRU's 135 steps must run in order, so they can't
overlap. The A10's boost clock (about 1.7 GHz) is higher than the A100's (about 1.4 GHz), which is
about the size of the gap measured. Big GPUs also pay more fixed cost per kernel for scheduling across
more SMs.

*Fits:* the A100 is slower than the A10 by about the ratio of their clocks. *Doesn't fit well:* the
H100 PCIe and the A6000 have clocks as high as or higher than the A10's, but are slower too. So this
is probably only part of the explanation.

### 2. Single-thread host speed limits the Python and launch path

**[conjecture]** When kernels are tiny, each step's time is mostly the CPU's time to run the Python
training loop and queue the kernels through PyTorch's dispatcher, one thread. The A10, A100 and H100
nodes are VMs with different CPU generations, clocks and virtualisation overhead. A slower core, or a
vCPU without turbo, stretches every step by the same factor. The A6000 node, with an older AMD Rome
CPU, is the slowest, which fits this explanation.

*Fits:* the order A10 < H100 ≈ A100 < A6000, with step times shifted by a nearly constant factor.
*Check:* a single-thread Python benchmark and a loop of empty kernel launches on each node type.

### 3. Synchronisation every step serialises the CPU and GPU

**[conjecture]** The trainer logs `grad_p95`, clip rates and several loss terms. If any of them is
computed with `.item()`, `.cpu()` or NumPy each step, the CPU waits for the GPU every step and can't
queue ahead. The step time then becomes CPU time plus GPU latency, with no overlap. That makes both of
the costs above worse.

*Check:* look for host reads in the inner step (`.item()`, `float(tensor)`, `.cpu()`, `.numpy()`,
`torch.quantile` on gradients followed by Python logic). PyTorch's
`torch.cuda.set_sync_debug_mode("warn")` reports each one.

### 4. Batches are gathered and augmented on the CPU

**[conjecture]** The arrays are loaded into host memory: about 7.3 GB of training context and 3.9 GB
of validation context in float32. If each batch is gathered by random index in NumPy, augmented on
the CPU (feature masks, modality dropout, noise) and copied from unpinned memory, that's per-step CPU
work, plus a copy that can't overlap with compute.

*Check:* time the batch-preparation part of the step on its own. The whole dataset fits on the A100
40 GB and the H100 80 GB, where gathering on the GPU would remove this cost.

### 5. `explicit_single_layer_grus` may step through time in Python

**[conjecture]** If the 3-layer encoder runs one `nn.GRU` per layer, each layer is one cuDNN call,
which is reasonably efficient. If it loops over the 135 time steps in Python (`GRUCell` or manual
gates), that's about 400 Python iterations and several thousand kernels per forward pass, more in
backward, and more again for each extra pass (clean and corrupted views, future encoder). That
pattern would explain most of the step time on every GPU.

*Check:* read how `explicit_single_layer_grus` is implemented. This is the first thing to look at in
the code.

## Checks to run before changing code

1. **Profile 50 steps on the A10 and the A100** with `torch.profiler`, including CUDA activity and
   host-side stacks. Compare host time per step, the number of kernel launches, total GPU kernel time,
   and idle gaps on the GPU. If GPU kernel time is a small fraction of the step on both, explanations
   2–5 apply. If kernel time itself is longer on the A100, explanation 1 does.
2. **Count synchronisations** with `torch.cuda.set_sync_debug_mode("warn")` for a few steps.
3. **Micro-benchmark each node type** with a small diagnostic wheel run through the workbench, about
   10 minutes and well under $1 per GPU type. It would measure:
   - a single-thread Python loop;
   - 10,000 empty-kernel launches;
   - a 256×64×192 GEMM loop;
   - one `nn.GRU` forward and backward at batch 256 × 135 steps, with cuDNN and without;
   - a 6 MB host-to-device copy, pinned and unpinned.

   That separates CPU speed from GPU latency without touching the trainer.
4. **Log GPU utilisation** during a normal run (`nvidia-smi` every 30 s). The workbench job can add
   this to every run's log.

## Possible remedies and likely gains

These are estimates for a launch- and host-bound model of this kind, not promises. Each assumes the
profile confirms the matching cause. Gains multiply only partly, since each one removes part of the
same overhead.

| Change | Addresses | A10 | A100 / H100 | Notes |
|---|---|---:|---:|---|
| Run each GRU layer as one `nn.GRU` call over all time steps, not a Python loop over time | 5 | 2–5× if it loops now | 2–5× | Only applies if the current code loops in Python. Residual and skip connections between layers can stay. |
| CUDA graphs or `torch.compile(mode="reduce-overhead")` for the step | 1, 2 | 1.5–3× | 2–5× | Needs fixed shapes (drop the last partial batch) and no host syncs inside the captured region. RNG for the augmentations must be graph-safe. |
| Remove host syncs from the inner step; compute logging statistics every N steps | 3 | 1.1–1.5× | 1.1–1.5× | Also needed before CUDA graphs can work. |
| Keep the dataset on the GPU; gather and augment batches there | 4 | limited (24 GB) | 1.1–1.5× | The training and validation arrays together are about 11 GB in float32. That fits on the A100 and H100, and in bf16 on the A10. |
| Larger batches (1024–4096), with learning rate and regulariser weights adjusted | 1, 2 | about 1.5–2× | 3–8× | The biggest gain on large GPUs: the same fixed cost per kernel then does more work. It changes how training behaves (VICReg, prototype statistics, VAMP2 panel), so the model owner has to decide. |
| Limit the 0.3.1 cuDNN-off workaround to the double-backward part, or run the panel in train mode with dropout off | VAMP2 | about 1.1× | about 1.1× | The VAMP2 step is about 15% of each epoch on every GPU. |
| bf16 autocast | compute | small | small now | Helps only once the model is compute-bound, after the changes above. |
| Fit prototypes on the GPU | epoch-2 overhead | saves part of the ~180 s per evaluation epoch | the same | The same small saving on every GPU. |

## When a bigger GPU would be worth it

- **[inferred]** For the same work, a GPU matches the A10's cost per epoch only if it is faster by its
  price ratio: **1.54× for the A100** ($1.99 vs $1.29 per hour) and **2.94× for the H100** ($3.79).
  Today they are 0.77× and 0.79× as fast.
- **[conjecture]** Changes that only cut fixed overhead (CUDA graphs, no syncs, data on the GPU) speed
  up every GPU. They probably keep the A10 the cheapest per epoch while making all runs much shorter.
  Larger batches are what let the A100 and H100 use their extra compute. With batch 2048 and graphs,
  the A100 could plausibly reach 2–4× the A10's throughput. That would pass its break-even point and
  bring a 200-epoch run from about 29 hours on the A10 to under 10.
- Until the trainer changes, the workbench stays on the A10: about 29 hours and about $37 for 200
  epochs, against about $73 on the A100 and about $137 on the H100.

## Gaps in the data

- The A10 benchmark node's CPU wasn't logged; a later A10 node of the same type reported an Intel
  Xeon Platinum 8358 (Ice Lake, 2.6 GHz base, 3.4 GHz turbo). The H100 node's Xeon 8480+ has a
  lower base clock (2.0 GHz), which fits explanation 2.
- The profile covers ordinary steps only: the stack-attributed window and the micro-benchmarks
  didn't finish within the 60-minute run limit, because building the profiler's report tables
  in-process took 7–11 minutes per window. Next time, export the trace only and analyse it
  offline.
- There is one run per GPU type. Lambda nodes of the same type can differ in host CPU, as the H100
  PCIe and SXM5 offerings do.

---

Data source: giskard-wb-api job logs for runs `fff5ae17`, `4f8424d2`, `fccf49a3` and `0c62ee55` on
2026-11-24 (A100, H100 and A6000 on trainer 0.3.2; A10 on 0.3.1). Throughput and cost figures come
from the trainer's step and epoch timings and Lambda list prices.
