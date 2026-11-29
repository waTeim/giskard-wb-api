# Requirements: GPU-based JEPA prototype refresh

This document covers giskard-trainer ≥ 0.5.0 on the t40 JEPA brancher. Its target readers are the
people who change the trainer. It defines what a GPU implementation of the prototype refresh's
K-means must do, how closely it must match today's CPU results, and how to accept it without
running a full training job.

Evidence labels: **[measured]** from job logs and run outputs · **[code]** read from the 0.5.0 wheel ·
**[estimate]** expected, needs confirming.

## 1. Why

**[measured]** These figures are from run `b0ff84a7` (A10, batch 256, `path-config-40c.yaml` +
`short-train.yaml`, 2026-11-28):

| Epoch 2, the first refresh | Time |
|---|---:|
| Training steps | ~100 s |
| Robust K-means selection (`robust_refresh.timing_sec.total_refresh_selection`) | **132 s** |
|   20 random-seed candidates × 20 iterations | 74 s |
|   Top 5 continued to convergence (~290 iterations) | 52 s |
|   Pairwise family analysis | 6 s |
| Everything else in the refresh: embedding passes, 2 checkpoints, snapshots, PNGs, JSON | ~20 s |

The refresh at epoch 3 took 113 s for its K-means. Each refresh runs about 690 Lloyd iterations on
N = 329,671 train embeddings, with K = 6 and D = 32, at about 0.19 s per iteration.

**[estimate]** At the production cadence of one refresh every 5 epochs, over 150–250 moving epochs,
that is 30–50 refreshes. They cost about 1.1–1.8 h per run, against about 8 h of training steps.

**[code]** The cost comes from two things in how each iteration is computed, not from the size
of the problem:
- **The distances.** `_assign_to_centroids_np` (`train/analyze_jepa_checkpoints.py:477`) computes
  `((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)`. That allocates a temporary array
  of N × K × D (253 MB) on every iteration.
- **The means.** The centroid update makes K boolean-mask passes over `x`.

## 2. Scope

**In scope:** the K-means work inside `refresh_prototypes`, which `train/train_paths_gen.py:19804`
calls through `robust_refresh_select` (`:19473`). That covers:

1. The 20 initial candidates (`refresh_kmeans.initial_seeds`). Each is K-means++ initialisation
   (`_analysis_kmeans_np`) followed by `initial_max_iter` Lloyd iterations with `tol=0.0`.
2. The previous-centroids candidate (`include_previous_centroids`).
3. Continuation of the `continuation_top_n` best candidates, in chunks of `continuation_step`, up to
   `total_max_iter` iterations with `tolerance`.
4. The non-robust path (`_kmeans_np` in `train_paths_gen.py:12960`), used when
   `refresh_kmeans.enabled` is false.
5. Any other per-refresh N × K distance computation, if it is cheap to include: assignment,
   inertia, soft targets.

**Out of scope:**
- The selection logic after the candidates exist: ranking, families by ARI, the continuity
  tiebreak, the partition gate and Hungarian matching. Its behaviour must stay as it is, though it
  may consume GPU-produced arrays.
- Checkpoint contents and size, which are tracked separately.
- Changes to the algorithm, such as subsampling or early stopping of the initial candidates. These
  can be offered later as opt-in configuration, but are not part of this work.

## 3. Functional requirements

| ID | Requirement |
|---|---|
| F1 | **Same algorithm.** Lloyd iterations with the same assignment rule (squared Euclidean, argmin over K), the same mean update and the same iteration counts as today. |
| F2 | **Same convergence test.** Stop when `labels == new_labels` for every point, **or** when `abs(relative inertia improvement) <= tol`. The checks and their order must match `_kmeans_step_from_centroids`, including that `tol=0.0` for the initial candidates means "labels unchanged". |
| F3 | **Same empty-cluster handling.** The robust path keeps the previous centroid for a cluster with no points (`_kmeans_step_from_centroids`). The non-robust `_kmeans_np` replaces it with a random point from its RNG. Keep each path's behaviour. |
| F4 | **Same initialisation.** K-means++ seeding must produce the **same initial centroids** as today for the same seed: `np.random.default_rng(seed)`, the same `integers` and `choice(p=...)` calls, in the same order. Running the seeding on the CPU is acceptable and recommended: it is K passes over N, which costs milliseconds. Bit-identical starting points are what make the comparison in §6 meaningful. |
| F5 | **Same seeds.** The candidate seeds stay `base_seed + i`, with `base_seed = seed + epoch * 1000003`. Seed order and candidate IDs are unchanged. |
| F6 | **Same outputs.** Return the same tuple as today, `(centroids float32 [K,D], labels int64 [N], inertia float, info dict)`, as NumPy arrays. The `info` dict keeps `iterations`, `converged` and `last_step_relative_improvement`. Nothing downstream should need to change. |
| F7 | **Batch the candidates.** The 20 initial candidates should run as one batched problem, shape `[C, N, K]` or chunked, rather than 20 sequential calls. Continuation of the top candidates can be batched too. Each candidate keeps its own convergence state and iteration count, and a converged candidate stops changing. |
| F8 | **Device selection.** A new config key, `refresh_kmeans.device`, accepts `auto` (the default), `cuda` or `cpu`. `auto` uses CUDA when the training device is CUDA. Today's `"kmeans_device": "cpu"` metadata (`train_paths_gen.py:15868`) must report the device actually used. |
| F9 | **CPU path.** The CPU path must stay available, both for CPU runs and for comparison. It should get the same vectorised distance (§4, N1) so that it is also about 10× faster. |

## 4. Numerical requirements

| ID | Requirement |
|---|---|
| N1 | **Distances.** Use `‖x‖² − 2·x·Cᵀ + ‖c‖²` through a matmul, and clamp at 0. Inputs stay float32. The expanded form loses precision when `x` and `c` are close; with normalised embeddings (`normalize_embeddings: true`) and D = 32, float32 is adequate for the argmin. For **inertia**, recompute the distance to the assigned centroid in float64, either directly as `‖x − c_label‖²` or with float64 accumulation. |
| N2 | **Centroid means.** Accumulate sums and counts in **float64** (`index_add_`/`scatter_add_` into float64 buffers, or `torch.bincount` with weights), then cast to float32. This makes the means independent of reduction order to well below float32 resolution. |
| N3 | **Determinism.** For fixed inputs, repeated runs on the same GPU type must give identical labels and centroids. Use deterministic reductions: float64 accumulation through `index_add_` is deterministic in practice for these sizes, or the sums can be computed as a one-hot matmul. Verify it under `torch.use_deterministic_algorithms(True)` in the tests. |
| N4 | **Tie-breaking.** `argmin` must resolve exact ties to the lowest index, as NumPy does. `torch.argmin` returns the first minimum. Keep it that way, and don't replace it with a top-k. |
| N5 | **Precision of the convergence test.** The test in F2 compares whole label vectors, so a single point whose distance is within rounding of a centroid boundary can add or remove an iteration. This is expected. It is covered by the tolerances in §6, not by requiring bit-identical labels. |

## 5. Performance and resource requirements

| ID | Requirement |
|---|---|
| P1 | **Total selection time.** `robust_refresh.timing_sec.total_refresh_selection` must be **≤ 5 s on an A10** for the 40c configuration, against 132 s today. **[estimate]** about 1–3 s is achievable: one iteration over all 20 candidates is a `[20·N, 32] × [32, 6]` matmul plus a scatter. |
| P2 | **CPU fallback time.** The CPU path must take ≤ 20 s on the A10 node's host CPU, a 30-vCPU Xeon 8358. |
| P3 | **GPU memory.** The embeddings are 42 MB (N × D float32). Batched distances for 20 candidates are 20 × N × K float32 = 158 MB. The peak extra memory must be ≤ 1 GB, or the work must be chunked over candidates or rows to stay under a configurable limit. Training at batch 2048 uses 9.6 GB of the A10's 24 GB. |
| P4 | **No extra host round-trips.** Keep the embeddings on the GPU when they are already there. `encode_future_np_current` currently copies them to NumPy batch by batch; add a tensor-returning variant. Copy only the final labels and centroids back. Within an iteration, the only host sync allowed is the convergence check: one small boolean per candidate. |
| P5 | **No effect on training state.** The refresh must not change the RNG streams used by training (Python, NumPy or torch, CPU or CUDA), except where the CPU K-means++ already uses its own `default_rng(seed)`. Today's guard that compares `hash_state_dict` before and after must keep passing. |

## 6. Acceptance: offline comparison against saved refreshes

Every run saves the inputs and outputs of each refresh, so the new code can be checked against the
current implementation without training. The saved data for run `b0ff84a7` (R2
`giskard-results/runs/b0ff84a7-…/outputs/dataset/branches/j40c_phased_smoke_jepa_k6.refresh_checkpoints/`):

- `refresh/epoch_000{2,3}/pre_refresh/`: assignments, soft targets and centroids before the refresh.
- `refresh/epoch_000{2,3}/post_refresh/`: `centroids.npy`, `centroids_raw_new.npy`,
  `assignments_train.npy`, `metrics.json` and `hungarian_cost.npy` (epoch 3).
- `jepa.pre_refresh_epoch_000{2,3}.ckpt`: the model state from which `fit_emb` can be recomputed.
- `runs/p40c_phased_smoke/jepa/refresh/prototype_refresh_epoch_000{2,3}.json`: the full
  candidate table, with seeds, iterations, inertias, families, the selected candidate and
  `timing_sec`.

**The test harness, an offline script plus a unit test:**

1. Rebuild `fit_emb` from the pre-refresh checkpoint and the dataset. If the checkpoint doesn't
   make that practical, add an opt-in debug flag that saves `fit_emb` as `.npy` beside the
   refresh snapshots.
2. Run `robust_refresh_select` with the CPU implementation (reference) and the GPU implementation
   (candidate) on the same `fit_emb`, `previous_centroids` and `previous_labels`.
3. Compare the two runs against these thresholds:

| ID | Check | Threshold |
|---|---|---|
| A1 | Initial centroids for every candidate (F4) | **Bit-identical** |
| A2 | Final labels per candidate, as an ARI between the reference and GPU runs | ≥ 0.9999; also report the number of points whose label differs |
| A3 | Final inertia per candidate | relative difference ≤ 1e-5 |
| A4 | Iteration count per candidate | equal, or ±1 when A2 shows boundary flips (N5) |
| A5 | Candidate ranking by inertia, and the family partition | identical |
| A6 | **Selected candidate, family and `selection_reason`** | **identical** for both saved refreshes |
| A7 | Committed centroids after Hungarian matching | max abs difference ≤ 1e-5 |
| A8 | Selection time, GPU path | P1 met on an A10 |
| A9 | Determinism: GPU run repeated 3× | bit-identical outputs (N3) |

If A6 fails on a near-tie, for example a continuity tiebreak within
`continuity_tiebreak_max_relative_inertia_gap`, the reference and candidate must both be shown to
sit inside that gap. That counts as an accepted difference only with the model owner's sign-off;
the comparison must never pass silently.

**Synthetic unit tests**, small and CPU-runnable in CI, with CUDA tests skipped when no GPU is
present:
- Well-separated Gaussian blobs: CPU and GPU give the same labels exactly.
- An empty cluster reached mid-run: F3 behaviour for both paths.
- `tol=0.0` against `tol>0`: F2 iteration counts match the reference.
- Exact ties: points equidistant from two centroids get the lower index (N4).
- Batched against unbatched candidates: identical per-candidate results (F7).

## 7. End-to-end acceptance on the workbench

After the offline checks pass, run `path-config-40c.yaml` + `short-train.yaml` on an A10 through
giskard-wb-api, with the same dataset (`r2:giskard-datasets/t40-823fc8d5/`) and asset
(`configs/regime-map-40a.json`) as `b0ff84a7`:

| Check | Expected |
|---|---|
| `timing_sec.total_refresh_selection`, epochs 2 and 3 | ≤ 5 s each, against 132 s and 113 s |
| Epoch 2 `time=` | about 120 s, against 257 s |
| Refresh logs: `new_counts`, drift, `selection_reason` | the same as `b0ff84a7` (the runs are deterministic, but see N5) |
| Final `val_align`, `prototype_top1/balanced` at epoch 4 | within run-to-run variation of `b0ff84a7` (0.0311, 0.428/0.428) |
| `kmeans_device` in the resolved config | `cuda` |

## 8. Reporting

- Keep `robust_refresh.timing_sec`, and add `device` and `batched_candidates` to it.
- Print one log line per refresh, for example
  `[refresh] kmeans selection 1.8 s on cuda (21 candidates, 688 iterations)`, so the cost shows in
  the job log without opening the JSON.
- Report the time spent in the rest of `refresh_prototypes`, about 20 s today: checkpoints,
  snapshots, PNGs and JSON. That shows the next cost to tackle.

## 9. Related, not required here

- **Checkpoint size.** Full checkpoints are 115–156 MB for a model of 178k parameters, under 1 MB of
  weights, and a run writes about 10 of them. They probably carry data-sized state; this hasn't been
  checked. That costs disk writes in the refresh and upload volume on the workbench.
- **Opt-in algorithmic speed-ups**, for the model owner to decide: screen the initial seeds on a
  subsample, or stop the initial runs early with a tolerance. Either would change which candidates
  reach continuation.
