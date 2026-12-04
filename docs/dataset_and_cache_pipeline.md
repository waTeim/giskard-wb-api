# Dataset, cache and workspace construction: an overview to verify

Status: **draft for verification by the giskard-trainer maintainers.** Written 2026-12-01 by
the workbench side. Sources: the giskard-trainer 0.7.2 wheel, the sealed T40 base in R2, and job
logs 35 (0.6.0, full workspace) and 40 (0.7.1, incremental). Each claim is tagged:

- **[source]** read from 0.7.2 code;
- **[observed]** seen in storage or logs;
- **[inferred]** our reading. Please confirm or correct these.

Section 6 lists the points we most need checked.

## 1. The layers

```
prepared dataset (base)      vroot.h5, source/vroot.h5, meta.json      sealed, immutable
        │                    + context_cache/* shipped with it
        ▼
context caches               stage_a → stage_b → stage_b_v8 → stage_b_v9 (+ memmaps)
        │                    v8_source, v8b_targets, v9_targets
        ▼
run workspace                <output>/dataset = base files + caches + run artifacts
        │
        ▼
published outputs            runs/<id>/outputs/{dataset/<new files>, provenance.json}
                             cache/<base>/<fingerprint>/context_cache/<caches>
                             clades/<anchor>/clade.json
```

## 2. The prepared dataset (base)

The T40 base, `r2:giskard-datasets/t40-823fc8d5/`. **[observed]**

| File | Size | Role |
|---|---|---|
| `vroot.h5` | 147 MB | Prepared targets: rows, splits, labels. Its attribute `dataset_fingerprint` identifies the dataset. Its `/source` is an HDF5 link to the timeline. |
| `source/vroot.h5` | 1.64 GB | Source timeline (`source_timeline_v1`): 37.7 M timeline rows behind 1.11 M sample rows. |
| `meta.json` | 595 B | Dataset metadata. |
| `context_cache/…` | 42.8 GB | 17 cache files built by earlier full-workspace runs and shipped inside the base. |
| `trainer-artifacts.json` | — | Sealed inventory: `version`, `dataset_fingerprint` (`a86c4942…`), and `files` with each file's `size` and `sha256`. 20 files, 44.6 GB. |

- **Sealing.** `train.artifact_workspace seal` writes the inventory and `verify` checks it.
  `publish-base` uploads a sealed directory to a new prefix through file-ops. A base is never
  modified afterwards; a changed base gets a new prefix. **[source]**
- **0.7.2 additions.** A newly sealed base can also carry:
  - a `stage_b_candidates` index in the inventory, which maps a Stage B recipe hash to a legacy
    file;
  - audited Stage B verification records.

  The T40 base predates both. **[source]**, per the answers doc

## 3. Context caches

All caches live in `context_cache/`, next to the dataset in the workspace. Each name is
`<kind>.<identity>.h5`, where the identity is `stable_hash` of a manifest. The manifest is also
stored inside the file and checked against the expected one on every hit. A mismatch is an
error, never a silent rebuild. **[source]**

### 3.1 The dependency chain for the 40c config

| Cache | Built by | Identity manifest includes | T40 file in the base | Size |
|---|---|---|---|---|
| `v8_source.<id>.h5` | `v6_context.prepare_source_cache` | Cache version, a source contract (slow-horizon config, dataset fingerprint, source schema hash, max gap), and a **code hash** of the slow-momentum builders | `fb6a94a8…` | 67 MB |
| `v8b_targets.<id>.h5` | `v8_future.prepare_target_cache` (V8B variant) | Cache version, dataset fingerprint, target schema hash, max gap, and a **code hash** of the target builders | `38292d2a…` | 25 MB |
| `stage_a.<id>.h5` | `track_b_context.prepare_context_cache` | Unnormalized geometry: dataset fingerprint, schemas, the **selected row ids**, split identity, row-thinning identity, wall-flow scale, and a **code hash** of the context builders | `464e425e…` | 5.1 GB |
| `stage_b.<id>.h5` | `track_b_context._prepare_stage_b` | Normalized model input. The **recipe**: `stage_a_hash`, schemas, `normalizer_fit` (fit inputs), feature order, feature registry hash, and a **code hash** of the normalizer | Legacy `bd83cf62…` (statistics-keyed, see 3.2) | 6.7 GB |
| `stage_b.<recipe>.verified.json` | Same | Record binding a recipe to a Stage B HDF5: the audit, the artifact's metadata hash, and `record_sha256` | Not in the base; **seeded to the shared cache store on 2026-12-01** | 4.5 KB |
| `stage_b_v8.<id>.h5` | `v6_context` (physical/V8 model context) | Cache version, fingerprint, **`base_stage_a_hash`, `base_stage_b_hash`**, row identities, registry hash, temporal and slow normalizer hashes, V6 schema hash, `clip_abs` | `dc742faf…` | 6.7 GB |
| `v9_targets.<id>.h5` | `v9_future.prepare_cache` | Target version, source fingerprint, config, fit rows, **`base_targets`** (V8B file name), **`base_context`** (the V8 `stage_b_hash`), flow scale, band schema | `0f761212…`, `188afe86…` | 0.76–0.79 GB |
| `stage_b_v9.<id>.h5` | Same | The V8 context's manifest plus `v9_anchor_identity` | `360da098…`, `bd0f0274…` | 145–161 MB |
| `<stage_b_v9 file>.<row hash>.temporal.f32` (+ `.json` sidecar) | `train_paths_gen._read_full_lob_jepa_arrays` | The parent cache's name, the parent manifest's sha256, and a **hash of the row ids** read (one for train, one for validation) | 2 per V9 context | 3.9 GB / 7.3 GB |

**[inferred]** The V9 context HDF5 is a small overlay that links to the V8 tensors through
sibling HDF5 external links, which is why it's only 145–161 MB. The answers doc mentions such
links. Please confirm.

### 3.2 Stage B naming: legacy versus portable

**[source]**
- **Two names.** The *portable* name is `stage_b.<stable_hash(recipe)>.h5`. A *legacy* file is
  named by its fitted-statistics hash; on T40 that's `bd83cf62…`. It is equivalent to the
  portable one when the saved normalizer's fit inputs reproduce the recipe.
- **Lookup order in 0.7.2:**
  1. The verification record `stage_b.<recipe>.verified.json`, through `cache_io.available`.
  2. The portable HDF5.
  3. A scan of local `stage_b.*.h5` files.
  4. The base's `stage_b_candidates` index, if the base has one.
  5. Otherwise a build under the portable name.
- **Downstream effect.** The V8 identity includes `base_stage_b_hash`, and V9 includes the V8
  hash. So the Stage B name decides whether every downstream cache hits. Rebuilding Stage B under
  the portable name gives new V8, V9 and memmap names, even though the data is the same.

### 3.3 Things that change a cache key

**[source]**
- **Code hashes.** Most identities include `sha256(inspect.getsource(...))` of the builder
  functions. A trainer release that edits one of those functions, even cosmetically, changes the
  key. Every affected cache is then rebuilt, regardless of the base.
- **Row selection.** Stage A, and so everything after it, includes the selected row ids, the split
  identity and the row-thinning identity. A config that thins rows differently, or changes the
  split, builds its own cache chain.
- **Normalizer fit.** Stage B's recipe includes the normalizer's fit inputs.

**[inferred]** Because of the code hashes, the shared cache store only helps between runs of
trainer versions that leave those functions unchanged. Is there a list or test of which modules
take part in key derivation, so a release can say whether it invalidates caches?

## 4. Resolving a cache in an incremental workspace

**[source]** `cache_io.available(path)` is the single hook. In an incremental run
(`LambdaRun.cache_access`) it tries, in order:

1. **Local:** the file is already in `<output>/dataset/context_cache/`, either staged or built
   earlier in this run.
2. **Shared:** `<fingerprint>/context_cache/<name>` in the cache store, which the workbench
   gives each base its own of (workbench 0.4.3). Used only if the
   object has a `sha256`; a missing sha256 is logged and the lookup falls back to the base.
3. **Base inventory:** `context_cache/<name>` listed in the base's `trainer-artifacts.json`.
4. **Miss:** the builder builds the cache and calls `cache_io.used(path, built=True)`.

- **Verification.** Every fetch is checked against the size and sha256 recorded for that file.
- **Logging (0.7.2).** Each lookup is logged as `[cache lookup] <role> <name>: local …, shared …,
  base …`.
- **Staging.**
  - At start-up `prepare` stages the base's non-cache files. For a child run it also stages the
    parent's workspace from `provenance.json`.
  - The trainer also prefetches the caches named in the clade's `clade.json` `cachesUsed`.
    **[inferred]** In job 40 this list was empty, as the clade was new.
- **Early publication.** With `--publish-caches-early` (0.7.2), each builder's completion hook
  publishes the finished cache to the shared store right away. Dependencies go first; for
  example, the Stage B HDF5 is published before its record. Without the flag, caches are
  published when the run exits.

Every workbench run with trainer 0.7.2 or newer gets this flag (workbench 0.4.1).

## 5. Publication

**[source]** At exit (`seal` + `publish`), every workspace file is classified as one of:

| Class | Where it goes |
|---|---|
| `inherited` | Already in the base or an ancestor's outputs. Recorded with its `from`, not uploaded. |
| `reusedCache` | Fetched from the shared cache. Recorded, not uploaded. |
| `newCache` | Built by this run. Uploaded once to `<cache store>/<fingerprint>/context_cache/` with an immutable create. A conflict keeps the existing object, and the run's copy is kept private. |
| `runArtifact` | Checkpoints, models and reports. Uploaded to `runs/<id>/outputs/dataset/`. |

`outputs/provenance.json` is written last. It maps every workspace path to its origin and holds
the fingerprint, clade, parent, depth, environment, caches hit and built, and lineages. The
workbench reads it to fill in `publication` and to rewrite `clades/<anchor>/clade.json`.

## 6. Points to verify

1. **The chain and its inputs (3.1).** Is the table complete for the 40c config? Is any cache
   missing, e.g. `v8b_comparison_membership.*.npz`, or the target-cache variants other configs
   select? Which caches does a JEPA-only fork (no CVAE) actually touch?
2. **V9 overlays.** Does `stage_b_v9.*.h5` open the V8 file through an external link? If so,
   whenever a V9 context is staged, the V8 file must be staged too.
3. **Memmaps.** Are the `.temporal.f32` files fully determined by their V9/V8 context and row
   ids? If so, are they ever published twice under different names, e.g. once in the base and
   once in the shared store? (We'd rather transfer them than rebuild them.)
4. **Code hashes (3.3).** Which trainer releases since 0.6.0 changed a hashed builder function?
   Would 0.7.2 hit the 0.6.0 caches for `stage_a`, `v8_source`, `v8b_targets` and V9, given the
   Stage B record? Job 40 hit `stage_a`, `v8_source` and `v8b_targets` on 0.7.1, so at least
   those survived.
5. **Seeded record.** We seeded the record written by 0.6.0 run `67dd6e18`, 4,522 bytes with no
   `producer_environment`. The answers doc used the producer's 4,719-byte record. Are both
   equally valid inputs to `read_stage_b_verification`? The command accepted ours.
6. **Fingerprint scope.** The shared store is keyed only by `dataset_fingerprint`. T40 and T41
   share a fingerprint but hold different bytes under the same cache names, so the workbench now
   gives each base its own cache store (0.4.3). Should the trainer key caches by base, not
   fingerprint, or include the context in the fingerprint?
7. **One stored copy per cache.** Today a cache can exist in the base's `context_cache/`, in the
   shared store and in full-copy run outputs. Can the trainer guarantee it never publishes a
   `newCache` that is equivalent to a stored one under another name, the way a portable Stage B
   rebuilt next to legacy `bd83cf62…` would be? And which base caches could move to the shared
   store only, without breaking `verify` on the base, whose inventory requires every listed file?
8. **Expected reuse on the rerun.** We expect hits, not builds, for `stage_a`,
   `stage_b.bd83cf62…`, `stage_b_v8.dc742faf…`, one `v9_targets`, one `stage_b_v9` and its two
   memmaps. Is that right for the 40c short-train config?

## Priorities on the workbench side

- **No duplicate stored copies.** Every stored artifact should exist once. This matters most.
- **Transfer rather than rebuild.** Building a cache costs GPU time; transferring one is fast and
  free.
- **Build once.** A one-time build is acceptable only when no other source exists, and the result
  is then shared.
- **Download volume is not a goal.**
