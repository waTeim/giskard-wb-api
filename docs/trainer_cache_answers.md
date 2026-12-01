# T40 context-cache reuse in trainer 0.7.2

**For the next T40 A10 run, seed the existing Stage B verification record once using the command in Q2.** The published T40 base predates the producer index. Installing the wheel alone on a fresh worker with an empty shared cache would still rebuild Stage B and V8. The record lets the worker fetch the legacy pair by exact name. The promotion below was verified against the actual local export using a temporary cache store. The Workbench store still needs the record. [Original questions and job observations](trainer_cache_questions.md) · [Worker guide](lambda_workspace.md)

## Q1. Why did job 40 miss caches that job 35 used?

The sealed T40 inventory in `export/t40-823fc8d5/trainer-artifacts.json` lists 20 files and 44,621,812,223 bytes. It includes the statistics-keyed `stage_b.bd83cf62….h5` and `stage_b_v8.dc742faf….h5`. It has neither the recipe-keyed verification record nor a recipe-keyed Stage B HDF5 for `ce98c617…`. Job 35 had the legacy file on disk, found it by inspecting local HDF5 manifests and wrote a verification record after auditing it. On job 40, trainer 0.7.1 could fetch from the base only by exact name. Both portable names missed, and the local scan had no legacy HDF5 to inspect. [Stage B selection and audit](../giskard_features/track_b_context.py) · [Incremental staging](../train/lambda_workspace.py)

Changing only `base_stage_b_hash` from `bd83cf62…` to `ce98c617…` in the exported V8 manifest reproduces the reported change from `dc742faf…` to `4a5b9de1…`. The 40c config selects V9, whose target and context keys depend on V8. A different V9 context filename also changes the temporal memmap filenames. The two exported V9 context HDF5 files are 145–161 MB each. The approximately 11.17 GB per variant belongs to its train and validation temporal memmaps together. Job 40 stopped in V8. The downstream misses are a prediction. [V8 identity](../giskard_features/v6_context.py) · [V9 identity](../giskard_features/v9_future.py) · [Temporal memmaps](../train/train_paths_gen.py)

The Stage B legacy scan was the only cache-directory enumeration identified in the feature builders. Checkpoint-version and branch discovery operate on staged run artifacts. A separate checkpoint resolver knew its HDF5 filename but previously checked only local disk. In 0.7.2 that resolver uses lazy fetch for exact names in the dataset cache directory and for sibling HDF5 external links such as a V9 overlay’s V8 tensors. A saved absolute path on the original host remains a local fallback. The resolver records cache use after its contract checks succeed. [Checkpoint resolver](../train/train_paths_gen.py) · [Checkpoint discovery](../train/train_env.py) · [Branch discovery](../train/cvae_realized_future_context.py)

## Q2. How do I reuse the legacy file on the existing T40 base?

Run this on the producer with access to the receipt and its sibling HDF5. Replace `BASE_STORE_ID`, `CACHE_STORE_ID` and the executable path with the values used by the job. For mounted stores, pass their directory paths and omit `--file-ops`. The command is included in `dist/giskard_trainer-0.7.2-py3-none-any.whl`. [Promotion command](../train/lambda_workspace.py) · [File-operation contract](lambda_workspace.md#file-operation-contract)

```sh
python -m train.lambda_workspace publish-stage-b-record \
  --record datasets/t40/local/targets-823fc8d53720f3c6/context_cache/stage_b.ce98c6171edf87b1b1c071b04e1d8799891cb8698f2c77bc965fded345c2969f.verified.json \
  --base-store BASE_STORE_ID --cache-store CACHE_STORE_ID --file-ops /path/to/file-ops
```

The command validates the receipt against the local HDF5, hashes the HDF5 once, and checks its size and SHA-256 against the sealed inventory. It checks for a conflicting shared artifact and uses immutable create for the receipt. An identical retry succeeds. The only training payload uploaded is the receipt. The existing base stays usable, including for a 0.7.1 worker reading the seeded shared store. A receipt recovered from an earlier run can also be promoted using its own bytes and matching sibling HDF5. [Verification and audit binding](../giskard_features/track_b_context.py) · [Immutable store operations](../train/lambda_store.py)

| Checked on the local producer | Value |
| --- | --- |
| Dataset fingerprint | `a86c4942c637e8d4e254141b0bb68fcf4be1bca586ac20c8e4d391879a36b14c` |
| Destination key within the cache store | `<fingerprint>/context_cache/<receipt filename>` |
| Receipt size and file SHA-256 | 4,719 bytes, `bb0017a5cd8b892ef0137b2951209153def1db3c45ff188c2197081a680ab214` |
| Selected HDF5 | `stage_b.bd83cf62fc8ef202d48fe8d994e82e474edff1baa447f9e9a8434aa78fe025a3.h5` |
| HDF5 size and file SHA-256 | 6,721,556,019 bytes, `7acc4245a07ba155a3b6d265bfa0d3c946d26194a8284b3704b97888e3e21b96` |
| Existing numerical audit | 256 rows, maximum Stage B temporal error about `1.91e-6`, tolerance `1e-5` |

## Q3. Can the worker select a legacy candidate without downloading the others?

Yes. On a newly sealed base, 0.7.2 builds `stage_b_candidates` in `trainer-artifacts.json` from locally readable legacy HDF5 manifests. Each entry maps a recipe hash to an exact inventory path and its file SHA-256. To reconstruct the recipe, the sealer replaces the fitted-statistics hash with the saved normalizer’s fit inputs and checks the filename and normalizer provenance. When multiple local artifacts match, it uses the same lexicographic precedence as the local scan. A sealed base can also include an audited verification record. [Sealer and verifier](../train/artifact_workspace.py) · [Legacy recipe reconstruction](../giskard_features/track_b_context.py)

The worker first tries the verification record, then the portable HDF5 and compatible files already on disk. If those miss, it looks up the recipe in the in-memory base index. It transfers one matching HDF5, verifies the bytes against the inventory, checks the manifest and runs the existing numerical audit before writing a receipt. A stronger requested audit still triggers a recheck. A malformed mapping, conflicting digest or failed audit raises an error. The file facility still needs only whole-file `stat`, `read` and `create`. An old base without a record or index retains the cold-build fallback. [Resolver](../train/lambda_workspace.py) · [Audit and portable lookup](../giskard_features/track_b_context.py)

To produce a self-contained base, place any existing validated receipt beside the legacy HDF5 in a writable staging copy. Use a new destination for this newly sealed inventory.

```sh
python -m train.artifact_workspace seal --dataset /staging/new-base
python -m train.artifact_workspace verify --dataset /staging/new-base
python -m train.lambda_workspace publish-base --directory /staging/new-base \
  --destination NEW_BASE_STORE --file-ops /path/to/file-ops
```

## Q4. Should we rebuild, and how much time should we reserve?

Reuse the verified legacy name and fitted transform. That preserves downstream cache identities. A genuine miss creates the portable name. Subsequent jobs on the same fingerprint can reuse a published cache across clades. A change in recipe, a conflicting immutable object or an interrupted transfer can change which files are reusable. [Cache identity and verification](../giskard_features/track_b_context.py)

| T40/A10 observation | What can be budgeted |
| --- | --- |
| Job 40 completed cold Stage B in about 8 minutes. | One measured Stage B build. |
| Job 40 stopped roughly 10 minutes into cold V8. | About 18 minutes had elapsed across those two phases. V8 completion time is unknown. |
| Job 40 never started V9. | Cold V9 and the total cold-chain duration still require measurement. |
| The earlier four-epoch A10/batch-256 run took 1,522 s, including transfers. | A warm full-workspace reference of 25 min 22 s. |

Use the proposed 90-minute run to check warm reuse after promotion. Look for the `bd83cf62…` Stage B hit and the `dc742faf…` V8 hit. Even on a hit those two files total about 13.46 GB of transfers to a fresh worker. Job 40’s earlier 6.9 GB of staging excludes them. For a cold deadline, add measured build times, training, transfers and final publication. The interrupted job supplies no complete cold A10 baseline. [Job observations](trainer_cache_questions.md) · [Earlier A10 timings](a100-vs-a10-performance.md#whole-run)

## Q5. What progress will a cold V8 or V9 build print?

V8 physical context and V9 target and static-context builds report their phase and elapsed wall time. During row writes the logs show completed/total rows, percentage, mean rows/s for that phase and ETA. Updates follow roughly five-percentage-point increments at chunk boundaries, with a 30-second heartbeat during slow chunks or blocking I/O. V9 identifies origin collection and contract fitting separately. Those phases report elapsed time because their row completion is unknown. A final duration is printed after HDF5 close and atomic rename. Hits skip build reporting. [Progress reporter](../giskard_features/cache_progress.py) · [V8 writer](../giskard_features/v6_context.py) · [V9 writers](../giskard_features/v9_future.py)

## Q6. What survives a stop?

Add **`--publish-caches-early`** to the incremental `python -m giskard_trainer` command when a later job should benefit from completed work even if the first worker disappears. Each builder’s completion hook checks the local artifact and its dependencies and synchronously publishes the finished bytes. This adds hashing and transfer time during the job. The default publishes during finalization. [Worker guide](lambda_workspace.md#published-files-and-recovery) · [Early publication and recovery](../train/lambda_workspace.py)

| State at the stop | Outcome |
| --- | --- |
| Writer still has a temporary or partial file | It can be saved under the run’s recovery outputs if finalization runs. It is excluded from verified inputs and shared-cache publication. |
| Early immutable create completed | A fresh anchor can reuse those bytes immediately. Stage B’s HDF5 is handled before its verification record, and a temporal memmap before its sidecar. A shared conflict preserves the existing winner. The producing run keeps its alternate and any dependent cache classified as private when final publication completes. |
| Hard kill before the relevant create completed | Only objects already committed to durable storage are assured. A later run may need to audit a finished HDF5 again or rebuild unfinished work. |
| Normal exit, training error or SIGTERM with time to finish | The wrapper seals and publishes. The trainer’s usage record tracks builds and hits separately from which uploads were created, reused or conflicted. A rename immediately before termination can leave a complete file without a usage entry. |
| Run lacks final `outputs/provenance.json` | Its committed shared caches may be reusable. Parent reconstruction requires the final marker. If the disk survived, retry `train.lambda_workspace publish` with the original run ID, stores and exit code. |

## Q7. How can an operator explain a miss from the log?

Read the `[cache lookup]` lines preceding the build. Each identifies the role, filename and outcomes for the sources actually consulted. For example, `local miss, shared miss, base inventory hit` means the base supplied that exact key. `shared missing SHA-256` explains a fallback to the base. A local hit can show the original base, shared cache or run recorded during staging. A fork restores its parent’s inventory during staging. Subsequent lazy lookups consult shared storage and the base. Repeated identical outcomes are suppressed for the same role and filename. Transport and verification failures propagate. [Cache tracking](../giskard_features/cache_io.py) · [Workspace resolver](../train/lambda_workspace.py)

On a receipt miss the trainer names the missing JSON before probing the portable HDF5. It reports the local legacy scan and the indexed candidate or index miss before building. Regression tests exercise an old base with no mapping, an inventoried receipt, a promoted shared receipt, and a new index without a receipt. The last three preserve the producer’s V8 key and avoid transferring unrelated HDF5 files. Separate tests cover interrupted builds, early-publication conflicts, checksum handling, checkpoint resolution and progress. [Workspace regression tests](../train/test_lambda_workspace.py) · [V8 contract tests](../train/test_v8_context.py) · [V9 cache parity](../train/test_v9_endpoint_targets.py)

**Release verification.** The 0.7.2 changes passed 133 offline tests. The installed wheel also promoted the actual T40 receipt to a temporary filesystem store and reproduced its bytes exactly. These checks establish the lookup and publication behavior. Cold V8 and V9 timings on the A10 remain unmeasured.
