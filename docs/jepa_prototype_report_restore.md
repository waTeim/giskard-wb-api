# Assemble a published JEPA run for a local prototype report

Use this guide to restore a finished JEPA model into a specified **prepared dataset directory** that already contains a compatible `context_cache/`. The prototype report reads ordinary files at dataset-relative paths. The large transfer decision is how much training history to bring back. The selected model is one loose file. Replaying every saved epoch also requires the checkpoint windows.

## Choose the destination and model

Identify these values before transferring data. The examples below use shell variables local to the command session.

| Input | Meaning |
| --- | --- |
| `dest` | Absolute path to the directory containing `context_cache/`. The report will open `$dest/vroot.h5` and `$dest/branches/`. On a native checkout this is typically `datasets/<dataset>/local/targets-<fingerprint>/`. A portable dataset has the same files at its root. |
| `results`, `job` | The configured results-store identifier and the published **job ID** whose model you want. A facility may map that store to R2 or another backend. |
| `stem` | The selected brancher filename with `.brancher.pt` removed. For example, label `j41a` and six prototypes gives `j41a_jepa_k6`. Read the actual name from the inventory, especially for a fork with a new label. |
| `training_name` | The trainer's run name under the dataset's `runs/`, for example `p41a`. A continuation can keep this name while receiving a new job ID. |

If the destination contains **only** the cache, also obtain the prepared `vroot.h5`, its `meta.json`, and the source timeline to which the HDF5 `/source` link resolves. A sealed portable base normally uses `source/vroot.h5`. A native prepared dataset can already have a working relative link to its original source. Reuse that pair if its dataset fingerprint matches the published run and the link opens. Preserve the recorded link layout when copying a portable pair.

## Transfer list

Paths below are relative to `dest`. The table uses the named-lineage layout. For an older unlabelled model, read the actual names from the inventory. Its checkpoint directory can be `branches/refresh_checkpoints/`.

| Select these logical files | What they provide |
| --- | --- |
| **`branches/<stem>.brancher.pt`** | Required selected export. It contains the model weights, prototype centroids, normalization metadata and, for current exports, train and validation row IDs. This file is individually addressable even when all checkpoint windows are archived. |
| `branches/<stem>.split_manifest.json` and `branches/<stem>.split_manifest.npz` | Include both for the standard report's chronology section. The JSON identifies and hashes the NPZ membership table. The core selected-model calculation can use the row IDs embedded in the brancher. |
| `branches/<stem>.refresh_checkpoints/*.ckpt` | Include all active checkpoints for full spectral, forecast and prototype-change histories, including numbered resume, pre/post-refresh, freeze-candidate and Phase C states. For a subset, select the epochs of interest and expect gaps. Prototype-change history needs at least one captured historical state in addition to the selected export. |
| `branches/<stem>.brancher.pt.trainer/metrics.jsonl` | The producing run's recorder history for the trainer-health plots. This is a loose file even in archived publications. Use the published version if the local copy ends at an earlier epoch. The report reads this JSONL directly. |
| `runs/<training_name>/branch/brancher_artifact_manifest.json` and `runs/<training_name>/run_manifest.json`, when present | Associate the training run with the model by content hashes and recover recorded settings such as path weights. These files can be members of a logs tar. |
| `branches/<stem>.prototype_semantics.json` and `branches/<stem>.prototype_calibration.json`, if used | Reviewed labels and a separately fitted calibration, respectively. Include any evaluation regime map explicitly named by your **report** config. |
| `branches/<stem>.brancher_summary.json` and `branches/<stem>.brancher.pt.verification.json`, when published | Small records for checking the selected epoch, stop epoch, model hash and verification result before running the report. A failed training job can still publish a brancher. Carry its verification status forward. |

The core report obtains the taxonomy and normalizer from the brancher. Standalone `.taxonomy.pt`, `.future_normalizer.json`, `probe_*.pt`, prior report HTML and optimizer inputs can be omitted from a JEPA-only report transfer. A report config that enables CVAE diagnostics additionally uses matching CVAE run logs, particularly `branch_coverage.csv`, `branch_probability_stats.csv` and selection metadata. Use `--no-include-cvae` for JEPA only. [Report inputs and run association](../train/prototype_report.py) · [Checkpoint discovery](../train/jepa_spectral_analysis.py) · [Recorder history](../train/jepa_trainer_report.py)

## Resolve the published objects

1. Read these three objects through the storage facility. Keep them in a local working directory outside the dataset. The output inventory describes the published physical objects, including tars. Copying it into a partially restored dataset as its local seal would describe a different tree.

   ```sh
   work=$(mktemp -d)
   file-ops read "$results" "runs/$job/control/exit.json" > "$work/exit.json"
   file-ops read "$results" "runs/$job/outputs/provenance.json" > "$work/provenance.json"
   file-ops read "$results" "runs/$job/outputs/dataset/trainer-artifacts.json" > "$work/trainer-artifacts.json"
   ```

   Use the actual facility executable in place of `file-ops`. Check each read's exit status. Require a completed publication (`uploadExitCode == 0`) and compare the SHA-256 of the inventory **bytes** to `exit.json.inventorySha256`. The separate `exitCode` describes training. Confirm `provenance.runId`, the dataset fingerprint (`datasetFingerprint` in provenance and `dataset_fingerprint` in the inventory), and agreement between the two records' file and active-member indexes (provenance also supplies `from`). Inspect `lineages[].verification` when present, or the verification sidecar for older runs.

2. For each wanted logical path `P`, look up its physical object `K`. If the inventory's `archiveMembers[P]` exists, that value is `K`. The entry `files[K].members[P]` gives the member size, SHA-256 and payload byte offset. Otherwise `K = P` and `files[P]` must be a loose file. A legacy loose publication can have no `archiveMembers` field. To enumerate checkpoints, take the union of the loose paths and the **keys** of `archiveMembers` under the lineage checkpoint directory. Historical tars can still list superseded versions of the same path.

3. Look up `provenance.files[K].from` for the owner of each physical object. Use the configured store handles with the following keys. For example, a child can reference its parent's `window_0016-0020.tar` and its own final-state tar in the same inventory.

   | Owner | Store to read | Key within that store |
   | --- | --- | --- |
   | `{"run":"OWNER"}` | Results store | `runs/OWNER/outputs/dataset/K` |
   | `{"base":"…"}` | Base store identified by provenance | `K` |
   | `{"cache":"…"}` | Configured shared-cache root | `<dataset fingerprint>/K`, where `K` starts with `context_cache/`. The recorded cache owner already includes the fingerprint. Apply it once. |

   This lookup works for loose files, archives and inherited objects. A cache conflict can leave the required bytes owned by a run. If a needed cache dependency is absent from the run inventory, consult the matching base's `trainer-artifacts.json` and the fingerprint-scoped cache receipts or file-operation metadata. Preserve the hash-specific name expected by the brancher. [Publication format and file-operation contract](lambda_workspace.md)

   For a named lineage, this `jq` query lists the actual remote objects needed for the brancher and all saved checkpoint epochs. Each line gives the physical path, owner, byte count and SHA-256. This works for archived and loose runs. Apply the same lookup to the split manifests, metrics and run manifests in the table above.

   ```sh
   jq -r --arg stem "branches/$stem" '
     . as $p | (.archiveMembers // {}) as $members |
     ([.files | to_entries[] | select(.value.members == null) | .key] + ($members | keys)) |
     map(select(. == ($stem + ".brancher.pt") or
                (startswith($stem + ".refresh_checkpoints/") and endswith(".ckpt")))) |
     map(. as $path | $members[$path] // $path) | unique[] |
     . as $key | $p.files[$key] | [$key, (.from | tojson), .size, .sha256] | @tsv
   ' "$work/provenance.json"
   ```

4. Fetch each distinct `(store, key)` once into scratch. Verify the physical size and SHA-256 against `files[K]` before installing it. For loose files, install the verified bytes as `dest/P`. For tars, extract only the chosen **active** members into scratch, verify their names, sizes and hashes, then install them as `dest/P`. Create parent directories as needed. Reuse byte-identical files. If an existing model, checkpoint or metrics log differs, retain a copy or choose a separate destination for that lineage before replacing it. Use temporary files and rename verified files into place so an interrupted transfer can be retried.

   For a run-owned object the read is `file-ops read "$results" "runs/$owner/outputs/dataset/$key"`. For example, redirect this command to `"$work/object.tar"` for a checkpoint window. The following extracts the requested logical paths into a fresh staging directory. `archive` is the dataset-relative index key, such as `branches/j41a_jepa_k6.refresh_checkpoints/window_0016-0020.tar`. Supply all needed members of that tar as trailing arguments.

   ```sh
   python - "$work" "$archive" "$logical_path" <<'PY'
   import json, sys, tempfile
   from pathlib import Path
   from train import run_archives
   from train.lambda_store import file_record

   work = Path(sys.argv[1])
   archive, *members = sys.argv[2:]
   inventory = json.loads((work / "trainer-artifacts.json").read_text())
   run_archives.validate_index(inventory)
   record = inventory["files"][archive]
   if not members or any(inventory["archiveMembers"].get(p) != archive for p in members):
       raise SystemExit("Select active members of this archive")
   tar = work / "object.tar"
   if file_record(tar) != run_archives.payload(record):
       raise SystemExit("Downloaded archive size or SHA-256 differs from the inventory")
   stage = Path(tempfile.mkdtemp(dir=work))
   run_archives.unpack(tar, record, stage, members)
   print(stage)
   PY
   ```

   Refresh windows can be partial. Final and report archive names can carry epoch or job-ID suffixes. Resolve their actual names from the index. For the two run manifests in the transfer list, extract the active version of each. To reconstruct a complete **append-only** run log for a separate analysis, read the log segments in parent-to-child order. The loose trainer `metrics.jsonl` is already the recorder's published file.

## Check the assembled directory

For a named model with checkpoint history, verify this layout.

```text
<dest>/
  vroot.h5
  meta.json
  source/vroot.h5                       # portable layout; follow the actual /source link
  context_cache/                        # compatible local cache
  branches/
    <stem>.brancher.pt
    <stem>.split_manifest.json
    <stem>.split_manifest.npz
    <stem>.refresh_checkpoints/*.ckpt
    <stem>.brancher.pt.trainer/metrics.jsonl
  runs/<training_name>/                 # matching run manifests, if published
```

- **Dataset.** Open `vroot.h5` and compare the fingerprint in `/manifest/schema` to the published fingerprint. Confirm that `/data/path`, `/data/meta` and the linked `/source` open. A native prepared root and a portable root can have different file hashes because the source link was relocated.
- **Cache.** For Track B, read `cache_paths.stage_b` and `stage_b_hash` from the brancher's saved `track_b_context` metadata. For V7 and later targets, use `relative_path` and `identity` from the brancher's `<version>_target_cache` record. Check those files and follow their HDF5 external links recursively. For example, a V9 run can require `stage_b_v9.<hash>.h5` **and** its linked `stage_b_v8.<hash>.h5`, plus `v9_targets.<hash>.h5` **and** its linked `v8b_targets.<hash>.h5`. Runs with the same dataset fingerprint can use different transforms. Fetch only missing or mismatched dependencies. [Stage B resolver](../train/train_paths_gen.py) · [Target-cache reader](../train/prototype_report.py)
- **Model and history.** Compare local files to their selected loose or member records. Verify that the split JSON's `membership_table.path` resolves to the local NPZ with its recorded SHA-256. Compare the local checkpoint basenames with the epochs selected from the index. Extra checkpoints from another job under the same stem can enter discovery. Isolate them from this report's checkpoint directory.
- **Paths recorded on the training host.** Preserve dataset-relative paths under `dest`. Some older exports store an absolute `selected_post_refresh_checkpoint`; the optional lineage-assignment comparison can be unavailable on another host even when the named checkpoint is present. The report's independent selected-model measurements still use the local brancher.

## Generate the report

From a Giskard checkout with the matching trainer dependencies installed, supply the prepared directory and an explicit brancher. The output path below is relative to `dest`.

```sh
python -m train.prototype_report "$dest" \
  --brancher "branches/$stem.brancher.pt" \
  --output "runs/prototype_report/$stem" \
  --no-include-cvae
```

The entry page is `$dest/runs/prototype_report/$stem/index.html`. The machine-readable result is `prototype_report_summary.json` beside it. Allow writable space for the report and its generated sibling `.prototype_report_cache/`.

For a selected-model report without any historical checkpoint captures, add `--config /path/to/report.yaml` to the command and include this setting in that file. It disables the prototype-change section, which needs a historical state for comparison. To include that section and cover the full run, restore the checkpoint history listed above.

```yaml
prototype_change_history:
  enabled: false
```
