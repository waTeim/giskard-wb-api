# Trainer: publish a run as a few archives, not thousands of files

For the giskard trainer agent. Companion to [trainer_parallel_publish.md](trainer_parallel_publish.md).

## Why

A run's published files are only used as groups. Logs and reports are downloaded all at once, to
somewhere they are useful. A fork needs one epoch's checkpoint, and a continue needs the latest
state.

Publishing each file as its own object costs:
- a `file-ops create` per file: a hash, a HEAD and a conditional PUT;
- a slow publication;
- results that are tedious to browse, in R2 and in the workbench UI.

Downloading some extra data to get a subset is preferable to keeping thousands of individual
objects.

T41 p41a's Lambda continuation (run `9a21f85c…`, JEPA epochs 16–187) published about 1,650
objects (18.1 GB), all under `outputs/dataset/`:

| Directory | Objects | Size |
|---|---|---|
| `branches/j41a_jepa_k6.refresh_checkpoints/` | ~1,040 | 17.9 GB |
| `runs/p41a/` (mostly `jepa/`) | ~330 | ~35 MB |
| `branches/j41a_jepa_k6.brancher.pt.trainer/` | ~260 | ~130 MB |

The 1,040 objects under `refresh_checkpoints/` were:
- **Refresh state:** prototypes were refreshed every 5 epochs, at epochs 16, 21, …, 181 (34
  refreshes). Each refresh wrote:
  - `refresh/epoch_N/{pre_refresh,post_refresh}/`: about 23 files (npy, npz, json), about 75 MB;
  - `jepa.pre_refresh_epoch_N.ckpt` and `jepa.post_refresh_epoch_N.ckpt`: about 137 MB and
    158 MB.
- **Resume checkpoints:** 172 `jepa.resume_epoch_*.ckpt`, about 54 MB each.
- **Freeze candidates:** 9 `jepa.freeze_candidate_epoch_*.ckpt`.
- **Final state:** `jepa.latest.ckpt`, `jepa.resume.latest.ckpt`, `jepa.best_stable.ckpt`,
  `jepa.best_diagnostic.ckpt`, `jepa.post_refresh_baseline_epoch_0181.ckpt`,
  `jepa.taxonomy_selected_epoch_0181.ckpt` and `jepa.stationary_target_catchup_epoch_0182…0187.ckpt`.

## Requested layout

Publish these archives (plain tar; compression is optional, since checkpoints barely compress):

| Archive | Contents | Approx. size |
|---|---|---|
| `…refresh_checkpoints/window_<first>-<last>.tar`, one per refresh window | For the refresh at epoch `first`: `refresh/epoch_<first>/**`, `jepa.pre_refresh_epoch_<first>.ckpt` and `jepa.post_refresh_epoch_<first>.ckpt`. For each epoch in the window: `jepa.resume_epoch_<e>.ckpt` and any `jepa.freeze_candidate_epoch_<e>.ckpt` | ~0.6 GB |
| `…refresh_checkpoints/final.tar` (or `final_<last epoch>.tar`) | The final-state checkpoints listed above, including Phase C | ~0.6 GB |
| `runs/<run name>.logs.tar` | The run's logs: per-epoch JSON, metrics, summaries | tens of MB |
| `branches/<label>_jepa_k<k>.brancher.pt.trainer.tar` | The lineage's reports, probes and metrics | ~130 MB |

For this run that's about 38 objects instead of about 1,650.

Members keep their current relative paths, so unpacking every archive in place gives today's tree.

### Rules

1. **Name archives by what they contain.** Use the actual first and last epoch, so an archive name
   never has to hold different content later:
   - **An interrupted run's partial window** is published as e.g. `window_0016-0017.tar`.
   - **A continuation** publishes its own windows from the next epoch on. If it resumed mid-window,
     the first one is partial, e.g. `window_0018-0020.tar`.
   - **Runs that are continued again** each publish their own `final_<epoch>.tar`.

   Published objects stay immutable, as today.
2. **Keep individual the files that are read on their own:**
   - `brancher.pt`, `brancher_summary.json`, `taxonomy.pt`, split manifests and normalizers;
   - `runs/<name>/branch/resolved_jepa_config.json` and `runs/<name>/context_cache_usage.json`,
     which the workbench reads.

   Check whether resuming reads anything under `runs/<name>/`, e.g.
   `jepa/phase_c/latest_resume_checkpoint.json` or `jepa/adaptive_state.json`. If it does, keep
   those files individual too, or restore them from the archive.
3. **Index every archive.** The inventory and provenance list each archive as a file. For each
   member they also record the archive's name, the member's path, size, SHA-256 and byte offset in
   the tar. Then:
   - The workbench lists checkpoints and forkable epochs without downloading anything; its
     `/checkpoints` parser currently reads file names.
   - The trainer finds which archive holds the checkpoint it needs.
4. **Restore only what the job needs.**
   - **Continue** fetches `final*.tar`.
   - **Fork from epoch E** fetches the window archive holding `jepa.resume_epoch_E.ckpt`, plus
     whatever refresh state of that window the fork reads.

   Fetching a whole archive is acceptable. With an uncompressed tar and recorded offsets, a single
   member could later be fetched by byte range. The workbench can add a range option to
   `file-ops read` if that's wanted.
5. **Inheritance.** A child inherits its parent's archives by reference, like any other file. It
   doesn't republish them, and it doesn't add members to them.
6. **Continuation logs.** A continue keeps the run name and today appends to the parent's logs,
   e.g. `runs/p41a/jepa/metrics.jsonl`, republishing them as changed files. With archives, either:
   - each run publishes an archive of only what it wrote; or
   - each run publishes the combined logs under a run-specific archive name, e.g.
     `runs/p41a.logs.<run id 8>.tar`.

   Say which you chose.
7. **Determinism.** Sort the members and normalize their mtimes, owners and modes, so identical
   content gives an identical archive.
8. **Parents in the old layout.** Runs already published file by file must remain parents. One
   example is T41 run `9a21f85c…`: 2,261 objects, JEPA finished, lineage `j41a` frozen at epoch
   181. A continue or fork from such a parent restores its individual files as today and
   publishes its own files in the new layout. Provenance may then mix inherited individual files
   with archives.
9. **Locally (Mac).** Make the same packing available when sealing or exporting a run for import.

## Acceptance

- The run above publishes about 40 objects: window archives, a final archive, a logs archive, a
  reports archive and the individual files from rule 2.
- Continue from the published run downloads only `final*.tar` (plus the base and caches).
- Fork from epoch E downloads only the window archive holding E (plus whatever else it reads), and
  matches today's fork exactly.
- Continue and fork from a parent in the old, file-by-file layout (e.g. run `9a21f85c…`) still
  work.
- Unpacking every archive into place gives the same tree as today's publication, byte for byte.
- No new remote IO paths: everything goes through `--file-ops`.

## Workbench follow-ups once the trainer does this

- **`/checkpoints` and fork planning:** read checkpoint names and epochs from the archive index in
  provenance, not from object listings.
- **Import:** accept archived runs as staged; optionally pack loose directories on commit.
- **Run detail:** show the archives grouped (windows, final, logs, reports) with downloads.
- **Optional:** `file-ops read --range` for fetching single tar members.
