# Which JEPA checkpoints to keep for PC history

**Keep the selected `.brancher.pt` and one numbered `jepa.resume_epoch_NNNN.ckpt` between successive prototype refreshes.** This is a space-efficient default for the prototype report’s **Measured directions and automatic replacement analysis** page. It lets you ask which realized-future principal component (PC) tracked a physical outcome, such as signed return or volatility, and whether that association moved to another PC during training.

## Choose the epochs

Start after the first successful prototype refresh. Use the run’s recorded refresh epochs to choose an ordinary completed epoch in each interval while the future encoder is still learning. Choosing roughly the same point each time, such as the last ordinary epoch before the next refresh, makes the samples easier to interpret. Uneven spacing works too. For example, if refreshes were at 30, 35, 40 and 45, you could keep the following files under `branches/<stem>.refresh_checkpoints/`.

```text
jepa.resume_epoch_0033.ckpt
jepa.resume_epoch_0038.ckpt
jepa.resume_epoch_0041.ckpt
```

With those three historical states, the report compares **33 → 38** and **38 → 41**. It fits PCA on the same training rows at each checkpoint, matches axes using their scores on those rows, and evaluates the matches and physical associations on the same validation rows. The selected brancher gets its own measurements. Keep at least two distinct, compatible historical states with fitted prototypes and saved assignments for an epoch-to-epoch comparison. [Checkpoint discovery](../train/jepa_spectral_analysis.py) · [PC matching](../train/jepa_prototype_direction_history.py) · [History collector](../train/jepa_prototype_change_history.py)

If PC2 tracks signed return at 33 and PC3 tracks it at 38, the observations bracket the change within five epochs. A temporary switch and reversal inside that interval can go undetected. In the 40a report, signed 600-second return was associated with PC3 for part of training and later returned to PC2. [Measured 40a history](prototype_change_history_results.md#what-replaced-the-pc2-association)

## When an extra checkpoint earns its space

| Question | What to keep |
| --- | --- |
| When did a PC association change? | Add numbered resume checkpoints inside the interval of interest. Keep each epoch there if you need epoch-level timing. |
| Did reclustering change the prototype assignments? | Keep `jepa.pre_refresh_epoch_NNNN.ckpt` and `jepa.post_refresh_epoch_NNNN.ckpt` at that refresh. They expose the before/after states at the same optimizer step. An epoch-numbered resume file can contain the pre-refresh state. |
| Did the context predictor get better after freeze? | Keep a state at the freeze and selected later epochs. With the future encoder and input rows fixed, the realized-future PCs stay fixed, while the context predictor can still improve at tracking them. |
| Do I only want to revisit an existing result? | Keep the complete generated report directory, including its figures and data exports. Open `prototype_change_history/directions.html` inside it. Viewing the saved PC history requires zero checkpoints. |

## Regenerate the sampled history

Use a reporting directory with the matching prepared dataset, source timeline and `context_cache/`, including the versioned future-target cache for the named feature associations. Restore `branches/<stem>.brancher.pt` and place the chosen checkpoints in its sibling `branches/<stem>.refresh_checkpoints/` directory. The report discovers all `*.ckpt` files there, so staging only the intended files gives a reproducible sample. The normal report build creates the fixed-row spectral captures used by the PC history. For dataset layout, report sidecars and archive extraction, see the [prototype report restore guide](jepa_prototype_report_restore.md).

Set `dest` to the prepared directory and `stem` to the brancher filename without `.brancher.pt`. Run the following from the repository root.

```sh
python -m train.prototype_report "$dest" \
  --brancher "branches/$stem.brancher.pt" \
  --output "runs/prototype_report/$stem-pc-history" \
  --no-include-cvae
```

## Estimate the storage

One documented run used about **54 MB per numbered resume checkpoint**. At that size, sampling one epoch from each of 20 five-epoch intervals takes about **1.08 GB**, versus **5.4 GB** for all 100 numbered checkpoints. That is an 80% saving on those local checkpoint files. Budget separately for the shared dataset, cache, brancher, generated report and spectral captures. Use the member sizes in your own run’s inventory for an exact estimate. [Recorded checkpoint sizes](trainer_archived_publication.md)

For an R2-style archive, `archiveMembers` identifies the window tar containing each selected file. A whole-object read still transfers the complete tar. Extracting one member per window saves local disk and report computation. The published windows retain their original size, so you can restore additional epochs if an interval later deserves closer examination. A training restart has separate requirements, including any Phase C candidates referenced by its resume checkpoint. [Archive layout and continuation](lambda_workspace.md#checkpoint-report-and-log-archives)
