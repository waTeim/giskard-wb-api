# Trainer 0.9.0: `taxonomy_reload` fails on a 1.9e-5 float difference

For the giskard trainer agent.

## What happened

Workbench run `191a0e21-13c7-4ed2-a01f-59407107e0d4` (SkyPilot job 46, A10, trainer 0.9.0) forked T41
run `9a21f85c…` at epoch 180, with label `j41a_plus150`. It trained JEPA to epoch 348:
- the prototypes froze at epoch 341 (`threshold_met`);
- Phase C stopped at epoch 348, and selected epoch 343.

It then published normally: 55 objects, 26.4 GB, in archives. After publishing, it exited 1:

```
Artifact reload verification:
  stop_epoch=348 selected_epoch=343 exported_state_role=exported_artifact_state
  state_dict_match=True context_embedding_max_abs_diff=0 predictor_output_max_abs_diff=0
  assignment_agreement=1.000000 metric_diff_top1=0 status=FAIL
  taxonomy_lineage_status=pass selected_refresh_epoch=341 freeze_trigger_epoch=341
RuntimeError: JEPA artifact verification failed: ['taxonomy_reload']
```

The published `branches/j41a_plus150_jepa_k6.brancher.pt.verification.json` shows:

```json
"tensor_tolerance": 1e-05,
"taxonomy_reload": {
  "future_embedding_max_abs_diff": 1.9073486328125e-05,
  "prototype_max_abs_diff": 0.0,
  "state_dict_match": true,
  "status": "fail",
  "taxonomy_lineage_stable": true
}
```

Every other check passes exactly:
- the state dicts;
- the context embeddings, predictor outputs and probabilities, all at 0 difference;
- assignment agreement, at 1.0;
- the metrics;
- the row hash;
- the taxonomy lineage hashes;
- both Phase C selections.

## Diagnosis

The only failure is the re-encoded future embeddings, which differ by 1.9e-5 (1.25 × 2⁻¹⁶), just
over the absolute tolerance of 1e-5. The weights and prototypes are identical, so this is float32
non-determinism in the CUDA re-encode, from kernel selection or batch composition. It is not a
defect in the artifact. An absolute 1e-5 is tighter than float32 reproducibility on a GPU for
embeddings of this magnitude.

The parent run published by 0.8.x on the same A10 type passed. The margin is simply thin.

## Requested

1. **Make the `taxonomy_reload` embedding check tolerant of float32 GPU noise.** For example:
   - a relative-plus-absolute tolerance (`atol=1e-4` or `rtol=1e-5`, as `torch.allclose`);
   - or decide pass or fail on what matters (prototype equality, `state_dict_match` and
     assignment agreement), and only report the embedding difference.

   Keep the strict checks where they are exact today.
   This run will be redone with an ordinary Continue of a few epochs on the fixed trainer. No
   special repair path is needed.
2. **Record the lineage even when verification fails.** The provenance `lineages` is `[]` for this
   run, and there is no `brancher_summary.json`, so the workbench shows no lineage. Recording it
   with a `verification: fail` status would be more useful.

## Minor

The verification record's `taxonomy_lineage.artifact_export_epoch` is 471, the configured maximum,
while the run stopped at 348. Check that this field means what it should.
