# Trainer 0.8.0: workspace verification rejects bases built with signed trade imbalance

For the giskard trainer agent. Found 2026-12-03 when a T41 run was continued on Lambda (workbench
run `4391952a-04d5-459f-92d2-e7b05ef4b77f`, SkyPilot job 43).

## Symptom

`giskard_trainer` fails in `prepare`, before training starts:

```
File "train/lambda_workspace.py", line 336, in prepare
    workspace.verify(stage, manifest)
File "train/artifact_workspace.py", line 318, in verify
    if _check_layout(root, excluded, stage_b_recipes=recipes) != expected["dataset_fingerprint"]:
File "train/artifact_workspace.py", line 145, in check_cache_file
    _check_cache(path, fingerprint, require)
File "train/artifact_workspace.py", line 117, in _check_cache
    require(path.with_name(f"{prefix}.{manifest[key]}.h5"))
ValueError: requires missing or incomplete …/dataset/context_cache/stage_b_v8.4a5b9de1d64269b6bf3bf13c2395762ec716189012753daf188afc99097fe72b.h5
```

## The data is consistent

The T41 base (`r2:giskard-datasets/t41-e71f442c/`, dataset fingerprint `a86c4942…`) was built in a
single local run (p41a, trainer 0.8.0, mps). Its `context_cache_usage.json` lists every cache below
under `built`:

| File | Manifest facts |
|---|---|
| `stage_b_v8.4f5502fe….h5` | `trade_imbalance: maker_side_executed_volume_v1` |
| `v8b_targets.38292d2a….h5` | |
| `v9_targets.7bf21a53….h5` | `base_context: 4a5b9de1…`, `base_targets: v8b_targets.38292d2a….h5`. Its only external link is `row_ids` → `v8b_targets.38292d2a….h5` |
| `stage_b_v9.649e6f82….h5` | `base_stage_a_hash` and `base_stage_b_hash`, but no `base_context` |

No `stage_b_v8.4a5b9de1….h5` was ever produced, and none is needed.

## Cause

The producer and the verifier read `base_context` differently.

**Producer: `giskard_features/v6_context.py`, around lines 806–822.** With
`signed_trade_imbalance`, it deliberately keeps the targets' identity unchanged:

```python
# Targets use only origin geometry and the split. Preserve their cache
# identity while giving the widened temporal tensor its own identity.
target_base_hash = stable_hash(manifest)          # identity BEFORE widening → 4a5b9de1…
...
base_cache = dict(base_cache, ..., target_base_context_hash=target_base_hash)
manifest.update(trade_imbalance=..., ...)
identity = stable_hash(manifest)                  # identity AFTER widening → 4f5502fe…
path = .../f"stage_b_v8.{identity}.h5"
```

**Producer: `giskard_features/v9_future.py`, `prepare_cache`, around line 640.** It records the
pre-widening identity:

```python
base_context=base_context.get("target_base_context_hash", base_context["stage_b_hash"]),
```

**Verifier: `train/artifact_workspace.py`, `_check_cache`, around line 114.** It treats
`base_context` as a file name:

```python
for key, prefix in (("stage_a_hash", "stage_a"), ("base_stage_a_hash", "stage_a"),
                    ("base_stage_b_hash", "stage_b"), ("base_context", "stage_b_v8")):
    if key in manifest:
        require(path.with_name(f"{prefix}.{manifest[key]}.h5"))
```

So any base built with signed trade imbalance fails `verify` and `seal`. Without signed trade
imbalance, `target_base_context_hash` is absent and `base_context` equals the v8 file identity, so
the problem doesn't show.

## Requested fix

Stop requiring a file for `base_context` in `_check_cache`. It's a logical identity, not a
dependency. The real dependencies are already checked:
- `v9_targets`: `base_targets` (required) and its external links (`_check_links`).
- `stage_b_v9`: `base_stage_a_hash` and `base_stage_b_hash`.

```python
for key, prefix in (("stage_a_hash", "stage_a"), ("base_stage_a_hash", "stage_a"),
                    ("base_stage_b_hash", "stage_b")):
```

If a check for `base_context` is wanted, record the pre-widening identity on the v8 cache in a way
that does **not** change its identity: an HDF5 attribute outside `manifest`, not a manifest key.
Then accept a `stage_b_v8.*.h5` whose attribute or file identity matches. This must not change any
cache's file name: the T41 base in R2 has to stay valid as published.

## Acceptance

- `verify` passes on the T41 base layout above (`stage_b_v8.4f5502fe…`, `v8b_targets.38292d2a…`,
  `v9_targets.7bf21a53…` with `base_context: 4a5b9de1…`), and `seal` on the same directory succeeds.
- No cache identities or file names change, so existing bases and caches stay valid.
- `verify` still fails when `v9_targets`' `base_targets` file or a linked file is missing.
- Released as a new wheel (e.g. 0.8.1) in `giskard-artifacts/wheels/giskard-trainer/`. The workbench
  needs no change.

## Open question

`artifact_workspace seal` runs the same `_check_layout`, so sealing the T41 export with 0.8.0 should
have failed in the same way. Which trainer build sealed `export/t41`? If seal took a different path,
seal and verify disagree, and that is a second bug.

## Constraint

The trainer does no remote IO. This is a local verification fix only.
