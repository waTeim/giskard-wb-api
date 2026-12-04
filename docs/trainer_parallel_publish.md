# Trainer: publish run files in parallel

For the giskard trainer agent. Observed 2026-12-04 on the first Lambda continuation of T41 p41a
(workbench run `9a21f85c-66c9-4ce9-9db6-0e648de28cd3`, trainer 0.8.1, SkyPilot job 45).

## Symptom

After training, publication took tens of minutes, although bandwidth was fine.

**Large files were fast.** 136–158 MB checkpoints went at 500–880 Mbit/s, about 1.5 s each, and
the first 17 GB took about 8 minutes.

**Small files dominated.** They were published at about 75 a minute (0.19 GB/min), about 0.75 s
each. JEPA writes many small files per epoch:
- `resume_epoch_*.ckpt`;
- refresh `*.npy` files;
- calibration, confusion and geometry JSON;
- metrics.

A 187-epoch run produces well over a thousand of them.

## Cause

`LambdaWorkspace.publish` (`train/lambda_workspace.py`) creates objects strictly one after another:

```python
for name, item in inventory["files"].items():
    ...
    upload("outputs/dataset/" + name, path, item)      # → Store.put_file → file-ops create
...
for path in workspace._files(self.output):
    ...
    upload(..., path, item)
```

Each `put_file` is one call of the external `file-ops create`. That call does three things:
1. Checks the source's size and SHA-256.
2. Makes about two round trips to the store: HEAD, then a conditional PUT.
3. Replies.

The workbench has cut its own fixed cost per call, as of workbench 0.5.3. Each call still has to
wait for the round trips to R2, so running the calls serially limits the throughput.

## Requested change

Run the independent creates concurrently, e.g. a `ThreadPoolExecutor` with about 16 workers. Each
worker runs `put_file` (one `file-ops` subprocess) for one file.

What must stay as it is:
- **Each create is independent and immutable.** Its key, expected size and SHA-256 are known up
  front, and `create` never overwrites. Order doesn't matter, and a retry after a partial
  publication still converges.
- **Provenance is assembled after all uploads finish.** That covers `provenance["files"]`, the
  counts, `lineages` and `cacheConflicts`. Fill them from the results, in inventory order, so the
  output is deterministic.
- **Publication markers stay last and sequential, after every create succeeded:**
  `outputs/dataset/trainer-artifacts.json`, `outputs/provenance.json` and `control/exit.json`. If
  any create fails or reports `conflict`, raise as today, without writing the markers.
- **Cache publication can stay sequential or be parallel.** That covers `_put_cache` and
  `publish_completed_cache`. Any `conflict` must still preserve the run copy, as today.
- **Make the concurrency configurable**, e.g. `--publish-workers N` (default 16, and `1` for
  today's behaviour).

The same applies to staging inputs in `prepare`, if it fetches several small files in sequence.
Downloads of large files are already parallel inside `file-ops read`.

## Acceptance

- With `--publish-workers 1`, publication is byte-for-byte identical to today: the same objects,
  and `provenance.json` with the same content.
- With N > 1:
  - the same objects and an identical `provenance.json`;
  - a forced failure of one create (e.g. a conflicting existing object) aborts before any marker
    is written;
  - re-running `publish` afterwards completes.
- No new remote IO paths: all IO still goes through the `--file-ops` executable.
