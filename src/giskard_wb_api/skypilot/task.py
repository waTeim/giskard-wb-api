"""Builds the SkyPilot managed-job task for a run.

The setup/run scripts below are constants. Every run-specific value reaches
the remote job only as an environment variable (always referenced quoted), so
client input can never become shell syntax. Storage credentials are passed as
SkyPilot `secrets`, which SkyPilot redacts from its own displays.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..config import Config
from ..runs.model import ObjectRef, Run


@dataclass(frozen=True)
class RunPaths:
    outputs_prefix: str
    control_prefix: str
    inputs_prefix: str
    stop_marker_key: str


def run_paths(results_prefix: str, run_id: str) -> RunPaths:
    """Paths of a run whose results location has the given prefix."""
    return _paths(f'{results_prefix}{run_id}/')


def paths_of(run: Run) -> RunPaths:
    """Paths of an existing run, from the outputs prefix recorded on it."""
    return _paths(run['results']['prefix'].removesuffix('outputs/'))


def _paths(base: str) -> RunPaths:
    return RunPaths(
        outputs_prefix=f'{base}outputs/',
        control_prefix=f'{base}control/',
        inputs_prefix=f'{base}inputs/',
        stop_marker_key=f'{base}control/STOP',
    )


def job_name(config: Config, run_id: str) -> str:
    return f'{config.sky.job_name_prefix}-{run_id}'


# boto3 helper used on the remote node: `s3.py <op> <store> <bucket> <args...>`.
# Each store's endpoint, region, addressing style, optional bandwidth cap and keys
# come from GISKARD_S3_<STORE>_* environment variables (the keys as SkyPilot
# secrets). Transfers go through one transfer manager per call, so concurrent
# object transfers share the bandwidth cap; each transfer reports its throughput.
S3_HELPER = r'''
import os, sys, time, boto3
from botocore.config import Config
from boto3.s3.transfer import TransferConfig, create_transfer_manager
op, store, bucket, *args = sys.argv[1:]
env = lambda name, default=None: os.environ.get("GISKARD_S3_" + store.upper() + "_" + name, default)
s3 = boto3.client("s3", endpoint_url=env("ENDPOINT"), region_name=env("REGION", "us-east-1"),
                  aws_access_key_id=env("ACCESS_KEY"), aws_secret_access_key=env("SECRET_KEY"),
                  config=Config(s3={"addressing_style": env("ADDRESSING", "path")},
                                retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=32,
                                request_checksum_calculation="when_required",
                                response_checksum_validation="when_required"))
max_bps = int(env("MAX_BYTES_PER_SECOND", "0")) or None
def manager():
    return create_transfer_manager(s3, TransferConfig(max_concurrency=16, max_bandwidth=max_bps,
                                                      preferred_transfer_client="classic"))
def report(verb, count, size, started):
    secs = max(time.time() - started, 0.001)
    cap = f", capped at {max_bps * 8 / 1e6:.0f} Mbit/s" if max_bps else ""
    print(f"[giskard] {verb} {count} objects, {size / 1e6:.1f} MB in {secs:.1f} s "
          f"({size * 8 / secs / 1e6:.0f} Mbit/s{cap}) [{store}:{bucket}]", flush=True)
def transfer(verb, jobs):
    started, size = time.time(), sum(j[-1] for j in jobs)
    tm = manager()
    try:
        futures = [(tm.download(bucket, a, b) if verb == "downloaded" else tm.upload(a, bucket, b)) for a, b, _ in jobs]
        for f in futures:
            f.result()
    finally:
        tm.shutdown()
    report(verb, len(jobs), size, started)
if op == "exists":
    try:
        s3.head_object(Bucket=bucket, Key=args[0]); sys.exit(0)
    except s3.exceptions.ClientError:
        sys.exit(1)
elif op == "get":
    key, dest = args
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    transfer("downloaded", [(key, dest, s3.head_object(Bucket=bucket, Key=key)["ContentLength"])])
elif op == "get-prefix":
    prefix, dest = args
    jobs = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix):]
            if not rel or rel.endswith("/") or ".." in rel.split("/"):
                continue
            path = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            jobs.append((obj["Key"], path, obj["Size"]))
    transfer("downloaded", jobs)
elif op == "put-dir":
    src, prefix = args
    jobs = []
    for root, _, files in os.walk(src):
        for name in files:
            path = os.path.join(root, name)
            jobs.append((path, prefix + os.path.relpath(path, src).replace(os.sep, "/"), os.path.getsize(path)))
    transfer("uploaded", jobs)
elif op == "put-text":
    s3.put_object(Bucket=bucket, Key=args[0], Body=args[1].encode())
else:
    sys.exit(f"unknown op {op}")
'''

SETUP_SCRIPT = (
    r'''set -euo pipefail
G=~/giskard
mkdir -p "$G/wheel"
# Tools venv (system Python) for the storage helper and for reading the wheel's metadata.
if [ ! -x "$G/tools/bin/python" ]; then
  python3 -m venv "$G/tools" || {
    sudo apt-get update -q && sudo apt-get install -y -q python3-venv
    python3 -m venv "$G/tools"
  }
fi
"$G/tools/bin/pip" install -q --upgrade pip 'boto3>=1.36' packaging
cat > "$G/s3.py" <<'GISKARD_S3_HELPER'
'''
    + S3_HELPER.strip()
    + r'''
GISKARD_S3_HELPER
WHEEL="$G/wheel/$(basename -- "$GISKARD_TRAINER_KEY")"
rm -f "$G"/wheel/*.whl
"$G/tools/bin/python" "$G/s3.py" get "$GISKARD_TRAINER_STORE" "$GISKARD_TRAINER_BUCKET" "$GISKARD_TRAINER_KEY" "$WHEEL"

# Trainer venv. If the system Python satisfies the wheel's Requires-Python, use it with
# --system-site-packages (the Lambda stack's PyTorch stays visible). Otherwise use a
# uv-managed Python that does (3.12, else 3.11 or 3.13, else the newest allowed); pip then
# installs PyTorch from PyPI.
PY=$("$G/tools/bin/python" - "$WHEEL" <<'GISKARD_PICK_PYTHON'
import platform, sys, zipfile
from packaging.specifiers import SpecifierSet
with zipfile.ZipFile(sys.argv[1]) as whl:
    meta = next(n for n in whl.namelist() if n.endswith('.dist-info/METADATA'))
    text = whl.read(meta).decode('utf-8', 'replace')
req = next((l.split(':', 1)[1].strip() for l in text.splitlines() if l.startswith('Requires-Python:')), '')
spec = SpecifierSet(req)
if not req or spec.contains(platform.python_version()):
    print('system')
else:
    print(next((v for v in ('3.12', '3.11', '3.13') if spec.contains(v + '.0')), req))
GISKARD_PICK_PYTHON
)
rm -rf "$G/venv"
"$G/tools/bin/pip" install -q 'uv>=0.8,<1'
export UV_PYTHON_INSTALL_DIR="$G/python" UV_CACHE_DIR="$G/uv-cache"
if [ "$PY" = system ]; then
  echo "[giskard] trainer venv: system Python $(python3 -V 2>&1 | cut -d' ' -f2) with system site packages"
  python3 -m venv --system-site-packages "$G/venv"
else
  echo "[giskard] trainer venv: system Python $(python3 -V 2>&1 | cut -d' ' -f2) does not satisfy the wheel; using uv-managed Python $PY"
  "$G/tools/bin/uv" venv -q --seed --python "$PY" "$G/venv"
fi
# Install with uv in both cases, so that any PyTorch it installs (the wheel's dependency, or a
# skypilot.trainer_requirements pin) comes from the index matching the node's NVIDIA driver.
# PyPI's default build may need a newer driver than the image has, and then can't use the GPU.
# skypilot.torch_backend overrides the choice.
INSTALL=("$G/tools/bin/uv" pip install -q --python "$G/venv/bin/python" --torch-backend "${GISKARD_TORCH_BACKEND:-auto}")
# Deployment-wide pins (skypilot.trainer_requirements, ';'-separated), e.g. torch==2.13.0, so that
# every node gets the same software whatever its driver.
EXTRA=()
[ -n "${GISKARD_TRAINER_REQUIREMENTS:-}" ] && IFS=';' read -ra EXTRA <<<"$GISKARD_TRAINER_REQUIREMENTS"
[ ${#EXTRA[@]} -gt 0 ] && echo "[giskard] pinned requirements: ${EXTRA[*]}"
"${INSTALL[@]}" 'boto3>=1.36' "$WHEEL" "${EXTRA[@]}"
# Record what can change numerical results (and so the trainer's cache keys) between nodes.
"$G/venv/bin/python" - <<'GISKARD_ENV' || true
import os, platform
from importlib.metadata import PackageNotFoundError, version
def v(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return '-'
cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), platform.processor()) if os.path.exists('/proc/cpuinfo') else platform.processor()
print(f'[giskard] env: python {platform.python_version()} numpy {v("numpy")} torch {v("torch")} h5py {v("h5py")}; CPU {cpu} x{os.cpu_count()}')
GISKARD_ENV

# On a GPU node, fail now if PyTorch is installed but cannot use the GPU, rather than train on CPU.
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
  echo "[giskard] GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -n 1)"
  if "$G/venv/bin/python" -c 'import torch' 2>/dev/null; then
    "$G/venv/bin/python" - <<'GISKARD_CHECK_CUDA' || exit 1
import sys, torch
ok = torch.cuda.is_available()
print(f'[giskard] PyTorch {torch.__version__} (built for CUDA {torch.version.cuda}): GPU usable: {ok}')
if not ok:
    print('[giskard] PyTorch cannot use the GPU (driver too old for this build?); failing setup instead of training on CPU')
sys.exit(0 if ok else 1)
GISKARD_CHECK_CUDA
  fi
fi
'''
)

RUN_SCRIPT = r'''set -uo pipefail
export PATH="$HOME/giskard/venv/bin:$PATH" VIRTUAL_ENV="$HOME/giskard/venv"
S3=~/giskard/s3.py
W=~/giskard/work
rm -rf "$W" && mkdir -p "$W/data" "$W/output"
export GISKARD_DATASET_DIR="$W/data" GISKARD_OUTPUT_DIR="$W/output"

stop_requested() { python "$S3" exists "$GISKARD_RESULTS_STORE" "$GISKARD_RESULTS_BUCKET" "$GISKARD_STOP_KEY"; }

if stop_requested; then
  echo "[giskard] stop requested before training started; exiting"
  exit 0
fi

echo "[giskard] downloading dataset"
if [ "$GISKARD_DATASET_KIND" = "prefix" ]; then
  python "$S3" get-prefix "$GISKARD_DATASET_STORE" "$GISKARD_DATASET_BUCKET" "$GISKARD_DATASET_PATH" "$W/data" || exit 1
else
  python "$S3" get "$GISKARD_DATASET_STORE" "$GISKARD_DATASET_BUCKET" "$GISKARD_DATASET_PATH" "$W/data/$(basename -- "$GISKARD_DATASET_PATH")" || exit 1
fi
mkdir -p "$W/configs"
# Assets GISKARD_ASSET_1_* .. GISKARD_ASSET_<COUNT>_*: files the configs refer to, kept under
# their own names next to the configs (so relative paths in a config resolve).
if [ "${GISKARD_ASSET_COUNT:-0}" -gt 0 ]; then
  echo "[giskard] downloading $GISKARD_ASSET_COUNT asset file(s)"
  for i in $(seq 1 "$GISKARD_ASSET_COUNT"); do
    s="GISKARD_ASSET_${i}_STORE" b="GISKARD_ASSET_${i}_BUCKET" k="GISKARD_ASSET_${i}_KEY" f="GISKARD_ASSET_${i}_FILE"
    python "$S3" get "${!s}" "${!b}" "${!k}" "$W/configs/${!f}" || exit 1
  done
fi
# Configs GISKARD_CONFIG_1_* .. GISKARD_CONFIG_<COUNT>_*, passed in order as repeated --config.
echo "[giskard] downloading $GISKARD_CONFIG_COUNT config file(s)"
CONFIG_ARGS=()
for i in $(seq 1 "$GISKARD_CONFIG_COUNT"); do
  s="GISKARD_CONFIG_${i}_STORE" b="GISKARD_CONFIG_${i}_BUCKET" k="GISKARD_CONFIG_${i}_KEY" f="GISKARD_CONFIG_${i}_FILE"
  python "$S3" get "${!s}" "${!b}" "${!k}" "$W/configs/${!f}" || exit 1
  CONFIG_ARGS+=(--config "$W/configs/${!f}")
done
if [ "$GISKARD_CONFIG_COUNT" = 1 ]; then export GISKARD_CONFIG_PATH="$W/configs/$GISKARD_CONFIG_1_FILE"; fi

echo "[giskard] starting trainer: python -m $GISKARD_ENTRYPOINT ${CONFIG_ARGS[*]}"
python -m "$GISKARD_ENTRYPOINT" --dataset "$GISKARD_DATASET_DIR" "${CONFIG_ARGS[@]}" --output "$GISKARD_OUTPUT_DIR" &
PID=$!
START=$SECONDS
STOPPED=0
LIMIT=0
KILLER=""
# Watch for a stop request or the runtime limit; either sends SIGTERM, then
# SIGKILL after the grace period.
while kill -0 "$PID" 2>/dev/null; do
  sleep 15
  [ -n "$KILLER" ] && continue
  if [ $((SECONDS - START)) -ge "$GISKARD_MAX_RUNTIME_SECONDS" ]; then
    echo "[giskard] runtime limit reached; sending SIGTERM to trainer (grace $GISKARD_STOP_GRACE_SECONDS s)"
    LIMIT=1
  elif stop_requested; then
    echo "[giskard] stop requested; sending SIGTERM to trainer (grace $GISKARD_STOP_GRACE_SECONDS s)"
    STOPPED=1
  else
    continue
  fi
  kill -TERM "$PID" 2>/dev/null
  ( sleep "$GISKARD_STOP_GRACE_SECONDS"; kill -KILL "$PID" 2>/dev/null ) &
  KILLER=$!
done
wait "$PID"
RC=$?
[ -n "$KILLER" ] && kill "$KILLER" 2>/dev/null
echo "[giskard] trainer exited with code $RC"

echo "[giskard] uploading outputs"
python "$S3" put-dir "$GISKARD_RESULTS_STORE" "$GISKARD_RESULTS_BUCKET" "$W/output" "$GISKARD_RESULTS_PREFIX"
UPLOAD_RC=$?
python "$S3" put-text "$GISKARD_RESULTS_STORE" "$GISKARD_RESULTS_BUCKET" "$GISKARD_CONTROL_PREFIX"exit.json \
  "{\"exitCode\": $RC, \"stopRequested\": $STOPPED, \"runtimeLimitReached\": $LIMIT, \"uploadExitCode\": $UPLOAD_RC}" || true

if [ "$LIMIT" = 1 ]; then echo "[giskard] training exceeded the runtime limit"; exit 124; fi
if [ "$STOPPED" = 1 ] && { [ "$RC" = 0 ] || [ "$RC" = 143 ]; }; then RC=0; fi
if [ "$RC" != 0 ]; then exit "$RC"; fi
if [ "$UPLOAD_RC" != 0 ]; then echo "[giskard] output upload failed"; exit 1; fi
'''


def _config_file(index: int, key: str) -> str:
    """Local file name of the index-th config: ordered, and keeping the key's base name
    (the trainer reads `.json` as JSON and anything else as YAML)."""
    base = re.sub(r'[^A-Za-z0-9._-]', '_', key.rsplit('/', 1)[-1]) or 'config'
    return f'{index}-{base}'


def build_task(
    config: Config, run: Run, config_objects: list[ObjectRef], assets: list[ObjectRef] = ()  # type: ignore[assignment]
) -> tuple[str, dict[str, Any]]:
    """Returns the job name and the SkyPilot task (YAML-config form).

    `config_objects` are where the job reads its training configs, in the order they
    are applied: uploaded copies of inline config, or the referenced objects. `assets`
    are downloaded next to them under their own base names. Only the stores this run
    uses get their endpoint and (job) credentials passed to the job.
    """
    if not config_objects:
        raise ValueError('a run needs at least one config')
    paths = paths_of(run)
    name = job_name(config, run['id'])
    runtime_minutes = run['compute'].get('maxRuntimeMinutes', config.max_runtime_minutes)
    dataset = run['dataset']
    stores = {
        'TRAINER': run['trainer'].get('store') or config.default_store,
        'DATASET': dataset.get('store') or config.default_store,
        'RESULTS': run['results'].get('store') or config.default_store,
    }
    store_envs: dict[str, str] = {f'GISKARD_{role}_STORE': store_name for role, store_name in stores.items()}
    config_envs: dict[str, str] = {'GISKARD_CONFIG_COUNT': str(len(config_objects))}
    used_stores = set(stores.values())
    for i, obj in enumerate(config_objects, 1):
        store_name = obj.get('store') or config.default_store
        used_stores.add(store_name)
        config_envs |= {
            f'GISKARD_CONFIG_{i}_STORE': store_name,
            f'GISKARD_CONFIG_{i}_BUCKET': obj['bucket'],
            f'GISKARD_CONFIG_{i}_KEY': obj['key'],
            f'GISKARD_CONFIG_{i}_FILE': _config_file(i, obj['key']),
        }
    config_envs['GISKARD_ASSET_COUNT'] = str(len(assets))
    for i, obj in enumerate(assets, 1):
        store_name = obj.get('store') or config.default_store
        used_stores.add(store_name)
        config_envs |= {
            f'GISKARD_ASSET_{i}_STORE': store_name,
            f'GISKARD_ASSET_{i}_BUCKET': obj['bucket'],
            f'GISKARD_ASSET_{i}_KEY': obj['key'],
            f'GISKARD_ASSET_{i}_FILE': obj['key'].rsplit('/', 1)[-1],
        }
    store_secrets: dict[str, str] = {}
    for store_name in sorted(used_stores):
        store = config.store(store_name)
        prefix = f'GISKARD_S3_{store_name.upper()}_'
        store_envs |= {
            f'{prefix}ENDPOINT': store.job_endpoint,
            f'{prefix}REGION': store.region,
            f'{prefix}ADDRESSING': 'path' if store.force_path_style else 'auto',
        }
        if store.job_max_mbps:
            store_envs[f'{prefix}MAX_BYTES_PER_SECOND'] = str(store.job_max_mbps * 1_000_000 // 8)
        store_secrets |= {f'{prefix}ACCESS_KEY': store.job_access_key, f'{prefix}SECRET_KEY': store.job_secret_key}

    resources: dict[str, Any] = {
        'infra': f'{config.sky.infra}/{config.sky.region}' if config.sky.region else config.sky.infra,
        'accelerators': f'{run["compute"]["gpuType"]}:{run["compute"]["gpuCount"]}',
        'disk_size': config.sky.disk_size_gb,
    }
    if config.sky.image_id:
        resources['image_id'] = config.sky.image_id

    return name, {
        'name': name,
        'resources': resources,
        'envs': {
            'GISKARD_RUN_ID': run['id'],
            **store_envs,
            'GISKARD_TRAINER_BUCKET': run['trainer']['bucket'],
            'GISKARD_TRAINER_KEY': run['trainer']['key'],
            'GISKARD_ENTRYPOINT': run['trainer']['entrypoint'],
            'GISKARD_DATASET_BUCKET': dataset['bucket'],
            'GISKARD_DATASET_KIND': 'object' if 'key' in dataset else 'prefix',
            'GISKARD_DATASET_PATH': dataset['key'] if 'key' in dataset else dataset['prefix'],
            **config_envs,
            'GISKARD_RESULTS_BUCKET': run['results']['bucket'],
            'GISKARD_RESULTS_PREFIX': paths.outputs_prefix,
            'GISKARD_CONTROL_PREFIX': paths.control_prefix,
            'GISKARD_STOP_KEY': paths.stop_marker_key,
            'GISKARD_MAX_RUNTIME_SECONDS': str(runtime_minutes * 60),
            'GISKARD_STOP_GRACE_SECONDS': str(config.stop_grace_seconds),
            'GISKARD_TORCH_BACKEND': config.sky.torch_backend,
            'GISKARD_TRAINER_REQUIREMENTS': ';'.join(config.sky.trainer_requirements),
        },
        'secrets': store_secrets,
        'setup': SETUP_SCRIPT,
        'run': RUN_SCRIPT,
    }
