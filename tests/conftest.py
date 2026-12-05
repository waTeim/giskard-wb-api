"""Test harness: a local OIDC signing key, in-memory object storage and a scriptable SkyPilot fake."""

from __future__ import annotations

import asyncio
import hashlib
import io
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from giskard_wb_api.app import build_app
from giskard_wb_api.auth import Authenticator, JwksKeySource
from giskard_wb_api.config import Config, parse_config
from giskard_wb_api.configs.service import ConfigService
from giskard_wb_api.configs.store import ConfigStore
from giskard_wb_api.imports.service import ImportService
from giskard_wb_api.imports.store import ImportStore
from giskard_wb_api.runs.service import RunService
from giskard_wb_api.runs.store import RunStore
from giskard_wb_api.skypilot.client import SkyJob
from giskard_wb_api.storage import DirListing, FileRecord, ListResult, StoredObject

ISSUER = 'https://idp.test/realms/giskard'
AUDIENCE = 'giskard-api'

TEST_CONFIG: dict[str, Any] = {
    'server': {'cors_allowed_origins': ['https://app.example.com'], 'database_path': ':memory:'},
    'oidc': {
        'issuer': ISSUER,
        'audience': [AUDIENCE],
    },
    'minio': {
        'endpoint': 'http://minio.internal:9000',
        'public_endpoint': 'https://minio.example.com',
        'access_key': 'server-access-key',
        'secret_key': 'server-secret-key-value',
    },
    'storage': {
        'allowed_trainer_locations': ['giskard-artifacts/wheels'],
        'allowed_dataset_locations': ['giskard-datasets'],
        'allowed_config_locations': ['giskard-artifacts/configs'],
        'results_location': 'giskard-results/runs',
        'staging_locations': [{'location': 'giskard-staging', 'label': 'Staging (MinIO)'}],
        'bundle_locations': ['giskard-results/bundles'],
    },
    'runs': {'gpus': {'H100': [1, 8], 'A10': [1]}, 'max_runtime_minutes': 600},
}


def merged(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """`base` with `overrides` merged in, section by section."""
    out = dict(base)
    for key, value in overrides.items():
        out[key] = merged(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return out


def make_config(overrides: dict[str, Any] | None = None) -> Config:
    return parse_config(merged(TEST_CONFIG, overrides or {}))


class FakeStorage:
    """In-memory object storage; objects are keyed `<store>:<bucket>/<key>`."""

    def __init__(self) -> None:
        self.objects: dict[str, str] = {}
        self.fail_puts = False
        self.fail_lists = False
        self.fail_copies = False
        self.copies: list[str] = []
        self.hashed: list[str] = []

    def add(self, bucket: str, key: str, body: str = 'x', store: str = 'minio') -> None:
        self.objects[f'{store}:{bucket}/{key}'] = body

    async def object_exists(self, store: str, bucket: str, key: str) -> bool:
        return f'{store}:{bucket}/{key}' in self.objects

    async def prefix_has_objects(self, store: str, bucket: str, prefix: str) -> bool:
        return any(k.startswith(f'{store}:{bucket}/{prefix}') for k in self.objects)

    async def list(self, store: str, bucket: str, prefix: str, max_objects: int) -> ListResult:
        head = f'{store}:{bucket}/'
        objects = [
            StoredObject(k[len(head) :], len(v), datetime.fromtimestamp(0, UTC), 'e')
            for k, v in self.objects.items()
            if k.startswith(head + prefix)
        ]
        return ListResult(objects, False)

    async def list_dir(self, store: str, bucket: str, prefix: str, limit: int, cursor: str | None) -> DirListing:
        if self.fail_lists:
            raise RuntimeError('storage down')
        head = f'{store}:{bucket}/'
        entries: dict[str, StoredObject | None] = {}
        for k in sorted(self.objects):
            if not k.startswith(head + prefix):
                continue
            rest = k[len(head + prefix) :]
            if '/' in rest:
                entries.setdefault(prefix + rest.split('/', 1)[0] + '/', None)
            elif rest:
                entries[prefix + rest] = StoredObject(prefix + rest, len(self.objects[k]), datetime.fromtimestamp(0, UTC))
        names = sorted(entries)
        start = int(cursor or 0)
        page = names[start : start + limit]
        more = start + limit < len(names)
        return DirListing(
            [n for n in page if entries[n] is None],
            [o for n in page if (o := entries[n]) is not None],
            str(start + limit) if more else None,
        )

    async def put_object(self, store: str, bucket: str, key: str, body: str, content_type: str) -> None:
        if self.fail_puts:
            raise RuntimeError('storage down')
        self.objects[f'{store}:{bucket}/{key}'] = body

    async def get_text(self, store: str, bucket: str, key: str, max_bytes: int) -> str | None:
        body = self.objects.get(f'{store}:{bucket}/{key}')
        if body is not None and len(body.encode()) > max_bytes:
            raise ValueError('too large')
        return body

    def presign_get(self, store: str, bucket: str, key: str, ttl_seconds: int) -> str:
        return f'https://{store}.example.com/{bucket}/{key}?X-Amz-Expires={ttl_seconds}&X-Amz-Signature=sig'

    async def head(self, store: str, bucket: str, key: str) -> StoredObject | None:
        body = self.objects.get(f'{store}:{bucket}/{key}')
        return None if body is None else StoredObject(key, len(body.encode()))

    async def hash_object(self, store: str, bucket: str, key: str) -> FileRecord:
        body = self.objects[f'{store}:{bucket}/{key}'].encode()
        self.hashed.append(f'{store}:{bucket}/{key}')
        return FileRecord(len(body), hashlib.sha256(body).hexdigest())

    async def copy_between(self, source, target, sha256=None, progress=None) -> FileRecord:
        if self.fail_copies:
            raise RuntimeError('storage down')
        body = self.objects[f'{source[0]}:{source[1]}/{source[2]}']
        record = FileRecord(len(body.encode()), hashlib.sha256(body.encode()).hexdigest())
        if sha256 and record.sha256 != sha256:
            raise ValueError(f'{source[2]} has SHA-256 {record.sha256}, expected {sha256}')
        self.objects[f'{target[0]}:{target[1]}/{target[2]}'] = body
        self.copies.append(f'{target[0]}:{target[1]}/{target[2]}')
        return record

    async def delete_object(self, store: str, bucket: str, key: str) -> None:
        self.objects.pop(f'{store}:{bucket}/{key}', None)

    def open_read(self, store: str, bucket: str, key: str, first: int | None = None, last: int | None = None):
        body = self.objects[f'{store}:{bucket}/{key}']
        data = body if isinstance(body, bytes) else body.encode()
        return io.BytesIO(data if first is None else data[first : last + 1])

    async def write_object(self, store: str, bucket: str, key: str, produce) -> FileRecord:
        if self.fail_puts:
            raise RuntimeError('storage down')
        out = io.BytesIO()
        await asyncio.to_thread(produce, out)
        data = out.getvalue()
        self.objects[f'{store}:{bucket}/{key}'] = data  # bytes: binary objects keep their bytes
        return FileRecord(len(data), hashlib.sha256(data).hexdigest())


class FakeSky:
    def __init__(self) -> None:
        self.launches: list[tuple[str, dict[str, Any]]] = []
        self.jobs: dict[int, SkyJob] = {}
        self.cancelled: list[int] = []
        self.next_job_id = 100
        self.fail_cancel = False
        self.fail_queue = False
        # When set, wait_for_launch blocks until the event is set.
        self.launch_gate: asyncio.Event | None = None

    async def launch(self, job_name: str, task: dict[str, Any]) -> str:
        self.launches.append((job_name, task))
        return f'req-{len(self.launches)}'

    async def wait_for_launch(self, request_id: str) -> int:
        if self.launch_gate:
            await self.launch_gate.wait()
        job_id = self.next_job_id
        self.next_job_id += 1
        self.jobs[job_id] = SkyJob(job_id, status='PENDING')
        return job_id

    async def get_jobs(self, job_ids: list[int]) -> list[SkyJob]:
        if self.fail_queue:
            raise RuntimeError('API server unreachable')
        return [self.jobs[i] for i in job_ids if i in self.jobs]

    async def find_jobs_by_name(self, job_name: str) -> list[SkyJob]:
        return [j for j in self.jobs.values() if j.job_name == job_name]

    async def cancel(self, job_id: int) -> None:
        if self.fail_cancel:
            raise RuntimeError('controller not reachable')
        self.cancelled.append(job_id)
        if job_id in self.jobs:
            self.jobs[job_id] = replace(self.jobs[job_id], status='CANCELLING')

    async def logs(self, job_id: int, tail_lines: int) -> str:
        return f'logs for {job_id} (tail {tail_lines})\nstep 1 loss=0.5\n'

    def set_status(self, job_id: int, status: str, failure_reason: str | None = None) -> None:
        base = self.jobs.get(job_id, SkyJob(job_id))
        self.jobs[job_id] = replace(
            base, status=status, failure_reason=failure_reason, start_at=1_700_000_000, end_at=1_700_000_600
        )


_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
JWKS = {
    'keys': [
        {**jwt.algorithms.RSAAlgorithm.to_jwk(_KEY.public_key(), as_dict=True), 'kid': 'test-key', 'alg': 'RS256', 'use': 'sig'}
    ]
}


def token(
    sub: str = 'alice',
    issuer: str = ISSUER,
    audience: str = AUDIENCE,
    expires_at: int | None = None,
    extra: dict[str, Any] | None = None,
    typ: str = 'at+jwt',
    wrong_key: bool = False,
) -> str:
    now = int(time.time())
    payload = {
        'scope': 'openid giskard',
        'iss': issuer,
        'aud': audience,
        'sub': sub,
        'iat': now,
        'exp': expires_at if expires_at is not None else now + 300,
        **(extra or {}),
    }
    return jwt.encode(
        payload, _OTHER_KEY if wrong_key else _KEY, algorithm='RS256', headers={'kid': 'test-key', 'typ': typ}
    )


def auth(**opts: Any) -> dict[str, str]:
    return {'authorization': f'Bearer {token(**opts)}'}


@dataclass
class Context:
    client: httpx.AsyncClient
    service: RunService
    store: RunStore
    configs: ConfigStore
    storage: FakeStorage
    sky: FakeSky
    config: Config
    imports: ImportService

    async def close(self) -> None:
        await self.imports.idle()
        await self.service.idle()
        await self.client.aclose()


def make_context(overrides: dict[str, Any] | None = None) -> Context:
    config = make_config(overrides)
    store = RunStore(':memory:')
    storage = FakeStorage()
    sky = FakeSky()
    storage.add('giskard-artifacts', 'wheels/trainer-1.0.0-py3-none-any.whl')
    storage.add('giskard-datasets', 'reviews/train.parquet')
    storage.add('giskard-artifacts', 'configs/base.yaml', 'epochs: 1\n')
    configs = ConfigStore(store.connection)
    service = RunService(config, store, storage, sky, configs)
    imports = ImportService(config, ImportStore(store.connection), storage, service)
    app = build_app(
        config, Authenticator(config.oidc, JwksKeySource(lambda: JWKS)), service, ConfigService(configs), imports
    )
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test')
    return Context(client, service, store, configs, storage, sky, config, imports)


@pytest.fixture
def anyio_backend() -> str:
    return 'asyncio'


@pytest.fixture
async def ctx():
    context = make_context()
    yield context
    await context.close()


def valid_run() -> dict[str, Any]:
    return {
        'name': 'sentiment fine-tune',
        'trainer': {'bucket': 'giskard-artifacts', 'key': 'wheels/trainer-1.0.0-py3-none-any.whl', 'entrypoint': 'trainer.main'},
        'dataset': {'bucket': 'giskard-datasets', 'prefix': 'reviews/'},
        'config': {'format': 'json', 'value': {'epochs': 3, 'lr': 0.0001}},
        'compute': {'gpuType': 'H100', 'gpuCount': 8, 'maxRuntimeMinutes': 120},
    }
