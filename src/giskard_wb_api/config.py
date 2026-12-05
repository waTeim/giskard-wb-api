"""Server configuration, read once at startup from a YAML file (see config.yaml.example).

The file is passed with `giskard-wb-api --config PATH`; in Kubernetes it is a
mounted ConfigMap. Credentials can be given inline (convenient for local
development) or, preferably, as files in `secrets_dir` (a mounted Secret), one
file per credential named by its dotted config key, e.g. `minio.secret_key` or
`stores.r2.secret_key`. Environment variables are not consulted.

Object storage is a set of named S3-compatible stores. The `minio:` section
defines a store named `minio`; `stores:` defines any others (e.g. Cloudflare R2).
Locations are written `[store:]bucket[/prefix]`; without a store they refer to
the default store.

GPUs, stores and locations may carry a display `label` (and locations a
`description`) so the UI can offer them by name; `GET /api/options` serves them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, ValidationError

DEFAULT_CONFIG_PATH = '/etc/giskard-wb-api/config.yaml'


@dataclass(frozen=True)
class StorageLocation:
    bucket: str
    # Key prefix, either '' (whole bucket) or ending in '/'.
    prefix: str
    # Name of the store holding the bucket; '' until resolved to the default store.
    store: str = ''
    # Display name and help text for the UI; not part of the location's identity.
    label: str = field(default='', compare=False)
    description: str = field(default='', compare=False)

    @property
    def id(self) -> str:
        """Canonical `store:bucket/prefix`, unique among a kind's locations."""
        return f'{self.store}:{self.bucket}/{self.prefix}'


@dataclass(frozen=True)
class GpuOption:
    type: str
    counts: tuple[int, ...]
    label: str = field(default='', compare=False)


@dataclass(frozen=True)
class OidcConfig:
    issuer: str
    audience: tuple[str, ...]
    # Explicit JWKS URI; when unset it is discovered from the issuer metadata.
    jwks_uri: str | None
    algorithms: tuple[str, ...]
    clock_tolerance_seconds: int
    # Scope every caller must hold, if set.
    required_scope: str | None
    # Require the RFC 9068 `at+jwt` token type header.
    require_at_jwt_type: bool


@dataclass(frozen=True)
class StoreConfig:
    """One S3-compatible object store (MinIO, Cloudflare R2, ...)."""

    name: str
    endpoint: str
    # Endpoint used in presigned URLs handed to browsers.
    public_endpoint: str
    # Endpoint the remote training job uses (must be reachable from Lambda.ai).
    job_endpoint: str
    region: str
    access_key: str
    secret_key: str
    # Credentials injected into the remote job as SkyPilot secrets.
    job_access_key: str
    job_secret_key: str
    force_path_style: bool
    # Bandwidth cap for the training job's transfers with this store, if any.
    job_max_mbps: int | None = None
    # Display name for the UI.
    label: str = ''


# Former name, from when MinIO was the only store.
MinioConfig = StoreConfig


@dataclass(frozen=True)
class SkyConfig:
    # SkyPilot API server; when unset the SDK starts a local one (development only).
    api_server_endpoint: str | None
    # Needed only when the API server enforces authentication.
    service_account_token: str | None
    infra: str
    region: str | None
    disk_size_gb: int
    image_id: str | None
    # Limit for a single SkyPilot SDK call.
    request_timeout_seconds: int
    # Limit for a launch request to produce a managed job ID.
    launch_timeout_seconds: int
    # Size of the thread pool that runs the (blocking) SkyPilot SDK.
    threads: int
    job_name_prefix: str
    # Extra pip requirements installed with every trainer wheel (e.g. 'torch==2.13.0').
    trainer_requirements: tuple[str, ...] = ()
    # uv --torch-backend for the trainer venv: 'auto' (from the node's driver) or e.g. 'cu129'.
    torch_backend: str = 'auto'


@dataclass(frozen=True)
class Config:
    host: str
    port: int
    log_level: str
    database_path: str
    cors_origins: tuple[str, ...]
    oidc: OidcConfig
    # Stores by name; `default_store` is used for locations and references without one.
    stores: Mapping[str, StoreConfig]
    default_store: str
    sky: SkyConfig
    allowed_trainer_locations: tuple[StorageLocation, ...]
    allowed_dataset_locations: tuple[StorageLocation, ...]
    allowed_config_locations: tuple[StorageLocation, ...]
    # Where runs may write outputs; the first is the default. `results` is that default.
    results_locations: tuple[StorageLocation, ...]
    presign_ttl_seconds: int
    # Where the server stores model bundles (docs/model_bundles.md); the first is the
    # default, used for automatic bundles. None disables bundles.
    bundle_locations: tuple[StorageLocation, ...]
    # Where imports may be staged from (docs/imports.md); none disables imports.
    staging_locations: tuple[StorageLocation, ...]
    gpus: tuple[GpuOption, ...]
    max_runtime_minutes: int
    stop_grace_seconds: int
    poll_interval_seconds: int
    max_inline_config_bytes: int

    @property
    def results(self) -> StorageLocation:
        """The default results location."""
        return self.results_locations[0]

    def results_location(self, id: str | None) -> StorageLocation | None:
        """The results location with this `id`, or the default for None."""
        if id is None:
            return self.results
        return next((loc for loc in self.results_locations if loc.id == id), None)

    def bundle_location(self, id: str | None) -> StorageLocation | None:
        """The bundle location with this `id`, or the default (None if there are none)."""
        if id is None:
            return self.bundle_locations[0] if self.bundle_locations else None
        return next((loc for loc in self.bundle_locations if loc.id == id), None)

    def store(self, name: str | None = None) -> StoreConfig:
        """The named store, or the default store."""
        return self.stores[name or self.default_store]

    def credentials(self) -> list[str]:
        """Every configured credential, for redaction from logs and errors."""
        values = [self.sky.service_account_token] if self.sky.service_account_token else []
        for s in self.stores.values():
            values += [s.access_key, s.secret_key, s.job_access_key, s.job_secret_key]
        return values


BUCKET_RE = re.compile(r'^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$')


STORE_NAME_RE = re.compile(r'^[a-z][a-z0-9_]{0,31}$')
_STORE_PREFIX_RE = re.compile(r'^([a-z][a-z0-9_]{0,31}):(?!//)')


def parse_location(raw: str) -> StorageLocation:
    """Parses `[store:]bucket[/prefix]` (a leading `s3://` is accepted after the store)."""
    trimmed = raw.strip()
    store = ''
    if m := _STORE_PREFIX_RE.match(trimmed):
        store, trimmed = m.group(1), trimmed[m.end() :]
    trimmed = trimmed.removeprefix('s3://')
    bucket, _, prefix = trimmed.partition('/')
    if not BUCKET_RE.match(bucket):
        raise ValueError(f'Invalid bucket in location "{raw}"')
    if prefix and not prefix.endswith('/'):
        prefix += '/'
    return StorageLocation(bucket, prefix, store)


# The file schema. Sections mirror the YAML layout; unknown keys are rejected so
# that typos fail at startup instead of being silently ignored.


class _Section(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)


def _check_location(raw: str) -> str:
    parse_location(raw)
    return raw


def _check_gpus(gpus: dict[str, Any]) -> dict[str, Any]:
    for gpu, entry in gpus.items():
        counts = entry if isinstance(entry, list) else entry.counts
        if not re.fullmatch(r'[A-Za-z0-9-]+', gpu):
            raise ValueError(f'Invalid GPU type "{gpu}"')
        if not counts or any(c < 1 for c in counts):
            raise ValueError(f'Invalid GPU counts for {gpu}: {counts}')
    return gpus


Text = Annotated[str, Field(min_length=1)]


def _check_requirement(raw: str) -> str:
    # A plain PEP 508 name + version specifier; no URLs, paths, markers or pip options.
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,-]+\])?\s*([<>=!~]=?|===)?[A-Za-z0-9.*+!,<>=~ -]*', raw) \
            or raw.startswith('-'):
        raise ValueError(f'Invalid trainer requirement "{raw}" (expected e.g. "torch==2.13.0")')
    return raw.strip()


Requirement = Annotated[str, AfterValidator(_check_requirement)]
TorchBackend = Annotated[str, Field(pattern=r'^(auto|cpu|cu[0-9]{2,4}|rocm[0-9.]+|xpu)$')]
Location = Annotated[str, AfterValidator(_check_location)]
Label = Annotated[str, Field(min_length=1, max_length=128)]


class _LabeledLocation(_Section):
    location: Location
    label: Label | None = None
    description: Annotated[str, Field(max_length=1000)] | None = None


# A location as a plain string, or {location, label?, description?}.
LocationEntry = Location | _LabeledLocation
Locations = Annotated[list[LocationEntry], Field(min_length=1)]


class _Gpu(_Section):
    counts: list[int]
    label: Label | None = None


class _Server(_Section):
    host: str = '0.0.0.0'
    port: Annotated[int, Field(ge=1, le=65535)] = 8080
    log_level: str = 'info'
    cors_allowed_origins: list[str] = []
    database_path: Text = './data/giskard-wb-api.db'


class _Oidc(_Section):
    issuer: Text
    audience: Annotated[list[Text], Field(min_length=1)]
    jwks_uri: str | None = None
    algorithms: Annotated[list[Text], Field(min_length=1)] = ['RS256', 'PS256', 'ES256']
    clock_tolerance_seconds: NonNegativeInt = 30
    required_scope: str | None = None
    require_at_jwt_type: bool = False


def _check_store_name(name: str) -> str:
    if not STORE_NAME_RE.match(name):
        raise ValueError(f'Invalid store name "{name}": use lowercase letters, digits and _ (max 32)')
    return name


StoreName = Annotated[str, AfterValidator(_check_store_name)]


class _Store(_Section):
    endpoint: Text
    public_endpoint: str | None = None
    job_endpoint: str | None = None
    region: Text = 'us-east-1'
    force_path_style: bool = True
    access_key: Text
    secret_key: Text
    job_access_key: str | None = None
    job_secret_key: str | None = None
    job_max_mbps: PositiveInt | None = None
    label: Label | None = None


class _Storage(_Section):
    allowed_trainer_locations: Locations
    allowed_dataset_locations: Locations
    allowed_config_locations: list[LocationEntry] = []
    # One location, or a list of them that runs choose from (the first is the default).
    results_location: LocationEntry | Annotated[list[LocationEntry], Field(min_length=1)]
    # Where locally built datasets and runs are uploaded before an import moves them into
    # place (see docs/imports.md). Imports are disabled without any.
    staging_locations: list[LocationEntry] = []
    presign_ttl_seconds: NonNegativeInt = 900
    # Where the server stores model bundles (docs/model_bundles.md); the first is the
    # default. Bundles are disabled without any.
    bundle_locations: list[LocationEntry] = []
    default_store: StoreName | None = None


class _Runs(_Section):
    # GPU type -> counts callers may request, e.g. {H100: [1, 8], A10: [1]},
    # or {counts, label}, e.g. {A100-80GB: {counts: [1, 8], label: NVIDIA A100 80 GB}}.
    gpus: Annotated[dict[str, list[int] | _Gpu], Field(min_length=1), AfterValidator(_check_gpus)]
    max_runtime_minutes: NonNegativeInt = 24 * 60
    stop_grace_seconds: NonNegativeInt = 600
    status_poll_interval_seconds: NonNegativeInt = 30
    max_inline_config_bytes: NonNegativeInt = 256 * 1024


class _Skypilot(_Section):
    api_server_endpoint: str | None = None
    service_account_token: str | None = None
    infra: Text = 'lambda'
    region: str | None = None
    disk_size_gb: NonNegativeInt = 256
    image_id: str | None = None
    job_name_prefix: Text = 'giskard'
    request_timeout_seconds: NonNegativeInt = 120
    launch_timeout_seconds: NonNegativeInt = 1800
    threads: PositiveInt = 8
    trainer_requirements: Annotated[list[Requirement], Field(max_length=32)] = []
    torch_backend: TorchBackend = 'auto'


class _ConfigFile(_Section):
    secrets_dir: str | None = None
    server: _Server = _Server()
    oidc: _Oidc
    minio: _Store | None = None
    stores: dict[StoreName, _Store] = {}
    storage: _Storage
    runs: _Runs
    skypilot: _Skypilot = _Skypilot()


STORE_CREDENTIALS = ('access_key', 'secret_key', 'job_access_key', 'job_secret_key')

# Credentials that may be supplied as files in secrets_dir, named by config key.
# Credentials of named stores (`stores.<name>.<credential>`) are matched by STORE_SECRET_RE.
SECRET_KEYS = (*(f'minio.{c}' for c in STORE_CREDENTIALS), 'skypilot.service_account_token')
STORE_SECRET_RE = re.compile(r'^stores\.([a-z][a-z0-9_]{0,31})\.(' + '|'.join(STORE_CREDENTIALS) + r')$')


def _apply_secrets_dir(doc: dict[str, Any], base: Path) -> None:
    raw = doc.get('secrets_dir')
    if not raw:
        return
    secrets_dir = base / str(raw)
    if not secrets_dir.is_dir():
        raise ValueError(f'secrets_dir {secrets_dir} is not a directory')
    found: list[tuple[str, list[str]]] = [(name, name.split('.')) for name in SECRET_KEYS]
    found += [(p.name, p.name.split('.')) for p in sorted(secrets_dir.iterdir()) if STORE_SECRET_RE.match(p.name)]
    for name, parts in found:
        path = secrets_dir / name
        if not path.is_file():
            continue
        values: Any = doc
        for part in parts[:-1]:
            values = values.setdefault(part, {}) if isinstance(values, dict) else None
        if not isinstance(values, dict):
            continue  # reported by validation
        if values.get(parts[-1]) not in (None, ''):
            raise ValueError(f'{name} is set both in the config file and in {path}')
        values[parts[-1]] = path.read_text(encoding='utf-8').strip()


def _empty_to_none(value: Any) -> Any:
    """Treats empty strings as unset, so `key: ""` and an omitted key mean the same."""
    if isinstance(value, dict):
        return {k: v for k, v in ((k, _empty_to_none(v)) for k, v in value.items()) if v is not None}
    return None if value == '' else value


def _format_errors(err: ValidationError) -> str:
    lines = []
    for e in err.errors():
        path = '.'.join(str(p) for p in e['loc'])
        message = e['msg'].removeprefix('Value error, ')
        lines.append(f'  {path}: {message}')
    return 'Invalid configuration:\n' + '\n'.join(lines)


def parse_config(doc: Mapping[str, Any], base_dir: str | Path = '.') -> Config:
    """Builds the configuration from a parsed config file. A relative
    `secrets_dir` is resolved against `base_dir`."""
    data = _empty_to_none(dict(doc))
    _apply_secrets_dir(data, Path(base_dir))
    try:
        f = _ConfigFile.model_validate(data)
    except ValidationError as err:
        raise ValueError(_format_errors(err)) from None

    sections = dict(f.stores)
    if f.minio:
        if 'minio' in sections:
            raise ValueError('Invalid configuration:\n  stores.minio: conflicts with the minio section; use one')
        sections = {'minio': f.minio, **sections}
    if not sections:
        raise ValueError('Invalid configuration:\n  minio: a minio section or at least one entry in stores is required')
    stores = {name: _store(name, s) for name, s in sections.items()}
    default_store = _default_store(f.storage.default_store, stores)

    problems: list[str] = []

    def located(key: str, entry: str | _LabeledLocation) -> StorageLocation:
        raw = entry if isinstance(entry, str) else entry.location
        loc = parse_location(raw)
        if loc.store and loc.store not in stores:
            problems.append(f'  storage.{key}: unknown store "{loc.store}" in "{raw}"')
        label = '' if isinstance(entry, str) else entry.label or ''
        description = '' if isinstance(entry, str) else entry.description or ''
        return StorageLocation(loc.bucket, loc.prefix, loc.store or default_store, label, description)

    def unique(key: str, locations: tuple[StorageLocation, ...]) -> tuple[StorageLocation, ...]:
        ids = [loc.id for loc in locations]
        if dupes := sorted({i for i in ids if ids.count(i) > 1}):
            problems.append(f'  storage.{key}: listed more than once: {", ".join(dupes)}')
        return locations

    def all_located(key: str, entries: list[Any]) -> tuple[StorageLocation, ...]:
        return unique(key, tuple(located(key, v) for v in entries))

    trainers = all_located('allowed_trainer_locations', f.storage.allowed_trainer_locations)
    datasets = all_located('allowed_dataset_locations', f.storage.allowed_dataset_locations)
    configs = all_located('allowed_config_locations', f.storage.allowed_config_locations)
    raw_results = f.storage.results_location
    results = all_located('results_location', raw_results if isinstance(raw_results, list) else [raw_results])
    staging = all_located('staging_locations', f.storage.staging_locations)
    bundles = all_located('bundle_locations', f.storage.bundle_locations)
    if problems:
        raise ValueError('Invalid configuration:\n' + '\n'.join(problems))

    return Config(
        host=f.server.host,
        port=f.server.port,
        log_level=f.server.log_level,
        database_path=f.server.database_path,
        cors_origins=tuple(f.server.cors_allowed_origins),
        oidc=OidcConfig(
            issuer=f.oidc.issuer,
            audience=tuple(f.oidc.audience),
            jwks_uri=f.oidc.jwks_uri,
            algorithms=tuple(f.oidc.algorithms),
            clock_tolerance_seconds=f.oidc.clock_tolerance_seconds,
            required_scope=f.oidc.required_scope,
            require_at_jwt_type=f.oidc.require_at_jwt_type,
        ),
        stores=stores,
        default_store=default_store,
        sky=SkyConfig(
            api_server_endpoint=f.skypilot.api_server_endpoint,
            service_account_token=f.skypilot.service_account_token,
            infra=f.skypilot.infra,
            region=f.skypilot.region,
            disk_size_gb=f.skypilot.disk_size_gb,
            image_id=f.skypilot.image_id,
            request_timeout_seconds=f.skypilot.request_timeout_seconds,
            launch_timeout_seconds=f.skypilot.launch_timeout_seconds,
            threads=f.skypilot.threads,
            job_name_prefix=f.skypilot.job_name_prefix,
            trainer_requirements=tuple(f.skypilot.trainer_requirements),
            torch_backend=f.skypilot.torch_backend,
        ),
        allowed_trainer_locations=trainers,
        allowed_dataset_locations=datasets,
        allowed_config_locations=configs,
        results_locations=results,
        presign_ttl_seconds=f.storage.presign_ttl_seconds,
        bundle_locations=bundles,
        staging_locations=staging,
        gpus=tuple(
            GpuOption(gpu, tuple(e), '') if isinstance(e, list) else GpuOption(gpu, tuple(e.counts), e.label or '')
            for gpu, e in f.runs.gpus.items()
        ),
        max_runtime_minutes=f.runs.max_runtime_minutes,
        stop_grace_seconds=f.runs.stop_grace_seconds,
        poll_interval_seconds=f.runs.status_poll_interval_seconds,
        max_inline_config_bytes=f.runs.max_inline_config_bytes,
    )


def _store(name: str, s: _Store) -> StoreConfig:
    public_endpoint = s.public_endpoint or s.endpoint
    return StoreConfig(
        name=name,
        endpoint=s.endpoint,
        public_endpoint=public_endpoint,
        job_endpoint=s.job_endpoint or public_endpoint,
        region=s.region,
        access_key=s.access_key,
        secret_key=s.secret_key,
        job_access_key=s.job_access_key or s.access_key,
        job_secret_key=s.job_secret_key or s.secret_key,
        force_path_style=s.force_path_style,
        job_max_mbps=s.job_max_mbps,
        label=s.label or '',
    )


def _default_store(explicit: str | None, stores: Mapping[str, StoreConfig]) -> str:
    """storage.default_store, else the only store, else `minio`."""
    if explicit:
        if explicit not in stores:
            raise ValueError(f'Invalid configuration:\n  storage.default_store: unknown store "{explicit}"')
        return explicit
    if len(stores) == 1:
        return next(iter(stores))
    if 'minio' in stores:
        return 'minio'
    raise ValueError('Invalid configuration:\n  storage.default_store: required when several stores are configured')


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Reads and validates the config file at `path`."""
    path = Path(path)
    try:
        doc = yaml.safe_load(path.read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError) as err:
        raise ValueError(f'Cannot read config file {path}: {err}') from err
    if not isinstance(doc, dict):
        raise ValueError(f'Config file {path} must contain a mapping')
    return parse_config(doc, path.parent)
