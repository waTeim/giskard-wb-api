"""Request body schemas. Values that end up in the remote job are restricted to
conservative character sets here, and to server-approved locations in the
service layer.

Request models are strict (no type coercion, no unknown fields). The inline
config size limit is configurable, so it is passed in the validation context:
`CreateRun.model_validate(body, context={'max_config_bytes': n})`.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationInfo, model_validator

DEFAULT_ENTRYPOINT = 'giskard_trainer'
# Most configs one run may layer (passed to the trainer as repeated --config, in order).
MAX_CONFIGS = 8
# Most supporting files (assets) one run may place next to its configs.
MAX_ASSETS = 16
# An asset keeps its key's base name on the GPU node, so it must be a plain file name, and must
# not look like a config file there (<n>-<name>).
_ASSET_NAME_RE = re.compile(r'^(?!\d+-)(?!\.{1,2}$)[A-Za-z0-9._-]{1,128}$')

_STORE_RE = re.compile(r'^[a-z][a-z0-9_]{0,31}$')
_BUCKET_RE = re.compile(r'^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$')
# No leading '/', no '.' or '..' segments, no '//' and no control characters.
_KEY_RE = re.compile(r'^(?!/)(?!.*//)(?!(?:.*/)?\.{1,2}(?:/|$))[^\x00-\x1f\x7f\\]+$', re.DOTALL)
_WHEEL_RE = re.compile(r'(^|/)[A-Za-z0-9_.+!-]+\.whl$')
_MODULE_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$')
_CONTROL_RE = re.compile(r'[\x00-\x1f\x7f]')
_CONTROL_FREE_RE = re.compile(r'^[^\x00-\x1f\x7f]+$')
_UUID_RE = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')


def _matches(pattern: re.Pattern[str], message: str) -> AfterValidator:
    def check(value: str) -> str:
        if not pattern.search(value):
            raise ValueError(message)
        return value

    return AfterValidator(check)


def _object_key(value: str) -> str:
    if not _KEY_RE.search(value):
        raise ValueError('invalid object key')
    if value.endswith('/'):
        raise ValueError('object key must not end with "/"')
    return value


def _prefix(value: str) -> str:
    if value and not (_KEY_RE.search(value) and value.endswith('/')):
        raise ValueError('prefix must be empty or a key prefix ending in "/"')
    return value


def _wheel(value: str) -> str:
    if not _WHEEL_RE.search(value):
        raise ValueError('trainer must be a .whl object with a valid wheel filename')
    return value


def _name(value: str) -> str:
    value = value.strip()
    if not 1 <= len(value) <= 128:
        raise ValueError('name must be 1 to 128 characters')
    if _CONTROL_RE.search(value):
        raise ValueError('name must not contain control characters')
    return value


Bucket = Annotated[StrictStr, _matches(_BUCKET_RE, 'invalid bucket name')]
ObjectKey = Annotated[StrictStr, Field(min_length=1, max_length=1024), AfterValidator(_object_key)]
Prefix = Annotated[StrictStr, Field(max_length=1024), AfterValidator(_prefix)]
Name = Annotated[StrictStr, AfterValidator(_name)]
# Optional on every object reference: which configured store holds the bucket. When
# omitted, the server picks the one store whose approved locations match.
def _store(value: str | None) -> str | None:
    if value is not None and not _STORE_RE.search(value):
        raise ValueError('invalid store name')
    return value


Store = Annotated[StrictStr | None, AfterValidator(_store), Field(exclude_if=lambda v: v is None)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class ObjectRef(_Strict):
    store: Store = None
    bucket: Bucket
    key: ObjectKey


class Trainer(_Strict):
    store: Store = None
    bucket: Bucket
    key: Annotated[ObjectKey, AfterValidator(_wheel)]
    entrypoint: Annotated[
        StrictStr, Field(max_length=200), _matches(_MODULE_RE, 'entrypoint must be a Python module name')
    ] = DEFAULT_ENTRYPOINT


class DatasetPrefix(_Strict):
    store: Store = None
    bucket: Bucket
    prefix: Prefix


class DatasetObject(_Strict):
    store: Store = None
    bucket: Bucket
    key: ObjectKey


def _max_config_bytes(info: ValidationInfo) -> int:
    return (info.context or {}).get('max_config_bytes', 256 * 1024)


class JsonConfig(_Strict):
    format: Literal['json']
    value: dict[str, Any]

    @model_validator(mode='after')
    def _size(self, info: ValidationInfo) -> JsonConfig:
        limit = _max_config_bytes(info)
        if len(json.dumps(self.value, separators=(',', ':'), ensure_ascii=False).encode()) > limit:
            raise ValueError(f'config exceeds {limit} bytes')
        return self


class YamlConfig(_Strict):
    format: Literal['yaml']
    value: StrictStr

    @model_validator(mode='after')
    def _mapping(self, info: ValidationInfo) -> YamlConfig:
        limit = _max_config_bytes(info)
        if len(self.value) > limit:
            raise ValueError(f'config exceeds {limit} bytes')
        try:
            doc = yaml.safe_load(self.value)
        except yaml.YAMLError as err:
            raise ValueError(f'invalid YAML: {err}') from None
        if not isinstance(doc, dict):
            raise ValueError('YAML config must be a mapping')
        return self


class ObjectConfig(_Strict):
    object: ObjectRef


class SavedConfigRef(_Strict):
    """A config saved through /api/configs, locked when the run starts."""

    configId: Annotated[StrictStr, _matches(_UUID_RE, 'configId must be a config ID')]


ConfigEntry = JsonConfig | YamlConfig | ObjectConfig | SavedConfigRef
# One config, or several applied in order (base first, overrides last).
Configs = ConfigEntry | Annotated[list[ConfigEntry], Field(min_length=1, max_length=MAX_CONFIGS)]


def _inline_bytes(entry: ConfigEntry) -> int:
    if isinstance(entry, JsonConfig):
        return len(json.dumps(entry.value, separators=(',', ':'), ensure_ascii=False).encode())
    if isinstance(entry, YamlConfig):
        return len(entry.value)
    return 0


def _check_total_config_size(configs: Configs | None, info: ValidationInfo) -> None:
    """The inline size limit applies to all of a run's inline configs together."""
    if isinstance(configs, list):
        limit = _max_config_bytes(info)
        if sum(_inline_bytes(c) for c in configs) > limit:
            raise ValueError(f'inline configs together exceed {limit} bytes')


def asset_name(key: str) -> str:
    """The file name an asset gets on the GPU node: the key's base name."""
    return key.rsplit('/', 1)[-1]


def _assets(refs: list[ObjectRef]) -> list[ObjectRef]:
    names = [asset_name(r.key) for r in refs]
    for name in names:
        if not _ASSET_NAME_RE.search(name):
            raise ValueError(
                f'asset file name {name!r} must be letters, digits, ".", "_" and "-" only, '
                'and must not start with "<digits>-"'
            )
    if dupes := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f'asset file names must be unique: {", ".join(dupes)}')
    return refs


# Supporting files the configs refer to (e.g. a regime map), placed next to the configs.
Assets = Annotated[list[ObjectRef], Field(max_length=MAX_ASSETS), AfterValidator(_assets)]


class Compute(_Strict):
    gpuType: Annotated[StrictStr, Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9-]+$')]
    gpuCount: Annotated[StrictInt, Field(ge=1, le=64)]
    maxRuntimeMinutes: Annotated[StrictInt | None, Field(ge=1, exclude_if=lambda v: v is None)] = None


# A results location `id` from GET /api/options (`store:bucket/prefix`).
Destination = Annotated[StrictStr, Field(min_length=1, max_length=1100), _matches(_CONTROL_FREE_RE, 'invalid destination')]


class CreateRun(_Strict):
    name: Name
    trainer: Trainer
    dataset: DatasetPrefix | DatasetObject
    config: Configs
    assets: Assets = []
    compute: Compute
    # Where outputs go; the server's default results location when omitted.
    destination: Annotated[Destination | None, Field(exclude_if=lambda v: v is None)] = None

    @model_validator(mode='after')
    def _config_size(self, info: ValidationInfo) -> CreateRun:
        _check_total_config_size(self.config, info)
        return self

    def document(self) -> dict[str, Any]:
        """The provided fields as plain JSON values, ready to merge into a run."""
        return {name: _plain(getattr(self, name)) for name in self.model_fields_set}


class UpdateRun(CreateRun):
    name: Name | None = None
    trainer: Trainer | None = None
    dataset: DatasetPrefix | DatasetObject | None = None
    config: Configs | None = None
    assets: Assets | None = None
    compute: Compute | None = None
    destination: Destination | None = None

    @model_validator(mode='after')
    def _not_empty(self) -> UpdateRun:
        if not self.model_fields_set:
            raise ValueError('at least one field must be provided')
        if nulls := sorted(f for f in self.model_fields_set if getattr(self, f) is None):
            raise ValueError(f'fields must not be null: {", ".join(nulls)}')
        return self


def _plain(value: Any) -> Any:
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value.model_dump() if isinstance(value, BaseModel) else value


_TRAINER_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$')
TrainerName = Annotated[
    StrictStr, _matches(_TRAINER_NAME_RE, 'must be 1 to 100 letters, digits, ".", "_" or "-", starting with a letter or digit')
]


class ExtendRun(_Strict):
    """POST /api/runs/:id/extend: a new draft run that continues or forks a finished run."""

    # fork: train on from the end of `fromEpoch` with at least `moreEpochs` more moving-target
    # epochs, as a new artifact. continue: resume the parent's own training from its latest checkpoint.
    mode: Literal['fork', 'continue']
    # fork: which training history to fork (`checkpointDir` or `artifactLabel` from
    # GET /checkpoints); required only when the parent's dataset holds several.
    lineage: Annotated[StrictStr | None, Field(max_length=200, exclude_if=lambda v: v is None)] = None
    fromEpoch: Annotated[StrictInt | None, Field(ge=1, exclude_if=lambda v: v is None)] = None
    moreEpochs: Annotated[StrictInt | None, Field(ge=1, le=100_000, exclude_if=lambda v: v is None)] = None
    maxMovingEpochs: Annotated[StrictInt | None, Field(ge=1, exclude_if=lambda v: v is None)] = None
    # fork: the child's artifact label and trainer run name (derived from the parent's when omitted).
    artifactLabel: TrainerName | None = None
    runName: TrainerName | None = None
    # Overrides of what the child inherits from the parent.
    name: Name | None = None
    trainer: Trainer | None = None
    compute: Compute | None = None
    destination: Destination | None = None

    @model_validator(mode='after')
    def _mode_fields(self) -> ExtendRun:
        fork_only = ('lineage', 'fromEpoch', 'moreEpochs', 'maxMovingEpochs', 'artifactLabel', 'runName')
        if self.mode == 'fork':
            if missing := [f for f in ('fromEpoch', 'moreEpochs') if getattr(self, f) is None]:
                raise ValueError(f'fork requires {" and ".join(missing)}')
        elif present := [f for f in fork_only if getattr(self, f) is not None]:
            raise ValueError(f'continue does not take {", ".join(present)}')
        return self


class ListQuery(BaseModel):
    limit: int = Field(50, ge=1, le=200)
    offset: int = Field(0, ge=0)
    mine: Literal['true', 'false'] | None = None


class LogsQuery(BaseModel):
    tail: int = Field(1000, ge=1, le=20000)


class BundleSampling(BaseModel):
    """Which checkpoint a sampled history keeps per refresh interval (docs/model_bundles.md)."""

    model_config = ConfigDict(extra='forbid')
    pick: Literal['last', 'random', 'median'] = 'last'
    margin: int = Field(0, ge=0, le=100)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    metric: str = Field('val_alignment_loss', pattern=r'^[A-Za-z0-9_]{1,128}$')


class BundleRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    lineage: str | None = Field(None, pattern=r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,199}$')
    history: Literal['none', 'sampled', 'all'] = 'none'
    dataset: bool = False
    caches: bool = False
    ancestors: bool = False  # with a history: reach back through forks to the clade anchor
    sampling: BundleSampling | None = None  # with history: sampled
    location: str | None = Field(None, max_length=1024)  # a bundle location id; else the default
