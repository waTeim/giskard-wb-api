"""Request bodies of /api/imports (see docs/imports.md)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, StrictInt, StrictStr, ValidationInfo, model_validator

from ..runs.extension import NAME_RE
from ..runs.validation import (
    _UUID_RE,
    Assets,
    Bucket,
    Compute,
    Configs,
    DatasetPrefix,
    Destination,
    Name,
    Prefix,
    Store,
    Trainer,
    _check_total_config_size,
    _matches,
    _plain,
    _Strict,
)

RunId = Annotated[StrictStr, _matches(_UUID_RE, 'must be a run ID')]


class Staging(_Strict):
    """A folder of a staging location: `location` is its id from the options, `prefix` the
    folder's full key prefix (as /api/browse returns it). Without `location`, the one
    staging location matching `store`, `bucket` and `prefix` is used."""

    location: Annotated[Destination | None, Field(exclude_if=lambda v: v is None)] = None
    store: Store = None
    bucket: Annotated[Bucket | None, Field(exclude_if=lambda v: v is None)] = None
    prefix: Annotated[Prefix, Field(min_length=1)]


class ImportedExtension(_Strict):
    """How a run imported as a child continued its parent (recorded like `extend`)."""

    mode: Literal['fork', 'continue']
    fromEpoch: Annotated[StrictInt | None, Field(ge=0, exclude_if=lambda v: v is None)] = None
    artifactLabel: Annotated[StrictStr | None, Field(max_length=100, exclude_if=lambda v: v is None)] = None


class CreateImport(_Strict):
    kind: Literal['dataset', 'run']
    name: Name
    staging: Staging
    # dataset: a dataset location id (where the base lands); run: a results location id.
    destination: Annotated[Destination | None, Field(exclude_if=lambda v: v is None)] = None
    # run imports: the base (a new clade) or the parent run (joins its clade).
    dataset: DatasetPrefix | None = None
    parentRunId: RunId | None = None
    extension: ImportedExtension | None = None
    trainer: Trainer | None = None
    config: Configs | None = None
    compute: Compute | None = None
    # Files the configs refer to, e.g. a regime map (as on a run). A child defaults to its parent's.
    assets: Assets | None = None

    @model_validator(mode='after')
    def _fields(self, info: ValidationInfo) -> CreateImport:
        run_fields = ('dataset', 'parentRunId', 'extension', 'trainer', 'config', 'compute', 'assets')
        if self.kind == 'dataset':
            if present := [f for f in run_fields if getattr(self, f) is not None]:
                raise ValueError(f'a dataset import does not take {", ".join(present)}')
            if not NAME_RE.search(self.name):
                raise ValueError('a dataset name must be letters, digits, ".", "_" and "-" (it names the prefix)')
            return self
        if (self.dataset is None) == (self.parentRunId is None):
            raise ValueError('a run import takes either dataset (a new clade) or parentRunId (a child)')
        if self.parentRunId is None:
            if self.extension is not None:
                raise ValueError('extension needs parentRunId')
            if missing := [f for f in ('trainer', 'config', 'compute') if getattr(self, f) is None]:
                raise ValueError(f'a run import without a parent needs {", ".join(missing)}')
        _check_total_config_size(self.config, info)
        return self

    def document(self) -> dict[str, Any]:
        return {name: _plain(getattr(self, name)) for name in self.model_fields_set}
