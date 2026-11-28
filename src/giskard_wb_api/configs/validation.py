"""Request bodies for saved configs. Content is checked exactly like a run's
inline config (same size limit, YAML must be a mapping), so pass the same
validation context: `CreateConfig.model_validate(body, context={'max_config_bytes': n})`.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, StrictStr, ValidationError, ValidationInfo, model_validator

from ..runs.validation import JsonConfig, Name, YamlConfig, _Strict

Description = Annotated[StrictStr | None, Field(max_length=2000, exclude_if=lambda v: v is None)]


def _check_content(format: str, value: Any, info: ValidationInfo) -> None:
    model = JsonConfig if format == 'json' else YamlConfig
    try:
        model.model_validate({'format': format, 'value': value}, context=info.context)
    except ValidationError as err:
        raise ValueError('; '.join(e['msg'].removeprefix('Value error, ') for e in err.errors())) from None


class CreateConfig(_Strict):
    name: Name
    description: Description = None
    format: Literal['json', 'yaml']
    value: Any

    @model_validator(mode='after')
    def _content(self, info: ValidationInfo) -> CreateConfig:
        _check_content(self.format, self.value, info)
        return self

    def document(self) -> dict[str, Any]:
        return self.model_dump(include=self.model_fields_set, exclude_none=True)


class UpdateConfig(_Strict):
    name: Name | None = None
    description: Description = None
    format: Literal['json', 'yaml'] | None = None
    value: Any = None

    @model_validator(mode='after')
    def _content(self, info: ValidationInfo) -> UpdateConfig:
        fields = self.model_fields_set
        if not fields:
            raise ValueError('at least one field must be provided')
        if ('format' in fields) != ('value' in fields):
            raise ValueError('format and value must be given together')
        if nulls := sorted(f for f in fields - {'description'} if getattr(self, f) is None):
            raise ValueError(f'fields must not be null: {", ".join(nulls)}')
        if self.format is not None:
            _check_content(self.format, self.value, info)
        return self

    def document(self) -> dict[str, Any]:
        """The provided fields; `description: null` clears the description."""
        return {f: getattr(self, f) for f in self.model_fields_set}


class CopyConfig(_Strict):
    name: Name | None = None
