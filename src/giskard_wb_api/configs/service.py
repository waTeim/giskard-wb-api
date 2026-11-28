"""Saved configs: training configs kept on the server and referenced by runs as
`{configId}`. A config can be edited or deleted until a run using it starts;
`RunService.start` then locks it (`ConfigStore.lock_for_run`) and it stays
read-only. To change a locked config, copy it and edit the copy.
"""

from __future__ import annotations

import uuid
from typing import Any

from ..auth import Principal
from ..errors import ApiError, not_found
from ..timeutil import now
from .store import ConfigStore, SavedConfig


def _locked() -> ApiError:
    return ApiError(409, 'config_locked', 'Config has been used by a run and can no longer be changed or deleted')


class ConfigService:
    def __init__(self, store: ConfigStore):
        self._store = store

    # Like runs, every authenticated caller may see and manage every config.

    def get(self, principal: Principal, id: str) -> SavedConfig:
        config = self._store.get(id)
        if not config:
            raise not_found('Config')
        return config

    def list(self, principal: Principal, limit: int, offset: int, mine: bool = False) -> tuple[list[SavedConfig], int]:
        owner = (principal.issuer, principal.subject) if mine else None
        return self._store.list(owner, limit, offset)

    def create(self, principal: Principal, inputs: dict[str, Any]) -> SavedConfig:
        ts = now()
        owner: dict[str, str] = {'issuer': principal.issuer, 'subject': principal.subject}
        if principal.name:
            owner['name'] = principal.name
        config: SavedConfig = {
            'id': str(uuid.uuid4()),
            'name': inputs['name'],
            **({'description': inputs['description']} if inputs.get('description') else {}),
            'owner': owner,
            'createdAt': ts,
            'updatedAt': ts,
            'format': inputs['format'],
            'value': inputs['value'],
            'locked': False,
            'usedBy': [],
        }
        self._store.insert(config)
        return config

    def update(self, principal: Principal, id: str, patch: dict[str, Any]) -> SavedConfig:
        locked = False

        def apply(config: SavedConfig) -> SavedConfig | None:
            nonlocal locked
            if config['locked']:
                locked = True
                return None
            for field, value in patch.items():
                if value is None:
                    config.pop(field, None)
                else:
                    config[field] = value
            return config

        updated = self._store.update(id, apply)
        if not updated:
            raise not_found('Config')
        if locked:
            raise _locked()
        return updated

    def delete(self, principal: Principal, id: str) -> None:
        outcome = self._store.delete_if(id, lambda config: not config['locked'])
        if outcome == 'not_found':
            raise not_found('Config')
        if outcome == 'rejected':
            raise _locked()

    def copy(self, principal: Principal, id: str, name: str | None) -> SavedConfig:
        """A new, unlocked config with the same content (e.g. to change a locked one)."""
        source = self.get(principal, id)
        copied = self.create(
            principal,
            {
                'name': name or f'{source["name"]} (copy)'[:128],
                'description': source.get('description'),
                'format': source['format'],
                'value': source['value'],
            },
        )
        return copied
