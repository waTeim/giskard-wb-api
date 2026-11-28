"""SQLite persistence for saved configs. It shares the run store's connection, so
a run start can lock the configs it uses in the same transaction as its state
change (see `lock_for_run`).

A saved config is stored and served as a JSON document:

    {id, name, description?, owner, createdAt, updatedAt,
     format: 'json' | 'yaml', value, locked, lockedAt?, usedBy: [run IDs]}

`locked` becomes true when the first run using the config starts. From then on
the API refuses to change or delete it.
"""

from __future__ import annotations

import copy
import json
import sqlite3
from collections.abc import Callable
from typing import Any, Literal

from ..timeutil import now

SavedConfig = dict[str, Any]


class ConfigStore:
    def __init__(self, db: sqlite3.Connection):
        self._db = db
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS configs (
              id           TEXT PRIMARY KEY,
              owner_iss    TEXT NOT NULL,
              owner_sub    TEXT NOT NULL,
              created_at   TEXT NOT NULL,
              updated_at   TEXT NOT NULL,
              data         TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS configs_owner ON configs (owner_iss, owner_sub, created_at);
            """
        )

    def insert(self, config: SavedConfig) -> None:
        self._db.execute(
            'INSERT INTO configs (id, owner_iss, owner_sub, created_at, updated_at, data) VALUES (?, ?, ?, ?, ?, ?)',
            (
                config['id'],
                config['owner']['issuer'],
                config['owner']['subject'],
                config['createdAt'],
                config['updatedAt'],
                json.dumps(config),
            ),
        )

    def get(self, id: str) -> SavedConfig | None:
        row = self._db.execute('SELECT data FROM configs WHERE id = ?', (id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list(self, owner: tuple[str, str] | None, limit: int, offset: int) -> tuple[list[SavedConfig], int]:
        """Returns a page of configs, newest first, and the total count. `owner` is (issuer, subject)."""
        where = 'WHERE owner_iss = ? AND owner_sub = ?' if owner else ''
        params = owner or ()
        rows = self._db.execute(
            f'SELECT data FROM configs {where} ORDER BY created_at DESC, id LIMIT ? OFFSET ?', (*params, limit, offset)
        ).fetchall()
        (total,) = self._db.execute(f'SELECT COUNT(*) FROM configs {where}', params).fetchone()
        return [json.loads(r[0]) for r in rows], total

    def _write(self, config: SavedConfig) -> None:
        config['updatedAt'] = now()
        self._db.execute(
            'UPDATE configs SET updated_at = ?, data = ? WHERE id = ?',
            (config['updatedAt'], json.dumps(config), config['id']),
        )

    def update(self, id: str, fn: Callable[[SavedConfig], SavedConfig | None]) -> SavedConfig | None:
        """Atomically read-modify-write a config (see `RunStore.update`)."""
        self._db.execute('BEGIN IMMEDIATE')
        try:
            current = self.get(id)
            updated = fn(copy.deepcopy(current)) if current else None
            if updated:
                self._write(updated)
            self._db.execute('COMMIT')
            return updated or current
        except BaseException:
            self._db.execute('ROLLBACK')
            raise

    def delete_if(self, id: str, predicate: Callable[[SavedConfig], bool]) -> Literal['deleted', 'not_found', 'rejected']:
        self._db.execute('BEGIN IMMEDIATE')
        try:
            current = self.get(id)
            outcome: Literal['deleted', 'not_found', 'rejected'] = 'not_found'
            if current:
                outcome = 'deleted' if predicate(current) else 'rejected'
                if outcome == 'deleted':
                    self._db.execute('DELETE FROM configs WHERE id = ?', (id,))
            self._db.execute('COMMIT')
            return outcome
        except BaseException:
            self._db.execute('ROLLBACK')
            raise

    def lock_for_run(self, ids: list[str], run_id: str) -> list[str]:
        """Locks the given configs and records `run_id` as a user of each.

        Must be called inside an open write transaction on the shared connection
        (a `RunStore.update` callback), so the lock commits or rolls back with
        the run's state change. Returns the IDs that do not exist; nothing is
        written when there are any.
        """
        configs = [self.get(id) for id in dict.fromkeys(ids)]
        missing = [id for id, c in zip(dict.fromkeys(ids), configs, strict=True) if c is None]
        if missing:
            return missing
        ts = now()
        for config in configs:
            assert config is not None
            if not config['locked']:
                config['locked'] = True
                config['lockedAt'] = ts
            if run_id not in config['usedBy']:
                config['usedBy'].append(run_id)
            self._write(config)
        return []
