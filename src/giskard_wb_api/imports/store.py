"""SQLite persistence for imports (see docs/imports.md), in the runs database. Each
import is a JSON document, like a run."""

from __future__ import annotations

import copy
import json
import sqlite3
from collections.abc import Callable
from typing import Any

from ..timeutil import now

Import = dict[str, Any]


class ImportStore:
    def __init__(self, db: sqlite3.Connection):
        self._db = db
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS imports (
              id         TEXT PRIMARY KEY,
              state      TEXT NOT NULL,
              created_at TEXT NOT NULL,
              data       TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS imports_created ON imports (created_at);
            """
        )

    def insert(self, item: Import) -> None:
        self._db.execute(
            'INSERT INTO imports (id, state, created_at, data) VALUES (?, ?, ?, ?)',
            (item['id'], item['state'], item['createdAt'], json.dumps(item)),
        )

    def get(self, id: str) -> Import | None:
        row = self._db.execute('SELECT data FROM imports WHERE id = ?', (id,)).fetchone()
        return json.loads(row[0]) if row else None

    def list(self, limit: int, offset: int) -> tuple[list[Import], int]:
        rows = self._db.execute(
            'SELECT data FROM imports ORDER BY created_at DESC, id LIMIT ? OFFSET ?', (limit, offset)
        ).fetchall()
        (total,) = self._db.execute('SELECT COUNT(*) FROM imports').fetchone()
        return [json.loads(r[0]) for r in rows], total

    def in_state(self, *states: str) -> list[Import]:
        rows = self._db.execute(
            f'SELECT data FROM imports WHERE state IN ({",".join("?" * len(states))})', states
        ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def update(self, id: str, fn: Callable[[Import], Import | None]) -> Import | None:
        """Atomic read-modify-write, as RunStore.update."""
        self._db.execute('BEGIN IMMEDIATE')
        try:
            current = self.get(id)
            updated = fn(copy.deepcopy(current)) if current else None
            if updated:
                updated['updatedAt'] = now()
                self._db.execute(
                    'UPDATE imports SET state = ?, data = ? WHERE id = ?', (updated['state'], json.dumps(updated), id)
                )
            self._db.execute('COMMIT')
            return updated or current
        except BaseException:
            self._db.execute('ROLLBACK')
            raise

    def delete_if(self, id: str, predicate: Callable[[Import], bool]) -> str:
        self._db.execute('BEGIN IMMEDIATE')
        try:
            current = self.get(id)
            outcome = 'not_found'
            if current:
                outcome = 'deleted' if predicate(current) else 'rejected'
                if outcome == 'deleted':
                    self._db.execute('DELETE FROM imports WHERE id = ?', (id,))
            self._db.execute('COMMIT')
            return outcome
        except BaseException:
            self._db.execute('ROLLBACK')
            raise
