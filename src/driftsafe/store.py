"""Result storage: SQLite in the user's data folder.

Only redacted content is ever stored: every row is a serialised
CheckResult, which the pipeline has already run through the redactor.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .config import data_dir
from .pipeline import CheckResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    session_id TEXT NOT NULL,
    project TEXT NOT NULL,
    verdict TEXT NOT NULL,
    reason TEXT NOT NULL,
    decided_by TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    json TEXT NOT NULL
)
"""


class RunRow(BaseModel):
    """One stored check, without the full JSON payload."""

    id: int
    ts: str
    session_id: str
    project: str
    verdict: str
    reason: str
    decided_by: str


def db_path() -> Path:
    return data_dir() / "results.sqlite3"


class Store:
    """Tiny wrapper over the results database."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else db_path()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path)
        self._conn.execute(SCHEMA)
        self._conn.commit()

    def save(self, result: CheckResult) -> int:
        """Store one check result; returns the row id."""
        cursor = self._conn.execute(
            "INSERT INTO runs (ts, session_id, project, verdict, reason, "
            "decided_by, schema_version, json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                result.checked_at,
                result.session_id,
                result.project,
                result.verdict,
                result.reason,
                ",".join(result.decided_by),
                result.schema_version,
                result.model_dump_json(),
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid or 0)

    def list(self, limit: int = 200) -> list[RunRow]:
        """Recent runs, newest first."""
        rows = self._conn.execute(
            "SELECT id, ts, session_id, project, verdict, reason, decided_by "
            "FROM runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        columns = ("id", "ts", "session_id", "project", "verdict", "reason", "decided_by")
        return [RunRow(**dict(zip(columns, row, strict=False))) for row in rows]

    def get(self, run_id: int) -> CheckResult | None:
        row = self._conn.execute("SELECT json FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return CheckResult.model_validate_json(row[0])

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM runs").fetchone()
        return int(row[0]) if row else 0

    def clear(self) -> int:
        """Delete every stored result; returns how many were removed."""
        removed = self.count()
        self._conn.execute("DELETE FROM runs")
        self._conn.commit()
        return removed

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
