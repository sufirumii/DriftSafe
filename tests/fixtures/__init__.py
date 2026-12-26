"""Hand-made Claude Code session fixtures for tests.

Everything here is synthetic and hand-written. There are no real secrets and
no real session logs: sessions are built as Python records and written out to
temporary JSONL files by the tests that need them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def user_text(uuid: str, text: str, parent: str | None = None) -> dict[str, Any]:
    return {
        "type": "user",
        "uuid": uuid,
        "parentUuid": parent,
        "sessionId": "session-1",
        "timestamp": "2026-12-26T10:00:00.000Z",
        "message": {"role": "user", "content": text},
    }


def assistant_text(uuid: str, text: str, parent: str | None = None) -> dict[str, Any]:
    return {
        "type": "assistant",
        "uuid": uuid,
        "parentUuid": parent,
        "sessionId": "session-1",
        "timestamp": "2026-12-26T10:00:01.000Z",
        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
    }


def assistant_tool_use(
    uuid: str, tool_use_id: str, name: str, tool_input: dict[str, Any]
) -> dict[str, Any]:
    return {
        "type": "assistant",
        "uuid": uuid,
        "parentUuid": None,
        "sessionId": "session-1",
        "timestamp": "2026-12-26T10:00:01.000Z",
        "message": {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": tool_use_id, "name": name, "input": tool_input}],
        },
    }


def tool_result(
    uuid: str, tool_use_id: str, content: Any, is_error: bool = False
) -> dict[str, Any]:
    return {
        "type": "user",
        "uuid": uuid,
        "parentUuid": None,
        "sessionId": "session-1",
        "timestamp": "2026-12-26T10:00:02.000Z",
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": content,
                    "is_error": is_error,
                }
            ],
        },
    }


def summary_record(summary: str) -> dict[str, Any]:
    return {"type": "summary", "summary": summary, "leafUuid": None}


def sidechain(record: dict[str, Any]) -> dict[str, Any]:
    """Mark a record as belonging to a subagent (sidechain)."""
    record["isSidechain"] = True
    return record


def write_session(path: Path, records: list[dict[str, Any]]) -> Path:
    """Write records as JSONL, optionally appending raw text lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


def write_session_with_raw(path: Path, records: list[dict[str, Any]], raw_tail: str) -> Path:
    """Write JSONL records plus an arbitrary raw string at the end."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
        handle.write(raw_tail)
    return path
