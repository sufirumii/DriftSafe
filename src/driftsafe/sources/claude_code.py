"""Claude Code session log reader.

Claude Code stores sessions as JSONL files under ``<config>/projects/``
(one directory per working directory, encoded by Claude Code itself), where
``<config>`` is ``$CLAUDE_CONFIG_DIR`` or ``~/.claude``. The record format is
internal to Claude Code and changes between versions, so this reader parses
defensively: unknown record types and unknown fields are counted and skipped,
a half-written last line is tolerated, repeated records are removed, and each
``tool_use`` is paired with its ``tool_result`` by id.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .base import Session, SessionInfo, SessionStats, SourceError, Step, StepKind

# Record types we recognise. "summary" records carry a human title;
# "system" records are internal Claude Code bookkeeping, not user or agent
# turns, so both are skipped as meta rather than counted as unknown.
_KNOWN_TYPES = frozenset({"user", "assistant", "summary", "system"})


def claude_config_dir() -> Path:
    """Return the Claude Code config directory."""
    env = os.environ.get("CLAUDE_CONFIG_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".claude"


class ClaudeCodeSource:
    """Read Claude Code JSONL session logs."""

    name = "claude-code"

    def __init__(self, config_dir: Path | None = None) -> None:
        self._config_dir = config_dir if config_dir is not None else claude_config_dir()

    @property
    def projects_dir(self) -> Path:
        return self._config_dir / "projects"

    def sessions(self) -> list[SessionInfo]:
        """List every session log found under the projects directory."""
        if not self.projects_dir.is_dir():
            return []
        found: list[SessionInfo] = []
        for path in sorted(self.projects_dir.rglob("*.jsonl")):
            session_id = path.stem
            project = path.parent.name
            stat = path.stat()
            found.append(
                SessionInfo(
                    session_id=session_id,
                    path=path,
                    project=project,
                    title="",
                    modified=stat.st_mtime,
                    size=stat.st_size,
                )
            )
        found.sort(key=lambda info: (info.modified, info.session_id), reverse=True)
        return found

    def latest(self) -> SessionInfo | None:
        """Return the most recently modified session, if any."""
        items = self.sessions()
        return items[0] if items else None

    def find(self, ref: str) -> SessionInfo:
        """Find a session by id prefix or by exact path."""
        if Path(ref).exists():
            path = Path(ref)
            return SessionInfo(
                session_id=path.stem,
                path=path,
                project=path.parent.name,
                modified=path.stat().st_mtime,
                size=path.stat().st_size,
            )
        for info in self.sessions():
            if info.session_id == ref or info.session_id.startswith(ref):
                return info
        raise SourceError(f"no session log matches {ref!r}")

    def read(self, path: Path) -> Session:
        """Parse one JSONL session log into normalised steps."""
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise SourceError(f"cannot read {path}: {exc}") from exc
        lines = raw.splitlines()
        stats = SessionStats(total_lines=len(lines))
        steps: list[Step] = []
        seen_uuids: set[str] = set()
        pending_titles: list[str] = []
        session_id = path.stem

        for index, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            ok, value = _parse_json_line(line)
            if not ok:
                if index == len(lines):
                    # A truncated final line: the session was likely still
                    # being written. Tolerate it but remember it happened.
                    stats.bad_lines_at_eof.append(index)
                else:
                    stats.bad_lines.append(index)
                continue
            if not isinstance(value, dict):
                stats.unknown_records += 1
                continue
            record = value
            stats.parsed_records += 1
            record_type = record.get("type")
            if not isinstance(record_type, str) or record_type not in _KNOWN_TYPES:
                stats.unknown_records += 1
                continue
            record_id = record.get("uuid")
            if isinstance(record_id, str):
                if record_id in seen_uuids:
                    stats.duplicate_records += 1
                    continue
                seen_uuids.add(record_id)
            if record.get("isApiErrorMessage") is True:
                stats.meta_records += 1
                continue
            if record_type == "summary":
                summary = record.get("summary")
                if isinstance(summary, str) and summary.strip():
                    pending_titles.append(summary.strip())
                stats.meta_records += 1
                continue
            if record_type == "system":
                stats.meta_records += 1
                continue
            if record.get("isMeta") is True:
                stats.meta_records += 1
                continue
            if not isinstance(record.get("message"), dict):
                # Known type without a message block: nothing to turn into a
                # step, but not unreadable either.
                stats.meta_records += 1
                continue

            session_id = _take_session_id(record, session_id)
            sidechain = record.get("isSidechain") is True
            timestamp = record.get("timestamp")
            steps.extend(
                _steps_from_message(
                    record, index, sidechain, timestamp if isinstance(timestamp, str) else None
                )
            )

        called_ids = {
            step.tool_use_id
            for step in steps
            if step.kind is StepKind.TOOL_CALL and step.tool_use_id
        }
        for step in steps:
            if (
                step.kind is StepKind.TOOL_RESULT
                and step.tool_use_id
                and step.tool_use_id not in called_ids
            ):
                stats.unpaired_tool_results += 1

        return Session(
            session_id=session_id,
            path=path,
            project=path.parent.name,
            steps=steps,
            stats=stats,
            title=pending_titles[-1] if pending_titles else "",
        )


def _parse_json_line(line: str) -> tuple[bool, Any]:
    """Parse one JSONL line. Returns (ok, value)."""
    try:
        return True, json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return False, None


def _take_session_id(record: dict[str, Any], fallback: str) -> str:
    value = record.get("sessionId")
    if isinstance(value, str) and value:
        return value
    return fallback


def _steps_from_message(
    record: dict[str, Any],
    line: int,
    sidechain: bool,
    timestamp: str | None,
) -> list[Step]:
    """Turn one user/assistant record into steps, defensively."""
    message = record["message"]
    role = message.get("role")
    content = message.get("content")
    steps: list[Step] = []

    if isinstance(content, str):
        text = content
        if text.strip():
            steps.append(
                Step(
                    kind=StepKind.USER if role == "user" else StepKind.AGENT,
                    line=line,
                    text=text,
                    sidechain=sidechain,
                    timestamp=timestamp,
                )
            )
        return steps

    if not isinstance(content, list):
        return steps

    text_parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            block_text = block.get("text")
            if isinstance(block_text, str) and block_text.strip():
                text_parts.append(block_text)
        elif block_type == "thinking":
            # Reasoning traces are not trajectory steps; skip them.
            continue
        elif block_type == "tool_use":
            tool_name = block.get("name")
            tool_input = block.get("input")
            tool_use_id = block.get("id")
            if isinstance(tool_name, str):
                steps.append(
                    Step(
                        kind=StepKind.TOOL_CALL,
                        line=line,
                        tool_name=tool_name,
                        tool_args=tool_input if isinstance(tool_input, dict) else {},
                        tool_use_id=tool_use_id if isinstance(tool_use_id, str) else None,
                        sidechain=sidechain,
                        timestamp=timestamp,
                    )
                )
        elif block_type == "tool_result":
            tool_use_id = block.get("tool_use_id")
            result_text = _content_to_text(block.get("content"))
            if isinstance(tool_use_id, str):
                steps.append(
                    Step(
                        kind=StepKind.TOOL_RESULT,
                        line=line,
                        tool_result=result_text,
                        is_error=block.get("is_error") is True,
                        tool_use_id=tool_use_id,
                        sidechain=sidechain,
                        timestamp=timestamp,
                    )
                )
    if text_parts:
        # A user record that carries a tool_result also carries meta text
        # blocks in some versions; only emit the text step for user records
        # when there is no tool_result block in the same record.
        has_tool_result = any(
            isinstance(block, dict) and block.get("type") == "tool_result"
            for block in content
            if isinstance(block, dict)
        )
        if role == "user" and has_tool_result:
            return steps
        steps.append(
            Step(
                kind=StepKind.USER if role == "user" else StepKind.AGENT,
                line=line,
                text="\n".join(text_parts),
                sidechain=sidechain,
                timestamp=timestamp,
            )
        )
    return steps


def _content_to_text(content: Any) -> str:
    """Flatten a tool_result content block into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return json.dumps(content) if content is not None else ""
