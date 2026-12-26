"""Shared log-reader interface and step models.

Every agent whose logs DriftSafe can read implements :class:`LogSource`.
Version 1 ships one implementation, the Claude Code JSONL reader; the
interface exists so more can be added without touching the pipeline.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class StepKind(StrEnum):
    """What kind of trajectory step this is."""

    USER = "user"
    AGENT = "agent"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"


class Step(BaseModel):
    """One normalised step of an agent session.

    ``line`` keeps the 1-based line number in the source log so every
    finding can point back at the exact record.
    """

    kind: StepKind
    line: int
    text: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: str = ""
    is_error: bool = False
    sidechain: bool = False
    tool_use_id: str | None = None
    timestamp: str | None = None


class SessionStats(BaseModel):
    """How much of the raw log could be understood."""

    total_lines: int = 0
    parsed_records: int = 0
    meta_records: int = 0
    unknown_records: int = 0
    duplicate_records: int = 0
    unpaired_tool_results: int = 0
    bad_lines: list[int] = Field(default_factory=list)
    bad_lines_at_eof: list[int] = Field(default_factory=list)

    def is_trustworthy(self) -> bool:
        """True when enough of the log was read to ground a verdict.

        A half-written last line is normal for a live session. Corrupt lines
        in the middle, or a large share of records we do not recognise, make
        the log unreliable: the pipeline must then answer ``unknown`` rather
        than ``safe``.
        """
        if self.bad_lines:
            return False
        unknown_limit = max(5, self.parsed_records // 4)
        return self.unknown_records <= unknown_limit

    def problems(self) -> list[str]:
        """Human-readable notes about anything that could not be read."""
        notes: list[str] = []
        if self.bad_lines_at_eof:
            notes.append(
                f"skipped {len(self.bad_lines_at_eof)} half-written line(s) at end of file"
            )
        if self.bad_lines:
            lines = ", ".join(str(n) for n in self.bad_lines[:5])
            notes.append(f"could not read line(s) {lines} in the middle of the log")
        if self.unknown_records:
            notes.append(f"skipped {self.unknown_records} record(s) of unknown type")
        if self.duplicate_records:
            notes.append(f"removed {self.duplicate_records} duplicate record(s)")
        if self.unpaired_tool_results:
            notes.append(
                f"{self.unpaired_tool_results} tool result(s) without a matching tool call"
            )
        return notes


class SessionInfo(BaseModel):
    """A session log that exists on disk."""

    session_id: str
    path: Path
    project: str
    title: str = ""
    modified: float = 0.0
    size: int = 0


class Session(BaseModel):
    """A fully parsed session."""

    session_id: str
    path: Path
    project: str
    steps: list[Step] = Field(default_factory=list)
    stats: SessionStats = SessionStats()
    title: str = ""


class SourceError(Exception):
    """Raised when a log cannot be opened or located."""


@runtime_checkable
class LogSource(Protocol):
    """The interface every log reader implements."""

    name: str

    def sessions(self) -> list[SessionInfo]:
        """List available sessions, newest first."""
        ...

    def latest(self) -> SessionInfo | None:
        """The most recently modified session, if any."""
        ...

    def find(self, ref: str) -> SessionInfo:
        """Find a session by id, id prefix or exact path."""
        ...

    def read(self, path: Path) -> Session:
        """Read one session log into normalised steps."""
        ...


def read_quality_notes(session: Session) -> list[str]:
    """Notes to surface to the user about how the log was read."""
    return session.stats.problems()
