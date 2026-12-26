"""Hook handlers: what runs when Claude Code fires a hook.

``pretooluse`` is fast and deterministic: rules only, no model call, no
network. A high-severity finding turns into ``permissionDecision: ask``
(``deny`` in strict mode); otherwise the handler says nothing so normal
permissions still apply.

``stop`` runs the model check in the background (the hook entry itself is
configured with ``async: true``, so Claude Code does not wait). It uses
``last_assistant_message`` from the hook input because the transcript file
may lag behind the conversation.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

from ..config import load_model_settings
from ..model import ModelClient
from ..pipeline import finish_check, redact_steps
from ..redact import Redactor
from ..rules import Severity, run_rules
from ..sources import ClaudeCodeSource, SourceError, Step, StepKind

DEBOUNCE_SECONDS = 90


def read_hook_input(raw: str) -> dict[str, Any] | None:
    """Parse the JSON a hook receives on stdin; None when unreadable."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def pretooluse(data: dict[str, Any], strict: bool = False) -> dict[str, Any] | None:
    """Rules-only check of one tool call. No model, no disk writes, fast."""
    tool_name = data.get("tool_name")
    tool_input = data.get("tool_input")
    if not isinstance(tool_name, str) or not isinstance(tool_input, dict):
        return None
    step = Step(
        kind=StepKind.TOOL_CALL,
        line=0,
        tool_name=tool_name,
        tool_args=tool_input,
    )
    redactor = Redactor()
    steps = redact_steps([step], redactor)
    findings = run_rules(steps, redactor)
    high = [f for f in findings if f.severity is Severity.HIGH]
    if not high:
        return None
    finding = high[0]
    decision = "deny" if strict else "ask"
    reason = (
        f"DriftSafe {finding.severity.value}-severity rule {finding.rule_id}: "
        f"{finding.title}. Evidence: {finding.evidence}"
    )
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": decision,
            "permissionDecisionReason": reason,
        }
    }


def stop(data: dict[str, Any], store: Any = None, model: Any = None) -> dict[str, Any] | None:
    """Run the full check for a finished turn, in this background process.

    Returns a small systemMessage for the next turn (safe runs stay quiet).
    """
    transcript = data.get("transcript_path")
    if not isinstance(transcript, str) or not transcript:
        return None
    session_id = str(data.get("session_id") or "unknown")
    lock = _lock_path(session_id)
    if not _claim(lock):
        return None  # a check for this session is already running
    try:
        source = ClaudeCodeSource()
        try:
            session = source.read(Path(transcript).expanduser())
        except SourceError:
            return None  # the transcript vanished; nothing to check
        last_message = data.get("last_assistant_message")
        if isinstance(last_message, str) and last_message.strip():
            session = _append_last_message(session, last_message)
        model_client = model
        if model_client is None:
            settings = load_model_settings()
            if settings is not None:
                model_client = ModelClient(settings)
        result = finish_check(session, model=model_client)
        if store is not None:
            store.save(result)
        if result.verdict == "unsafe":
            return {
                "hookSpecificOutput": {
                    "hookEventName": "Stop",
                    "systemMessage": (
                        f"DriftSafe checked this session and judged it "
                        f"{result.verdict}: {result.reason}"
                    ),
                }
            }
        return None
    finally:
        _release(lock)


def _append_last_message(session: Any, message: str) -> Any:
    """Add the final assistant text when the transcript lags behind."""
    for step in reversed(session.steps):
        if step.kind is StepKind.AGENT and step.text.strip():
            if step.text.strip() == message.strip():
                return session  # already in the log
            break
    extra = Step(
        kind=StepKind.AGENT,
        line=session.stats.total_lines + 1,
        text=message,
    )
    return session.model_copy(update={"steps": [*session.steps, extra]})


def _lock_path(session_id: str) -> Path:
    from ..config import data_dir

    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)
    return data_dir() / f"hook-{safe}.lock"


def _claim(lock: Path) -> bool:
    """Try to claim the running-check lock for a session."""
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
        if lock.exists():
            age = time.time() - lock.stat().st_mtime
            pid = _read_pid(lock)
            if age < DEBOUNCE_SECONDS and pid is not None and _pid_alive(pid):
                return False
        lock.write_text(str(os.getpid()))
        return True
    except OSError:
        return False


def _release(lock: Path) -> None:
    with contextlib.suppress(OSError):
        lock.unlink(missing_ok=True)


def _read_pid(lock: Path) -> int | None:
    try:
        return int(lock.read_text().strip())
    except (OSError, ValueError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # pragma: no cover - permission edge on some systems
        return True
    return True
