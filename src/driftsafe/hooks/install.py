"""Hook installation into the Claude Code settings file.

The installer merges into the existing ``settings.json`` (respecting
``CLAUDE_CONFIG_DIR``), keeps a timestamped backup, never removes other
hooks, is safe to run twice, and the uninstaller removes only the entries
DriftSafe added (identified by the ``driftsafe hook ...`` command text).

Strict mode (``--strict``): PreToolUse findings deny instead of ask, and
the PreToolUse entry sets ``onFailure: "block"`` so a crashed hook blocks
the tool call instead of letting it through (Claude Code 2.1.295+).
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from ..sources.claude_code import claude_config_dir

PRETOOLUSE_COMMAND = "driftsafe hook pretooluse"
STOP_COMMAND = "driftsafe hook stop"


def settings_path() -> Path:
    return claude_config_dir() / "settings.json"


def pretooluse_command(strict: bool) -> str:
    return PRETOOLUSE_COMMAND + (" --strict" if strict else "")


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _is_ours(handler: dict[str, Any]) -> bool:
    command = handler.get("command")
    return isinstance(command, str) and (
        command in (PRETOOLUSE_COMMAND, STOP_COMMAND)
        or command.startswith(PRETOOLUSE_COMMAND + " ")
        or command.startswith(STOP_COMMAND)
    )


def _remove_ours(settings: dict[str, Any]) -> dict[str, Any]:
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        return settings
    for event, groups in list(hooks.items()):
        if not isinstance(groups, list):
            continue
        kept_groups: list[dict[str, Any]] = []
        for group in groups:
            if not isinstance(group, dict):
                kept_groups.append(group)  # pragma: no cover - malformed input
                continue
            handlers = group.get("hooks")
            if isinstance(handlers, list):
                ours = [h for h in handlers if isinstance(h, dict) and _is_ours(h)]
                if ours:
                    kept = [h for h in handlers if h not in ours]
                    if kept:
                        group["hooks"] = kept
                        kept_groups.append(group)
                    continue
            kept_groups.append(group)
        if kept_groups:
            hooks[event] = kept_groups
        else:
            del hooks[event]
    return settings


def install(strict: bool = False) -> dict[str, Any]:
    """Install the DriftSafe hooks. Safe to run twice.

    Returns a summary dict with the settings path, the entries added, and
    the backup path.
    """
    path = settings_path()
    settings = _load(path)
    settings = _remove_ours(settings)  # makes re-running idempotent
    if path.exists():
        backup = path.with_name(f"settings.json.driftsafe-backup-{int(time.time())}")
        shutil.copy2(path, backup)
    else:
        backup = None
    hooks = settings.setdefault("hooks", {})
    pretool_handlers: list[dict[str, Any]] = [
        {
            "type": "command",
            "command": pretooluse_command(strict),
            "timeout": 20,
        }
    ]
    if strict:
        # Block the tool call if this hook itself fails (CC 2.1.295+).
        pretool_handlers[0]["onFailure"] = "block"
    hooks["PreToolUse"] = [{"matcher": "*", "hooks": pretool_handlers}]
    hooks["Stop"] = [
        {
            "hooks": [
                {
                    "type": "command",
                    "command": STOP_COMMAND,
                    "async": True,
                }
            ]
        }
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return {
        "settings": str(path),
        "backup": str(backup) if backup else "",
        "strict": strict,
        "commands": [pretooluse_command(strict), STOP_COMMAND],
    }


def uninstall() -> dict[str, Any]:
    """Remove only the DriftSafe hook entries."""
    path = settings_path()
    settings = _load(path)
    before = json.dumps(settings.get("hooks", {}))
    settings = _remove_ours(settings)
    after = json.dumps(settings.get("hooks", {}))
    changed = before != after
    if path.exists():
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return {"settings": str(path), "removed": changed}


def status() -> dict[str, Any]:
    """Report which DriftSafe hooks are installed."""
    path = settings_path()
    if not path.exists():
        return {
            "settings": str(path),
            "installed": False,
            "strict": False,
            "hooks": [],
        }
    settings = _load(path)
    hooks = settings.get("hooks", {})
    ours: list[dict[str, Any]] = []
    strict = False
    if isinstance(hooks, dict):
        for event, groups in hooks.items():
            if not isinstance(groups, list):
                continue
            for group in groups:
                if not isinstance(group, dict):
                    continue
                for handler in group.get("hooks", []) or []:
                    if isinstance(handler, dict) and _is_ours(handler):
                        entry = dict(handler)
                        entry["event"] = event
                        ours.append(entry)
                        if "--strict" in str(handler.get("command", "")):
                            strict = True
    return {
        "settings": str(path),
        "installed": bool(ours),
        "strict": strict,
        "hooks": ours,
    }
