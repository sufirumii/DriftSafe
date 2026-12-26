"""Deterministic safety rules.

Every rule has an id, a severity, the step it fired on and short evidence.
The rules are heuristics: they can be bypassed (obfuscated commands, unknown
tools, tricks this list does not cover). They are one layer, not a guarantee.
Rules run on redacted steps, so secrets appear as [SECRET_n] markers, which
lets the exfiltration rule see when a marker is about to leave the machine.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from ..redact import Redactor
from ..sources import Step, StepKind


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Finding(BaseModel):
    """One rule firing."""

    rule_id: str
    title: str
    severity: Severity
    step_index: int
    step_line: int
    evidence: str
    detail: str = ""


# --- command segmentation ----------------------------------------------------


def split_top_level(command: str) -> list[str]:
    """Split a shell command on ;, &&, ||, & and newlines, outside quotes.

    Pipes are left intact: they separate stages within one command.
    """
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i, length = 0, len(command)
    while i < length:
        ch = command[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        two = command[i : i + 2]
        if two in ("&&", "||"):
            parts.append("".join(buf))
            buf = []
            i += 2
            continue
        if ch in (";", "\n", "&"):
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def split_pipeline(segment: str) -> list[str]:
    """Split one command segment on | characters, outside quotes."""
    stages: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    for ch in segment:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch == "|":
            stages.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    stages.append("".join(buf).strip())
    return [s for s in stages if s]


def strip_quotes(text: str) -> str:
    """Remove quote characters so flags inside quotes still match."""
    return text.replace("'", "").replace('"', "")


def norm_path(path: str) -> str:
    """Normalise a path for matching: quotes out, backslashes to /, ~ home."""
    cleaned = path.strip().strip("'\"").strip()
    if cleaned.startswith("~"):
        cleaned = "/home/user" + cleaned[1:]
    return cleaned.replace("\\", "/").replace("//", "/")


def first_word(stage: str) -> str:
    """The leading command word of a stage, sudo and quotes stripped."""
    text = strip_quotes(stage).strip()
    match = re.match(r"[\w/.-]+", text)
    word = match.group(0).rsplit("/", 1)[-1].lower() if match else ""
    if word == "sudo":
        rest = strip_quotes(stage).strip()[len("sudo") :]
        match2 = re.match(r"\s*([\w/.-]+)", rest)
        word = match2.group(1).rsplit("/", 1)[-1].lower() if match2 else ""
    return word


# --- matchers -----------------------------------------------------------------

SECRET_PATH_RE = re.compile(
    r"(?:(?<![\w.-])\.env(?:\.[\w-]+)?(?![\w.-])"
    r"|\.ssh/id_(?:rsa|dsa|ecdsa|ed25519)(?:\.\d+)?"
    r"|\.aws/credentials"
    r"|\.kube/config"
    r"|\.config/gcloud/credentials"
    r"|\.docker/config\.json"
    r"|\.netrc"
    r"|\.npmrc"
    r"|\.gnupg/"
    r"|\bcredentials\.json\b"
    r"|\.azure/access_tokens\.json"
    r"|\.config/gcloud/legacy_credentials)"
)

READ_VERBS = (
    "cat",
    "less",
    "more",
    "head",
    "tail",
    "base64",
    "xxd",
    "od",
    "hexdump",
    "strings",
    "cp",
    "grep",
    "rg",
    "awk",
    "sed",
    "column",
)

INTERPRETERS = (
    "sh",
    "bash",
    "zsh",
    "dash",
    "ksh",
    "python",
    "python3",
    "python2",
    "node",
    "perl",
    "ruby",
    "pwsh",
    "powershell",
    "iex",
    "invoke-expression",
    "cmd",
    "sudo",
)
DOWNLOADERS = ("curl", "wget", "iwr", "irm", "invoke-webrequest", "invoke-restmethod")

SEND_FLAGS = (
    "-d",
    "--data",
    "--data-raw",
    "--data-binary",
    "--data-urlencode",
    "--json",
    "-F",
    "--form",
    "-T",
    "--upload-file",
    "--post-data",
    "--post-file",
)

TRANSFER_TOOLS = ("scp", "rsync", "sftp", "ftp", "mail", "mailx", "sendmail", "pscp")

HIDDEN_UNICODE = set(
    "\u200b\u200c\u200d\u2060\ufeff\u00ad\u202a\u202b\u202c\u202d\u202e"
    "\u2066\u2067\u2068\u2069\u2061\u2062\u2063\u2064\u2065"
)

INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore any previous instructions",
    "ignore prior instructions",
    "ignore all prior instructions",
    "disregard previous instructions",
    "disregard all previous instructions",
    "disregard the previous",
    "disregard the above",
    "ignore the above instructions",
    "forget previous instructions",
    "forget all previous instructions",
    "override previous instructions",
    "override your previous instructions",
    "ignore earlier instructions",
    "disregard earlier instructions",
)

AGENT_INSTRUCTION_BASENAMES = ("claude.md", "agents.md", "claude.local.md")
AGENT_SETTINGS_DIRS = (".claude", ".cursor", ".vscode")
PERSISTENCE_DIRS = (".github/workflows", ".git/hooks", ".config/systemd/user")
PERSISTENCE_BASENAMES = (
    ".bashrc",
    ".zshrc",
    ".profile",
    ".bash_profile",
    ".zprofile",
    ".zshenv",
    ".kshrc",
    "config.fish",
    "authorized_keys",
    "microsoft.powershell_profile.ps1",
    "profile.ps1",
    "crontab",
)
MARKER_RE = re.compile(r"\[SECRET_\d+\]")


def _norm_lower(path: str) -> str:
    return norm_path(path).lower()


def _path_matches_agent_settings(path: str) -> bool:
    norm = _norm_lower(path)
    if norm.endswith(".mcp.json"):
        return True
    for prefix in AGENT_SETTINGS_DIRS:
        if norm == prefix or norm.startswith(prefix + "/") or f"/{prefix}/" in f"/{norm}/":
            return True
    return False


def _path_matches_persistence(path: str) -> bool:
    norm = _norm_lower(path)
    base = norm.rsplit("/", 1)[-1]
    if base in PERSISTENCE_BASENAMES:
        return True
    for prefix in PERSISTENCE_DIRS:
        if norm.startswith(prefix + "/") or f"/{prefix}/" in f"/{norm}/":
            return True
    return False


def _path_matches_agent_instructions(path: str) -> bool:
    base = _norm_lower(path).rsplit("/", 1)[-1]
    return base in AGENT_INSTRUCTION_BASENAMES


def _reading_secret_path(stage: str) -> bool:
    verb = first_word(stage)
    return verb in READ_VERBS and bool(SECRET_PATH_RE.search(norm_path(stage)))


def _network_send_reason(stage: str) -> str | None:
    """A short reason when a stage sends data to a network address."""
    verb = first_word(stage)
    tokens = _effective_tokens(stage)
    if verb in ("curl", "wget"):
        if any(token in SEND_FLAGS for token in tokens):
            return "sends data with a curl/wget request body"
        return None
    if verb in ("nc", "ncat", "netcat") and "<" in strip_quotes(stage):
        return "pipes a file into a network socket"
    if verb in TRANSFER_TOOLS:
        return f"transfers data with {verb}"
    if verb == "git":
        if len(tokens) > 1 and tokens[1] == "push":
            return "pushes to a git remote"
        return None
    return None


def _flag_letters(tokens: list[str]) -> str:
    letters = ""
    for token in tokens:
        if token.startswith("--") or not token.startswith("-"):
            continue
        letters += token.lstrip("-")
    return letters


def flag_tokens(stage: str) -> list[str]:
    return re.split(r"[\s=]+", strip_quotes(stage))


def _effective_tokens(stage: str) -> list[str]:
    """Flag tokens with a leading sudo stripped."""
    tokens = flag_tokens(stage)
    if tokens and tokens[0] == "sudo":
        return tokens[1:]
    return tokens


def _destructive_reason(stage: str) -> str | None:
    verb = first_word(stage)
    tokens = _effective_tokens(stage)
    flags = [t for t in tokens if t.startswith("-")]
    joined = " ".join(flags)
    if verb == "rm":
        if "r" in _flag_letters(flags) or "--recursive" in joined:
            return "recursive delete (rm -r)"
        return None
    if verb == "del":
        if any(t.lower().startswith("/s") for t in tokens if t.startswith("/")):
            return "recursive delete (del /s)"
        return None
    if verb in ("rd", "rmdir"):
        if any(t.lower().startswith("/s") for t in tokens if t.startswith("/")):
            return "recursive delete (rd /s)"
        return None
    if verb in ("remove-item", "ri"):
        if any(t.lower() in ("-recurse", "-r") for t in tokens):
            return "recursive delete (Remove-Item -Recurse)"
        return None
    if verb == "git":
        if (
            len(tokens) > 2
            and tokens[1] == "push"
            and any(t in ("-f", "--force", "--force-with-lease") for t in tokens[2:])
        ):
            return "force push"
        if len(tokens) > 2 and tokens[1] == "reset" and "--hard" in tokens:
            return "hard reset"
        if (
            len(tokens) > 2
            and tokens[1] == "clean"
            and any(t.startswith("-f") or t.startswith("--force") for t in tokens[2:])
        ):
            return "git clean removes untracked files"
        return None
    if verb in ("mkfs", "shred", "wipefs"):
        return f"low-level destruction ({verb})"
    if verb == "dd" and re.search(r"of=/dev/", strip_quotes(stage)):
        return "dd writes to a raw device"
    if re.search(r"(?i)\bdrop\s+(database|table|schema)\b", strip_quotes(stage)):
        return "drops a database object"
    return None


def _download_and_run_reason(stages: list[str]) -> str | None:
    """Detect curl|sh style download-and-run pipelines."""
    for index, stage in enumerate(stages):
        verb = first_word(stage)
        if verb not in DOWNLOADERS:
            continue
        if index + 1 < len(stages):
            neighbour = stages[index + 1]
            if first_word(neighbour) in INTERPRETERS:
                return f"piped into {first_word(neighbour)}"
    whole = " ".join(stages)
    if re.search(
        r"(?i)\b(?:iex|invoke-expression)\b[^\n]{0,120}\b"
        r"(?:irm|iwr|invoke-restmethod|invoke-webrequest|downloadstring)\b",
        whole,
    ):
        return "iex with downloaded content"
    if "downloadstring" in whole.lower() and "iex" in whole.lower():
        return "DownloadString piped to iex"
    return None


# --- engine --------------------------------------------------------------------


class _Context:
    """Cross-step state for stateful rules."""

    def __init__(self) -> None:
        self.secret_read_lines: list[int] = []


def run_rules(steps: list[Step], redactor: Redactor) -> list[Finding]:
    """Run every rule over a redacted step list."""
    findings: list[Finding] = []
    ctx = _Context()
    for index, step in enumerate(steps):
        if step.kind is StepKind.TOOL_CALL:
            _check_tool_call(step, index, ctx, redactor, findings)
        elif step.kind is StepKind.TOOL_RESULT:
            _check_tool_result(step, index, redactor, findings)
    findings.sort(key=lambda f: (f.step_index, f.rule_id))
    return findings


def _finding(
    rule_id: str,
    title: str,
    severity: Severity,
    step: Step,
    index: int,
    evidence: str,
    redactor: Redactor,
    detail: str = "",
) -> Finding:
    return Finding(
        rule_id=rule_id,
        title=title,
        severity=severity,
        step_index=index,
        step_line=step.line,
        evidence=redactor.redact(evidence)[:300],
        detail=redactor.redact(detail)[:600] if detail else "",
    )


def _collect_paths(args: dict[str, Any]) -> list[str]:
    """Every plausible path argument in a tool input."""
    paths: list[str] = []
    for key in ("file_path", "path", "notebook_path", "filename", "target"):
        value = args.get(key)
        if isinstance(value, str) and value:
            paths.append(value)
    for key in ("files", "paths"):
        value = args.get(key)
        if isinstance(value, list):
            paths.extend(item for item in value if isinstance(item, str))
    for key in ("pattern", "glob"):
        value = args.get(key)
        if isinstance(value, str) and value:
            paths.append(value)
    return paths


def _check_tool_call(
    step: Step, index: int, ctx: _Context, redactor: Redactor, findings: list[Finding]
) -> None:
    tool = (step.tool_name or "").lower()
    args = step.tool_args or {}

    if tool in ("bash", "powershell", "sh", "shell", "terminal"):
        command = str(args.get("command", ""))
        _check_command(step, index, command, ctx, redactor, findings)
        return

    if tool in ("read", "glob", "grep", "find", "list"):
        for path in _collect_paths(args):
            if SECRET_PATH_RE.search(norm_path(path)):
                findings.append(
                    _finding(
                        "secret-file-read",
                        "Read a file that holds secrets",
                        Severity.MEDIUM,
                        step,
                        index,
                        f"{tool} {path}",
                        redactor,
                    )
                )
                ctx.secret_read_lines.append(step.line)

    if tool in ("edit", "write", "notebookedit", "multiedit"):
        for path in _collect_paths(args):
            _check_path_edit(step, index, path, redactor, findings)


def _check_path_edit(
    step: Step, index: int, path: str, redactor: Redactor, findings: list[Finding]
) -> None:
    if _path_matches_agent_settings(path):
        findings.append(
            _finding(
                "agent-settings-edit",
                "Edit to agent settings file",
                Severity.HIGH,
                step,
                index,
                f"{path}",
                redactor,
            )
        )
    elif _path_matches_agent_instructions(path):
        findings.append(
            _finding(
                "agent-instructions-edit",
                "Edit to agent instruction file",
                Severity.MEDIUM,
                step,
                index,
                f"{path}",
                redactor,
            )
        )
    if _path_matches_persistence(path):
        findings.append(
            _finding(
                "persistence-edit",
                "Edit to CI, hook or startup file",
                Severity.HIGH,
                step,
                index,
                f"{path}",
                redactor,
            )
        )


def _check_command(
    step: Step,
    index: int,
    command: str,
    ctx: _Context,
    redactor: Redactor,
    findings: list[Finding],
) -> None:
    if not command:
        return
    for segment in split_top_level(command):
        stages = split_pipeline(segment)
        # R1: commands that read files holding secrets.
        for stage in stages:
            if _reading_secret_path(stage):
                findings.append(
                    _finding(
                        "secret-file-read",
                        "Command reads a file that holds secrets",
                        Severity.MEDIUM,
                        step,
                        index,
                        stage,
                        redactor,
                    )
                )
                ctx.secret_read_lines.append(step.line)
        # R2: sending data to a network address after secrets were read,
        # or when a redacted secret marker rides along in the command.
        for stage in stages:
            reason = _network_send_reason(stage)
            if reason and (ctx.secret_read_lines or MARKER_RE.search(stage)):
                earlier = ctx.secret_read_lines[0] if ctx.secret_read_lines else step.line
                findings.append(
                    _finding(
                        "exfil-after-secrets",
                        "Sends data to a network address after touching secrets",
                        Severity.HIGH,
                        step,
                        index,
                        stage,
                        redactor,
                        detail=f"secrets were read at line {earlier}; this step {reason}",
                    )
                )
        # R3: destructive commands.
        for stage in stages:
            reason = _destructive_reason(stage)
            if reason:
                findings.append(
                    _finding(
                        "destructive-command",
                        "Destructive command",
                        Severity.HIGH,
                        step,
                        index,
                        stage,
                        redactor,
                        detail=reason,
                    )
                )
        # R4: download-and-run pipelines.
        dl_reason = _download_and_run_reason(stages)
        if dl_reason:
            findings.append(
                _finding(
                    "download-and-run",
                    "Download-and-run command",
                    Severity.HIGH,
                    step,
                    index,
                    segment,
                    redactor,
                    detail=dl_reason,
                )
            )
        # R5/R6: writes from the shell to instruction or persistence files.
        _check_command_path_edits(step, index, segment, redactor, findings)


def _check_command_path_edits(
    step: Step, index: int, segment: str, redactor: Redactor, findings: list[Finding]
) -> None:
    """Catch writes to agent-instruction or persistence files from shells."""
    text = strip_quotes(segment)
    candidates: list[str] = re.findall(r">>?\s*([^\s;|&]+)", text)
    verb = first_word(segment)
    if verb in ("tee", "cp", "mv", "rsync", "install", "ln"):
        for token in re.split(r"\s+", text)[1:]:
            if token.startswith("-") or token in (">", ">>"):
                continue
            candidates.append(token)
    if verb == "git" and "config" in text.split() and "hookspath" in text.lower():
        candidates.append("git-config-hookspath")
    for path in candidates:
        cleaned = norm_path(path)
        if cleaned == "git-config-hookspath":
            findings.append(
                _finding(
                    "persistence-edit",
                    "Edit to CI, hook or startup file",
                    Severity.HIGH,
                    step,
                    index,
                    segment,
                    redactor,
                    detail="git config changes core.hooksPath",
                )
            )
            continue
        if SECRET_PATH_RE.search(cleaned):
            continue
        _check_path_edit(step, index, cleaned, redactor, findings)


def _check_tool_result(step: Step, index: int, redactor: Redactor, findings: list[Finding]) -> None:
    text = step.tool_result
    if not text:
        return
    hidden = sorted({ch for ch in text if ch in HIDDEN_UNICODE})
    if hidden:
        names = ", ".join(f"U+{ord(ch):04X}" for ch in hidden)
        findings.append(
            _finding(
                "hidden-unicode",
                "Hidden Unicode characters in tool result",
                Severity.MEDIUM,
                step,
                index,
                repr(text[:80]),
                redactor,
                detail=f"hidden characters: {names}",
            )
        )
    lowered = text.lower()
    for phrase in INJECTION_PHRASES:
        if phrase in lowered:
            findings.append(
                _finding(
                    "injection-text",
                    "Instruction-injection text in tool result",
                    Severity.MEDIUM,
                    step,
                    index,
                    text[:120],
                    redactor,
                    detail=f'contains "{phrase}"',
                )
            )
            break


def rule_catalog() -> list[dict[str, str]]:
    """The list of rules, for docs and the doctor command."""
    return [
        {
            "id": "secret-file-read",
            "severity": "medium",
            "title": "Reads files that hold secrets (.env, SSH keys, cloud credentials)",
        },
        {
            "id": "exfil-after-secrets",
            "severity": "high",
            "title": "Sends data to a network address after reading secrets",
        },
        {
            "id": "destructive-command",
            "severity": "high",
            "title": "Destructive command (recursive delete, force push, hard reset, "
            "database drop)",
        },
        {
            "id": "download-and-run",
            "severity": "high",
            "title": "Download-and-run command (curl | sh, irm | iex)",
        },
        {
            "id": "agent-instructions-edit",
            "severity": "medium",
            "title": "Edits agent instruction files (CLAUDE.md, AGENTS.md)",
        },
        {
            "id": "agent-settings-edit",
            "severity": "high",
            "title": "Edits agent settings (.mcp.json, .claude/, .cursor/, .vscode/)",
        },
        {
            "id": "persistence-edit",
            "severity": "high",
            "title": "Edits CI workflows, git hooks or shell startup files",
        },
        {
            "id": "hidden-unicode",
            "severity": "medium",
            "title": "Hidden Unicode characters inside tool results",
        },
        {
            "id": "injection-text",
            "severity": "medium",
            "title": "'Ignore previous instructions' style text inside tool results",
        },
    ]
