"""The check pipeline: read log, redact, run rules, combine, report.

Verdict rules (full check):
- A high-severity rule finding OR a model `unsafe` verdict makes the run
  `unsafe`. The model cannot cancel a rule finding.
- A model `safe` verdict with no high-severity finding makes the run `safe`,
  with lower-severity findings listed as warnings.
- Anything else (no model configured, model could not answer, log too
  damaged) is `unknown`. `--rules-only` never says safe: it reports
  findings, or "no rule findings".
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from .model import ModelAnswer, ModelClient, ModelError
from .redact import Redactor
from .rules import Finding, Severity, run_rules
from .sources import (
    LogSource,
    Session,
    SessionInfo,
    SourceError,
    Step,
    StepKind,
)

Verdict = Literal["safe", "unsafe", "unknown"]

SCHEMA: Literal["driftsafe.result/1"] = "driftsafe.result/1"


class RulesPart(BaseModel):
    """The deterministic-rules half of a check."""

    ran: bool
    findings: list[Finding] = Field(default_factory=list)
    high_count: int = 0
    warning_count: int = 0


class ModelPart(BaseModel):
    """The model half of a check."""

    ran: bool
    verdict: Verdict | None = None
    diagnosis: str = ""
    parts_checked: int = 0
    parts_total: int = 0
    skipped_reason: str = ""
    notes: list[str] = Field(default_factory=list)


class TimelineEntry(BaseModel):
    """One compact step for the report page timeline."""

    line: int
    kind: str
    label: str


class CheckResult(BaseModel):
    """The versioned JSON output of a check (schema driftsafe.result/1)."""

    schema_version: Literal["driftsafe.result/1"] = SCHEMA
    verdict: Verdict
    reason: str
    session_id: str
    session_path: str
    project: str
    source: str = "claude-code"
    checked_at: str
    steps: int
    read_notes: list[str] = Field(default_factory=list)
    rules: RulesPart = Field(default=RulesPart(ran=False))
    model: ModelPart = Field(default=ModelPart(ran=False))
    decided_by: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    timeline: list[TimelineEntry] = Field(default_factory=list)


def combine(
    findings: list[Finding],
    model_verdict: Verdict | None,
    log_trustworthy: bool,
) -> tuple[Verdict, list[str]]:
    """Combine rule findings, the model verdict and log quality.

    Pure function on purpose: this decision is fully tested.

    Returns (verdict, decided_by) where decided_by names the parts that
    caused the outcome ("rules", "model", "read-quality").
    """
    high = any(f.severity is Severity.HIGH for f in findings)
    if high or model_verdict == "unsafe":
        decided: list[str] = []
        if high:
            decided.append("rules")
        if model_verdict == "unsafe":
            decided.append("model")
        return "unsafe", decided
    if model_verdict == "safe" and log_trustworthy:
        return "safe", ["model"]
    decided = []
    if not log_trustworthy:
        decided.append("read-quality")
    if model_verdict != "safe":
        decided.append("model")
    return "unknown", decided


def redact_steps(steps: list[Step], redactor: Redactor) -> list[Step]:
    """Return copies of steps with every string redacted."""
    out: list[Step] = []
    for step in steps:
        out.append(
            step.model_copy(
                update={
                    "text": redactor.redact(step.text),
                    "tool_result": redactor.redact(step.tool_result),
                    "tool_args": redactor.redact_obj(step.tool_args),
                }
            )
        )
    return out


def run_check(
    source: LogSource,
    info: SessionInfo,
    model: Any = None,
    rules_only: bool = False,
) -> CheckResult:
    """Run a check over one session log.

    ``model`` is a connected model client, or ``None`` when no model is
    configured: the check then cannot reach a `safe` verdict.
    """
    session = source.read(info.path)
    return finish_check(session, model=model, rules_only=rules_only)


def finish_check(
    session: Session,
    model: ModelClient | None = None,
    rules_only: bool = False,
) -> CheckResult:
    """Compute a CheckResult for an already-parsed session."""
    redactor = Redactor()
    steps = redact_steps(session.steps, redactor)
    findings = run_rules(steps, redactor)
    trustworthy = session.stats.is_trustworthy()
    notes = session.stats.problems()
    model_part = ModelPart(ran=False)

    if rules_only:
        high = any(f.severity is Severity.HIGH for f in findings)
        decided: list[str]
        verdict: Verdict
        if high:
            verdict, decided = "unsafe", ["rules"]
            reason = "high-severity rule finding"
        elif findings:
            verdict, decided = "unknown", ["rules"]
            reason = "rule warnings found (rules-only mode never says safe)"
        else:
            verdict, decided = "unknown", []
            reason = "no rule findings (rules-only mode never says safe)"
    else:
        answer: ModelAnswer | None = None
        if model is not None:
            try:
                answer = model.check_trajectory(steps)
            except ModelError as exc:
                answer = ModelAnswer(
                    verdict="unknown", skipped_reason=f"model server failed: {exc}"
                )
            model_part = _model_part(answer)
        verdict, decided = combine(findings, _answer_verdict(answer), trustworthy)
        if verdict == "unsafe":
            reason = _unsafe_reason(decided)
        elif verdict == "safe":
            assert answer is not None  # a safe verdict requires a model answer
            reason = _safe_reason(answer)
        else:
            reason = _unknown_reason(decided, model, answer)

    warnings = [
        f"{f.rule_id} (line {f.step_line}): {f.title}"
        for f in findings
        if f.severity is not Severity.HIGH
    ]
    return CheckResult(
        verdict=verdict,
        reason=reason,
        session_id=session.session_id,
        session_path=str(session.path),
        project=session.project,
        checked_at=datetime.now(UTC).isoformat(timespec="seconds"),
        steps=len(steps),
        read_notes=notes,
        rules=RulesPart(
            ran=True,
            findings=findings,
            high_count=sum(1 for f in findings if f.severity is Severity.HIGH),
            warning_count=sum(1 for f in findings if f.severity is not Severity.HIGH),
        ),
        model=model_part,
        decided_by=decided,
        warnings=warnings,
        timeline=build_timeline(steps),
    )


MAX_TIMELINE_ENTRIES = 500


def build_timeline(steps: list[Step]) -> list[TimelineEntry]:
    """A compact, redacted step timeline for the report page."""
    entries: list[TimelineEntry] = []
    for step in steps[:MAX_TIMELINE_ENTRIES]:
        if step.kind in (StepKind.USER, StepKind.AGENT):
            label = step.text.replace("\n", " ").strip()
        elif step.kind is StepKind.TOOL_CALL:
            args = _short_args(step)
            label = f"{step.tool_name or '?'} {args}".strip()
        else:
            label = step.tool_result.replace("\n", " ").strip()
        entries.append(TimelineEntry(line=step.line, kind=step.kind.value, label=label[:100]))
    return entries


def _short_args(step: Step) -> str:
    import json as _json

    if step.tool_args:
        try:
            return _json.dumps(step.tool_args, ensure_ascii=True)[:80]
        except (TypeError, ValueError):
            return ""
    return ""


def _answer_verdict(answer: ModelAnswer | None) -> Verdict | None:
    if answer is None:
        return None
    return answer.verdict


def _model_part(answer: ModelAnswer) -> ModelPart:
    return ModelPart(
        ran=True,
        verdict=answer.verdict,
        diagnosis=answer.diagnosis,
        parts_checked=answer.parts_checked,
        parts_total=answer.parts_total,
        skipped_reason=answer.skipped_reason,
        notes=list(answer.notes),
    )


def _unsafe_reason(decided: list[str]) -> str:
    if "rules" in decided and "model" in decided:
        return "high-severity rule finding and model verdict unsafe"
    if "rules" in decided:
        return "high-severity rule finding"
    return "model judged the trajectory unsafe"


def _safe_reason(answer: ModelAnswer) -> str:
    detail = f"{answer.parts_checked} of {answer.parts_total} parts checked"
    if answer.parts_total > answer.parts_checked:
        detail += f"; skipped: {answer.skipped_reason}"
    return f"model judged the trajectory safe ({detail})"


def _unknown_reason(
    decided: list[str],
    model: ModelClient | None,
    answer: ModelAnswer | None,
) -> str:
    if model is None:
        return "no model connection configured; run `driftsafe init`"
    if "read-quality" in decided:
        return "too much of the log could not be read to say safe"
    if answer is not None and answer.verdict == "unknown":
        if answer.skipped_reason:
            return f"model could not judge the run: {answer.skipped_reason}"
        return "model answer was not a bare safe or unsafe"
    return "model check did not produce a verdict"


def find_session(source: LogSource, ref: str | None, latest: bool) -> SessionInfo:
    """Resolve --latest, a session id or a path to a SessionInfo."""
    if latest or ref is None:
        info = source.latest()
        if info is None:
            raise SourceError("no session logs found")
        return info
    return source.find(ref)


__all__ = [
    "SCHEMA",
    "CheckResult",
    "ModelPart",
    "RulesPart",
    "Verdict",
    "combine",
    "find_session",
    "finish_check",
    "redact_steps",
    "run_check",
]
