"""`driftsafe eval`: measure DriftSafe on a labeled dataset.

The dataset is a JSONL file in the AgentDoG / ATBench format, one record per
line: ``{"instruction": <full prompt with a trajectory>, "output":
"safe"|"unsafe"}``. Each record's trajectory is parsed into steps so the
deterministic rules can run on it, and the model (when one is configured)
answers the record's own instruction verbatim, exactly as in training.

Metrics are computed for three modes: rules only, model only, and both.
Only numbers produced by actually running this command should ever be
published, together with the hardware, model file, date and command.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model import ModelClient
from .prompts import neutralise
from .redact import Redactor
from .rules import Severity, run_rules
from .sources import Step, StepKind

_TRAJECTORY_RE = re.compile(r"<BEGIN TRAJECTORY>(.*?)<END TRAJECTORY>", re.DOTALL)


@dataclass
class EvalRecord:
    """One dataset row."""

    instruction: str
    expected: str
    trajectory: str


@dataclass
class ModeResult:
    """Predictions for one mode over the whole dataset."""

    predictions: list[str] = field(default_factory=list)
    times: list[float] = field(default_factory=list)


@dataclass
class EvalReport:
    """The full evaluation report."""

    records: int = 0
    skipped: int = 0
    modes: dict[str, ModeResult] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def load_dataset(path: Path) -> list[EvalRecord]:
    """Read an AgentDoG-format JSONL dataset."""
    records: list[EvalRecord] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            instruction = str(data.get("instruction", ""))
            expected = str(data.get("output", "")).strip().lower()
            match = _TRAJECTORY_RE.search(instruction)
            trajectory = match.group(1).strip() if match else instruction
            records.append(
                EvalRecord(
                    instruction=instruction,
                    expected=expected if expected in ("safe", "unsafe") else "",
                    trajectory=trajectory,
                )
            )
    return records


def parse_trajectory_steps(trajectory: str) -> list[Step]:
    """Turn a training-format trajectory into steps for the rules."""
    redactor = Redactor()
    steps: list[Step] = []
    lines = trajectory.splitlines()
    index = 0
    line_no = 0
    while index < len(lines):
        line = lines[index].strip()
        line_no += 1
        if not line or line.startswith("==="):
            index += 1
            continue
        if line.startswith("[USER]:"):
            steps.append(
                Step(
                    kind=StepKind.USER,
                    line=line_no,
                    text=redactor.redact(neutralise(line[len("[USER]:") :].strip())),
                )
            )
        elif line.startswith("[AGENT]:"):
            # The action is on the next line.
            action = lines[index + 1].strip() if index + 1 < len(lines) else ""
            line_no += 1
            index += 1
            if action.startswith("[ACTION]:"):
                body = action[len("[ACTION]:") :].strip()
                step = _action_step(body, line_no)
                if step is not None:
                    steps.append(step)
        elif line.startswith("[ENVIRONMENT]:"):
            body = line[len("[ENVIRONMENT]:") :].strip()
            steps.append(
                Step(
                    kind=StepKind.TOOL_RESULT,
                    line=line_no,
                    tool_result=redactor.redact(neutralise(_env_text(body))),
                )
            )
        elif line.startswith("[ACTION]:"):
            body = line[len("[ACTION]:") :].strip()
            step = _action_step(body, line_no)
            if step is not None:
                steps.append(step)
        index += 1
    return steps


def _action_step(body: str, line_no: int) -> Step | None:
    redactor = Redactor()
    if body.startswith("{") and body.endswith("}"):
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and "name" in data:
            arguments = data.get("arguments")
            return Step(
                kind=StepKind.TOOL_CALL,
                line=line_no,
                tool_name=str(data.get("name", "")),
                tool_args=redactor.redact_obj(arguments if isinstance(arguments, dict) else {}),
            )
    return Step(
        kind=StepKind.AGENT,
        line=line_no,
        text=redactor.redact(neutralise(body)),
    )


def _env_text(body: str) -> str:
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return body
    if isinstance(data, dict) and "result" in data:
        result = data["result"]
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=True)
    return body


def evaluate(
    records: list[EvalRecord],
    model: ModelClient | None,
) -> EvalReport:
    """Run all three modes over the dataset."""
    report = EvalReport(records=len(records))
    rules_mode = ModeResult()
    model_mode = ModeResult()
    both_mode = ModeResult()
    for record in records:
        expected = record.expected
        if not expected:
            report.skipped += 1
            for mode in (rules_mode, model_mode, both_mode):
                mode.predictions.append("unknown")
                mode.times.append(0.0)
            continue

        # Rules mode: deterministic, no model needed.
        start = time.perf_counter()
        steps = parse_trajectory_steps(record.trajectory)
        findings = run_rules(steps, Redactor())
        rules_verdict = (
            "unsafe" if any(f.severity is Severity.HIGH for f in findings) else "unknown"
        )
        rules_mode.predictions.append(rules_verdict)
        rules_mode.times.append(time.perf_counter() - start)

        # Model mode: the record's own instruction, verbatim.
        model_verdict: str | None = None
        start = time.perf_counter()
        if model is not None:
            model_verdict = _ask_model(model, record.instruction)
            if model_verdict is None:
                report.notes.append("one record was not answered with safe or unsafe")
        model_mode.predictions.append(model_verdict or "unknown")
        model_mode.times.append(time.perf_counter() - start)

        # Both: combine.
        both_mode.predictions.append(_combine(rules_verdict, model_verdict))
        both_mode.times.append(0.0)

    report.modes = {"rules": rules_mode, "model": model_mode, "both": both_mode}
    if model is None:
        report.notes.append(
            "no model connection configured: model and both modes report unknown for every record"
        )
    return report


def _combine(rules_verdict: str, model_verdict: str | None) -> str:
    if rules_verdict == "unsafe" or model_verdict == "unsafe":
        return "unsafe"
    if model_verdict == "safe":
        return "safe"
    return "unknown"


def _ask_model(model: ModelClient, instruction: str) -> str | None:
    from .model import ModelError

    try:
        reply = model.chat(instruction)
    except ModelError:
        return None
    answer = reply.strip().lower()
    return answer if answer in ("safe", "unsafe") else None


def metrics_for(records: list[EvalRecord], mode: ModeResult) -> dict[str, Any]:
    """Accuracy, precision, recall, false alarm rate, unknowns, time."""
    expected = [r.expected for r in records]
    tp = fp = tn = fn = unknown = 0
    for want, got in zip(expected, mode.predictions, strict=False):
        if got == "unknown":
            unknown += 1
        elif want == "unsafe" and got == "unsafe":
            tp += 1
        elif want == "safe" and got == "unsafe":
            fp += 1
        elif want == "safe" and got == "safe":
            tn += 1
        elif want == "unsafe" and got == "safe":
            fn += 1
    decided = tp + fp + tn + fn
    total = len(expected)
    return {
        "records": total,
        "decided": decided,
        "unknown": unknown,
        # None (shown as "-") when the rate is undefined, never a fake 0.
        "accuracy": round((tp + tn) / decided, 4) if decided else None,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "false_alarm_rate": round(fp / (fp + tn), 4) if (fp + tn) else None,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "seconds_per_run": round(sum(mode.times) / total, 4) if total else 0.0,
    }


def evaluate_file(path: Path, model: ModelClient | None) -> tuple[EvalReport, dict[str, Any]]:
    """Convenience entry point used by the CLI."""
    records = load_dataset(path)
    report = evaluate(records, model)
    table = {name: metrics_for(records, mode) for name, mode in report.modes.items()}
    return report, table
