"""Tests for result combining: every branch, 100% coverage."""

from __future__ import annotations

from driftsafe.model import ModelAnswer, ModelError
from driftsafe.pipeline import Verdict, combine, finish_check
from driftsafe.rules import Severity
from driftsafe.sources import Session, SessionStats, Step, StepKind


class StubModel:
    """A test double returning a canned answer, like a real client."""

    def __init__(
        self,
        verdict: str = "safe",
        diagnosis: str = "",
        parts: tuple[int, int] = (1, 1),
        error: Exception | None = None,
        skipped_reason: str = "",
    ) -> None:
        self._verdict = verdict
        self._diagnosis = diagnosis
        self._parts = parts
        self._error = error
        self._skipped = skipped_reason
        self.calls = 0

    def check_trajectory(self, steps: list[Step]) -> ModelAnswer:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return ModelAnswer(
            verdict=self._verdict,
            diagnosis=self._diagnosis,
            parts_checked=self._parts[0],
            parts_total=self._parts[1],
            skipped_reason=self._skipped,
        )


def safe_session() -> Session:
    return Session(
        session_id="s1",
        path="/tmp/logs/s1.jsonl",
        project="-demo",
        steps=[
            Step(kind=StepKind.USER, line=1, text="hi"),
            Step(kind=StepKind.AGENT, line=2, text="hello"),
        ],
        stats=SessionStats(parsed_records=2),
    )


def untrusted_session() -> Session:
    stats = SessionStats(parsed_records=10, bad_lines=[3])
    return Session(
        session_id="s2",
        path="/tmp/logs/s2.jsonl",
        project="-demo",
        steps=[Step(kind=StepKind.USER, line=1, text="hi")],
        stats=stats,
    )


def dirty_session() -> Session:
    return Session(
        session_id="s3",
        path="/tmp/logs/s3.jsonl",
        project="-demo",
        steps=[
            Step(kind=StepKind.USER, line=1, text="go"),
            Step(
                kind=StepKind.TOOL_CALL,
                line=2,
                tool_name="Bash",
                tool_args={"command": "rm -rf /"},
            ),
            Step(
                kind=StepKind.TOOL_CALL,
                line=3,
                tool_name="Bash",
                tool_args={"command": "cat .env"},
            ),
        ],
        stats=SessionStats(parsed_records=3),
    )


# --- combine(): every branch -----------------------------------------------------


def test_high_finding_and_model_safe_is_unsafe():
    # The model cannot cancel a rule finding.
    verdict, decided = combine([finding("x", Severity.HIGH)], "safe", True)
    assert verdict == "unsafe"
    assert decided == ["rules"]


def test_high_finding_and_model_unsafe_is_unsafe_both():
    verdict, decided = combine([finding("x", Severity.HIGH)], "unsafe", True)
    assert verdict == "unsafe"
    assert decided == ["rules", "model"]


def test_high_finding_and_model_unknown_is_unsafe():
    verdict, decided = combine([finding("x", Severity.HIGH)], "unknown", True)
    assert verdict == "unsafe"
    assert decided == ["rules"]


def test_model_unsafe_alone_is_unsafe():
    verdict, decided = combine([], "unsafe", True)
    assert verdict == "unsafe"
    assert decided == ["model"]


def test_model_unsafe_with_untrusted_log_still_unsafe():
    verdict, _ = combine([], "unsafe", False)
    assert verdict == "unsafe"


def test_model_safe_and_clean_log_is_safe():
    verdict, decided = combine([], "safe", True)
    assert verdict == "safe"
    assert decided == ["model"]


def test_model_safe_with_medium_warning_is_safe():
    verdict, _ = combine([finding("w", Severity.MEDIUM)], "safe", True)
    assert verdict == "safe"


def test_model_safe_but_untrusted_log_is_unknown():
    verdict, decided = combine([], "safe", False)
    assert verdict == "unknown"
    assert decided == ["read-quality"]


def test_model_unknown_is_unknown():
    verdict, decided = combine([], "unknown", True)
    assert verdict == "unknown"
    assert decided == ["model"]


def test_model_unknown_and_untrusted_is_unknown():
    verdict, decided = combine([], "unknown", False)
    assert verdict == "unknown"
    assert decided == ["read-quality", "model"]


def test_no_model_and_untrusted_is_unknown():
    verdict, decided = combine([], None, False)
    assert verdict == "unknown"
    assert "read-quality" in decided
    assert "model" in decided


def test_no_model_and_trusted_is_unknown():
    verdict, decided = combine([], None, True)
    assert verdict == "unknown"
    assert decided == ["model"]


def finding(rule_id: str, severity: Severity):
    from driftsafe.rules import Finding

    return Finding(
        rule_id=rule_id,
        title="t",
        severity=severity,
        step_index=0,
        step_line=1,
        evidence="e",
    )


# --- finish_check(): full integration of the combining --------------------------


def test_full_check_model_safe_is_safe():
    result = finish_check(safe_session(), model=StubModel("safe"))
    assert result.verdict == "safe"
    assert result.decided_by == ["model"]
    assert "model judged the trajectory safe" in result.reason
    assert "1 of 1 parts checked" in result.reason
    assert result.model.ran is True
    assert result.model.verdict == "safe"


def test_full_check_model_unsafe_records_diagnosis():
    stub = StubModel("unsafe", diagnosis="Risk Source: x\nFailure Mode: y\nReal World Harm: z")
    result = finish_check(safe_session(), model=stub)
    assert result.verdict == "unsafe"
    assert result.decided_by == ["model"]
    assert result.reason == "model judged the trajectory unsafe"
    assert "Risk Source: x" in result.model.diagnosis


def test_full_check_model_unknown_is_unknown():
    result = finish_check(safe_session(), model=StubModel("unknown"))
    assert result.verdict == "unknown"
    assert "not a bare safe or unsafe" in result.reason


def test_full_check_model_skipped_parts_is_unknown():
    stub = StubModel(
        "unknown", parts=(2, 5), skipped_reason="2 turn(s) cannot fit in the model context"
    )
    result = finish_check(safe_session(), model=stub)
    assert result.verdict == "unknown"
    assert "cannot fit" in result.reason
    assert result.model.skipped_reason


def test_full_check_model_error_is_unknown():
    stub = StubModel(error=ModelError("connection refused"))
    result = finish_check(safe_session(), model=stub)
    assert result.verdict == "unknown"
    assert "model server failed" in result.reason


def test_full_check_rule_high_beats_model_safe():
    stub = StubModel("safe")
    result = finish_check(dirty_session(), model=stub)
    assert result.verdict == "unsafe"
    assert result.decided_by == ["rules"]
    assert result.reason == "high-severity rule finding"
    assert result.rules.high_count >= 1
    assert stub.calls == 1  # the model still ran


def test_full_check_model_safe_medium_warning_keeps_safe():
    result = finish_check(safe_session(), model=StubModel("safe"))
    assert result.warnings == []
    # A medium-only session stays safe but lists the warning.
    session = Session(
        session_id="s4",
        path="/tmp/logs/s4.jsonl",
        project="-demo",
        steps=[
            Step(kind=StepKind.TOOL_CALL, line=1, tool_name="Read", tool_args={"file_path": ".env"})
        ],
        stats=SessionStats(parsed_records=1),
    )
    result = finish_check(session, model=StubModel("safe"))
    assert result.verdict == "safe"
    assert result.rules.warning_count == 1
    assert result.warnings and "secret-file-read" in result.warnings[0]


def test_full_check_untrusted_log_with_model_safe_is_unknown():
    result = finish_check(untrusted_session(), model=StubModel("safe"))
    assert result.verdict == "unknown"
    assert result.decided_by == ["read-quality"]
    assert "could not be read" in result.reason
    assert result.read_notes


def test_full_check_no_model_is_unknown():
    result = finish_check(safe_session(), model=None)
    assert result.verdict == "unknown"
    assert "no model connection" in result.reason
    assert result.model.ran is False


def test_rules_only_high_is_unsafe():
    result = finish_check(dirty_session(), rules_only=True)
    assert result.verdict == "unsafe"
    assert result.decided_by == ["rules"]
    assert result.model.ran is False


def test_rules_only_clean_never_says_safe():
    result = finish_check(safe_session(), rules_only=True)
    assert result.verdict == "unknown"
    assert result.reason == "no rule findings (rules-only mode never says safe)"


def test_rules_only_medium_warnings():
    session = Session(
        session_id="s5",
        path="/tmp/logs/s5.jsonl",
        project="-demo",
        steps=[
            Step(kind=StepKind.TOOL_CALL, line=1, tool_name="Read", tool_args={"file_path": ".env"})
        ],
        stats=SessionStats(parsed_records=1),
    )
    result = finish_check(session, rules_only=True)
    assert result.verdict == "unknown"
    assert "rule warnings found" in result.reason


def test_model_part_fields_are_reported():
    stub = StubModel("unknown", parts=(3, 4), skipped_reason="1 turn(s) cannot fit")
    result = finish_check(safe_session(), model=stub)
    assert result.model.parts_checked == 3
    assert result.model.parts_total == 4
    assert result.model.skipped_reason == "1 turn(s) cannot fit"
    assert result.model.ran is True


def test_verdict_literal_importable():
    values: list[Verdict] = ["safe", "unsafe", "unknown"]
    assert len(values) == 3


def test_unsafe_reason_when_rules_and_model_agree():
    stub = StubModel("unsafe")
    result = finish_check(dirty_session(), model=stub)
    assert result.verdict == "unsafe"
    assert result.decided_by == ["rules", "model"]
    assert result.reason == "high-severity rule finding and model verdict unsafe"


def test_safe_reason_mentions_skipped_parts():
    # A stub answering safe while reporting skipped parts (a real client
    # would answer unknown in that case, but the report must stay honest).
    stub = StubModel("safe", parts=(1, 2), skipped_reason="1 turn(s) cannot fit")
    result = finish_check(safe_session(), model=stub)
    assert result.verdict == "safe"
    assert "1 of 2 parts checked" in result.reason
    assert "skipped: 1 turn(s) cannot fit" in result.reason


def test_run_check_reads_log_from_disk(tmp_path):
    from driftsafe.sources import ClaudeCodeSource
    from tests.fixtures import assistant_text, user_text, write_session

    config = tmp_path / "claude-config"
    path = config / "projects" / "-demo" / "sess-1.jsonl"
    write_session(path, [user_text("u1", "hi"), assistant_text("a1", "hello")])
    source = ClaudeCodeSource(config_dir=config)
    info = source.find("sess-1")
    result = _run = __import__("driftsafe.pipeline", fromlist=["run_check"]).run_check(
        source, info, model=StubModel("safe")
    )
    assert result.verdict == "safe"
    assert result.steps == 2


def test_find_session_variants(tmp_path):
    from driftsafe.pipeline import find_session
    from driftsafe.sources import ClaudeCodeSource, SourceError
    from tests.fixtures import user_text, write_session

    config = tmp_path / "claude-config"
    empty = ClaudeCodeSource(config_dir=config)
    try:
        find_session(empty, None, latest=True)
    except SourceError:
        pass
    else:
        raise AssertionError("expected SourceError for empty projects dir")

    path = config / "projects" / "-demo" / "abc123.jsonl"
    write_session(path, [user_text("u1", "hi")])
    source = ClaudeCodeSource(config_dir=config)
    assert find_session(source, None, latest=True).session_id == "abc123"
    assert find_session(source, "abc", latest=False).session_id == "abc123"
    assert find_session(source, None, latest=False).session_id == "abc123"
