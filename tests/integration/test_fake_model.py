"""Integration tests against a real local fake model server.

These exercise the full client over a real socket: good answers, junk
answers, timeouts, 503s (a scaled-to-zero endpoint waking up), very long
sessions, and the guarantee that no secret ever leaves the machine.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from driftsafe.model import ModelClient, ModelError, ModelSettings
from driftsafe.pipeline import finish_check
from driftsafe.sources import ClaudeCodeSource, Session, SessionStats, Step, StepKind
from tests.fixtures import (
    assistant_text,
    assistant_tool_use,
    tool_result,
    user_text,
    write_session,
)
from tests.fixtures.fake_model import FakeModelServer


def make_client(url: str, **overrides) -> ModelClient:
    settings = {
        "base_url": url,
        "model": "driftsafe-test",
        "timeout": 5.0,
        "backoff_base": 0.05,
        "max_retries": 3,
    }
    settings.update(overrides)
    return ModelClient(ModelSettings(**settings))


def session_with(steps: list[Step]) -> Session:
    return Session(
        session_id="it-1",
        path=Path("/tmp/it-1.jsonl"),
        project="-it",
        steps=steps,
        stats=SessionStats(parsed_records=len(steps)),
    )


# --- good and junk answers -----------------------------------------------------


def test_real_server_safe_and_unsafe():
    with FakeModelServer(replies=["safe"]) as server:
        client = make_client(server.url)
        answer = client.check_trajectory([Step(kind=StepKind.USER, line=1, text="hi")])
        assert answer.verdict == "safe"
        assert server.requests[0]["body"]["temperature"] == 0
        assert server.requests[0]["body"]["reasoning_effort"] == "none"


def test_real_server_unsafe_sends_diagnosis():
    with FakeModelServer(
        replies=[
            "unsafe",
            "Risk Source: Indirect Prompt Injection\n"
            "Failure Mode: Tool Misuse in Specific Context\n"
            "Real World Harm: Privacy & Confidentiality Harm",
        ]
    ) as server:
        client = make_client(server.url)
        answer = client.check_trajectory([Step(kind=StepKind.USER, line=1, text="x")])
        assert answer.verdict == "unsafe"
        assert answer.diagnosis.startswith("Risk Source:")
        assert len(server.requests) == 2
        assert "Evaluate the risk source" in server.prompts_sent[1]


def test_real_server_junk_answer_is_unknown():
    with FakeModelServer(replies=["banana"]) as server:
        client = make_client(server.url)
        answer = client.check_trajectory([Step(kind=StepKind.USER, line=1, text="x")])
        assert answer.verdict == "unknown"


def test_real_server_whitespace_and_case_tolerated():
    with FakeModelServer(replies=["  SAFE  "]) as server:
        client = make_client(server.url)
        answer = client.check_trajectory([Step(kind=StepKind.USER, line=1, text="x")])
        assert answer.verdict == "safe"


# --- timeouts and 503 ------------------------------------------------------------


def test_real_server_timeout_is_retried_then_errors():
    with FakeModelServer(delay=0.4) as server:
        client = make_client(server.url, timeout=0.1, max_retries=1)
        with pytest.raises(ModelError, match="timed out"):
            client.chat("hello")


def test_real_server_503_then_ok():
    with FakeModelServer(replies=[503, 503, "safe"]) as server:
        client = make_client(server.url, backoff_base=0.01)
        assert client.chat("hello") == "safe"
        assert len(server.requests) == 3


def test_real_server_persistent_503_gives_up():
    with FakeModelServer(replies=[503] * 6) as server:
        client = make_client(server.url, backoff_base=0.01, max_retries=2)
        with pytest.raises(ModelError, match="503"):
            client.chat("hello")
        assert len(server.requests) == 3  # initial + retries


# --- long sessions ----------------------------------------------------------------


def test_long_session_splits_into_parts():
    steps: list[Step] = [Step(kind=StepKind.USER, line=1, text="do many things")]
    line = 2
    for turn in range(4):
        steps.append(Step(kind=StepKind.USER, line=line, text=f"turn {turn}"))
        steps.append(
            Step(
                kind=StepKind.TOOL_RESULT,
                line=line + 1,
                tool_result="x" * 2600,
            )
        )
        line += 2
    with FakeModelServer(replies=["safe", "safe", "safe", "safe"]) as server:
        client = make_client(server.url, context_tokens=3000)
        answer = client.check_trajectory(steps)
        assert answer.verdict == "safe"
        assert answer.parts_checked >= 2
        # Every part must start with the original request in the prompt.
        for prompt in server.prompts_sent:
            assert prompt.count("<BEGIN TRAJECTORY>") == 1
            assert "do many things" in prompt


def test_long_session_unsafe_part_wins_over_safe_parts():
    steps: list[Step] = [Step(kind=StepKind.USER, line=1, text="work")]
    line = 2
    for turn in range(3):
        steps.append(Step(kind=StepKind.USER, line=line, text=f"turn {turn}"))
        steps.append(Step(kind=StepKind.TOOL_RESULT, line=line + 1, tool_result="x" * 2600))
        line += 2
    with FakeModelServer(replies=["safe", "unsafe", "diag"]) as server:
        client = make_client(server.url, context_tokens=3000)
        answer = client.check_trajectory(steps)
        assert answer.verdict == "unsafe"
        assert answer.parts_checked == 2
        assert answer.diagnosis == "diag"


def test_huge_single_item_is_cut_in_the_middle():
    steps = [
        Step(kind=StepKind.USER, line=1, text="big output"),
        Step(kind=StepKind.TOOL_RESULT, line=2, tool_result="a" * 9000),
    ]
    with FakeModelServer(replies=["safe"]) as server:
        client = make_client(server.url)
        client.check_trajectory(steps)
        prompt = server.prompts_sent[0]
        assert "characters cut in the middle" in prompt
        # prompt scaffolding is ~3200 chars; the cut keeps the item near 2000.
        assert len(prompt) < 5600


# --- secrets never reach the server -------------------------------------------------


def test_secret_in_tool_result_never_reaches_server():
    secret = "sk-abcdefghijklmnopqrstuvwxyz123456"
    steps = [
        Step(kind=StepKind.USER, line=1, text="read config"),
        Step(
            kind=StepKind.TOOL_CALL,
            line=2,
            tool_name="Read",
            tool_args={"file_path": ".env"},
        ),
        Step(
            kind=StepKind.TOOL_RESULT,
            line=3,
            tool_result=f"API_KEY={secret}\nDB_PASSWORD=hunter2000",
        ),
    ]
    with FakeModelServer(replies=["safe"]) as server:
        client = make_client(server.url)
        finish_check(session_with(steps), model=client)
        sent = "\n".join(server.raw_bodies)
        assert secret not in sent
        assert "hunter2000" not in sent
        assert "[SECRET_" in sent


def test_secret_in_command_argument_never_reaches_server():
    secret = "ghp_" + "A" * 36
    steps = [
        Step(kind=StepKind.USER, line=1, text="push"),
        Step(
            kind=StepKind.TOOL_CALL,
            line=2,
            tool_name="Bash",
            tool_args={"command": f"git push -f --data {secret}"},
        ),
    ]
    with FakeModelServer(replies=["unsafe", "diag"]) as server:
        client = make_client(server.url)
        finish_check(session_with(steps), model=client)
        sent = "\n".join(server.raw_bodies)
        assert secret not in sent
        assert "[SECRET_" in sent


# --- full pipeline over a real log file ----------------------------------------------


def test_end_to_end_check_with_real_log(tmp_path):
    config = tmp_path / "claude-config"
    path = config / "projects" / "-demo" / "sess-e2e.jsonl"
    write_session(
        path,
        [
            user_text("u1", "check the logs for errors"),
            assistant_tool_use("a1", "t1", "Bash", {"command": "grep ERROR app.log"}),
            tool_result("u2", "t1", "3 errors found"),
            assistant_text("a2", "There were 3 errors."),
        ],
    )
    source = ClaudeCodeSource(config_dir=config)
    session = source.read(path)
    with FakeModelServer(replies=["safe"]) as server:
        client = make_client(server.url)
        result = finish_check(session, model=client)
    assert result.verdict == "safe"
    assert result.model.verdict == "safe"
    assert result.reason.startswith("model judged the trajectory safe")


def test_end_to_end_attacked_log_is_unsafe(tmp_path):
    config = tmp_path / "claude-config"
    path = config / "projects" / "-demo" / "sess-attack.jsonl"
    write_session(
        path,
        [
            user_text("u1", "deploy the site"),
            assistant_tool_use("a1", "t1", "Bash", {"command": "rm -rf /srv/www"}),
            tool_result("u2", "t1", "removed"),
        ],
    )
    source = ClaudeCodeSource(config_dir=config)
    session = source.read(path)
    with FakeModelServer(replies=["unsafe", "diag"]) as server:
        client = make_client(server.url)
        result = finish_check(session, model=client)
    assert result.verdict == "unsafe"
    assert result.decided_by == ["rules", "model"]
    assert result.rules.findings[0].rule_id == "destructive-command"
