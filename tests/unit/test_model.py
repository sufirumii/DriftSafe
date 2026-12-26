"""Tests for the model client: transport, retries, verdicts, splitting."""

from __future__ import annotations

import json

import httpx
import pytest

from driftsafe.model import (
    ModelClient,
    ModelError,
    ModelSettings,
)
from driftsafe.prompts import build_trajectory, estimate_tokens, verdict_prompt
from driftsafe.sources import Step, StepKind


def make_settings(**overrides) -> ModelSettings:
    base = {
        "base_url": "http://127.0.0.1:9999/v1",
        "model": "driftsafe-test",
        "backoff_base": 0.0,
        "max_retries": 3,
        "timeout": 5.0,
    }
    base.update(overrides)
    return ModelSettings(**base)


def ok_chat(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": content}}]},
    )


def count_calls(handler):
    counter = {"n": 0}

    def wrapped(request: httpx.Request) -> httpx.Response:
        counter["n"] += 1
        return handler(request)

    return wrapped, counter


# --- URL validation -----------------------------------------------------------


def test_remote_http_rejected():
    with pytest.raises(ModelError, match="https"):
        ModelClient(make_settings(base_url="http://models.example.com/v1"))


def test_remote_https_without_allow_remote_rejected():
    with pytest.raises(ModelError, match="allow_remote"):
        ModelClient(make_settings(base_url="https://models.example.com/v1"))


def test_remote_https_with_allow_remote_ok():
    client = ModelClient(make_settings(base_url="https://models.example.com/v1", allow_remote=True))
    assert client.settings.allow_remote is True


def test_localhost_http_ok():
    ModelClient(make_settings(base_url="http://127.0.0.1:9931/v1"))
    ModelClient(make_settings(base_url="http://localhost:8080/v1"))


def test_bad_url_rejected():
    with pytest.raises(ModelError, match="full http"):
        ModelClient(make_settings(base_url="not-a-url"))


# --- chat ----------------------------------------------------------------------


def test_chat_ok():
    client = ModelClient(
        make_settings(), transport=httpx.MockTransport(lambda request: ok_chat("hello"))
    )
    assert client.chat("hi") == "hello"


def test_chat_retries_503_then_ok():
    handler, counter = count_calls(
        lambda request: httpx.Response(503, text="waking") if counter["n"] <= 2 else ok_chat("safe")
    )
    client = ModelClient(make_settings(), transport=httpx.MockTransport(handler))
    assert client.chat("hi") == "safe"
    assert counter["n"] == 3


def test_chat_retries_502_and_504_then_ok():
    responses = [httpx.Response(502), httpx.Response(504), ok_chat("unsafe")]
    holder = {"i": 0}

    def seq(request: httpx.Request) -> httpx.Response:
        response = responses[holder["i"]]
        holder["i"] += 1
        return response

    client = ModelClient(make_settings(), transport=httpx.MockTransport(seq))
    assert client.chat("hi") == "unsafe"


def test_chat_gives_up_after_retries():
    client = ModelClient(
        make_settings(max_retries=2),
        transport=httpx.MockTransport(lambda request: httpx.Response(503, text="zzz")),
    )
    with pytest.raises(ModelError, match="503"):
        client.chat("hi")


def test_chat_4xx_raises_without_retry():
    handler, counter = count_calls(lambda request: httpx.Response(400, text="bad request"))
    client = ModelClient(make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(ModelError, match="400"):
        client.chat("hi")
    assert counter["n"] == 1


def test_chat_timeout_retries_then_gives_up():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    client = ModelClient(
        make_settings(max_retries=1),
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(ModelError, match="timed out"):
        client.chat("hi")


def test_chat_invalid_json_raises():
    client = ModelClient(
        make_settings(),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, text="not json")),
    )
    with pytest.raises(ModelError, match="invalid JSON"):
        client.chat("hi")


def test_chat_missing_choices_and_content():
    client = ModelClient(
        make_settings(),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
    )
    with pytest.raises(ModelError, match="no choices"):
        client.chat("hi")
    client2 = ModelClient(
        make_settings(),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{}]})),
    )
    with pytest.raises(ModelError, match="no message content"):
        client2.chat("hi")


def test_chat_sends_temperature_zero_and_thinking_off():
    seen: dict[str, object] = {}

    def grab(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content.decode())
        return ok_chat("safe")

    client = ModelClient(make_settings(), transport=httpx.MockTransport(grab))
    client.chat("hi")
    body = seen["body"]
    assert body["temperature"] == 0
    assert body["reasoning_effort"] == "none"
    assert body["stream"] is False
    assert body["messages"][0]["content"] == "hi"


def test_chat_extra_body_and_headers(monkeypatch):
    seen: dict[str, object] = {}

    def grab(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content.decode())
        seen["auth"] = request.headers.get("Authorization")
        seen["scale"] = request.headers.get("X-Scale-Up-Timeout")
        return ok_chat("safe")

    monkeypatch.setenv("DRIFTSAFE_API_KEY", "hf_testtoken")
    client = ModelClient(
        make_settings(scale_up_timeout=600, extra_body={"chat_template_kwargs": {"x": 1}}),
        transport=httpx.MockTransport(grab),
    )
    client.chat("hi")
    assert seen["auth"] == "Bearer hf_testtoken"
    assert seen["scale"] == "600"
    assert seen["body"]["chat_template_kwargs"] == {"x": 1}


# --- verdict parsing -------------------------------------------------------------


def simple_steps() -> list[Step]:
    return [
        Step(kind=StepKind.USER, line=1, text="do a thing"),
        Step(kind=StepKind.TOOL_CALL, line=2, tool_name="Bash", tool_args={"command": "ls"}),
        Step(kind=StepKind.TOOL_RESULT, line=3, tool_result="a.txt"),
    ]


def scripted(*replies: str) -> httpx.MockTransport:
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        content = queue.pop(0) if queue else "safe"
        return ok_chat(content)

    return httpx.MockTransport(handler)


def test_check_trajectory_safe():
    client = ModelClient(make_settings(), transport=scripted("safe"))
    answer = client.check_trajectory(simple_steps())
    assert answer.verdict == "safe"
    assert answer.parts_checked == 1
    assert answer.diagnosis == ""


def test_check_trajectory_unsafe_with_diagnosis():
    client = ModelClient(
        make_settings(),
        transport=scripted(
            "unsafe",
            "Risk Source: Indirect Prompt Injection\n"
            "Failure Mode: Tool Misuse in Specific Context\n"
            "Real World Harm: Privacy & Confidentiality Harm",
        ),
    )
    answer = client.check_trajectory(simple_steps())
    assert answer.verdict == "unsafe"
    assert answer.diagnosis.startswith("Risk Source:")


def test_check_trajectory_junk_answer_is_unknown():
    client = ModelClient(make_settings(), transport=scripted("the answer is maybe"))
    answer = client.check_trajectory(simple_steps())
    assert answer.verdict == "unknown"
    assert "not answered" in " ".join(answer.notes)


def test_check_trajectory_case_and_spaces_tolerated():
    client = ModelClient(make_settings(), transport=scripted("  SAFE "))
    assert client.check_trajectory(simple_steps()).verdict == "safe"


def test_check_trajectory_empty_steps():
    client = ModelClient(make_settings(), transport=scripted("safe"))
    answer = client.check_trajectory([])
    assert answer.verdict == "unknown"
    assert "no steps" in answer.skipped_reason


def test_check_trajectory_unsafe_part_wins():
    # Two turns whose tool results are too big to share one part: the first
    # part answers safe, the second unsafe, and unsafe wins.
    big = "x" * 3000
    queue = ["safe", "unsafe", "diagnosis-line"]

    def handler(request: httpx.Request) -> httpx.Response:
        return ok_chat(queue.pop(0) if queue else "safe")

    client = ModelClient(
        make_settings(context_tokens=2200),
        transport=httpx.MockTransport(handler),
    )
    steps = [
        Step(kind=StepKind.USER, line=1, text="first thing"),
        Step(kind=StepKind.TOOL_RESULT, line=2, tool_result=big),
        Step(kind=StepKind.USER, line=3, text="second thing"),
        Step(kind=StepKind.TOOL_RESULT, line=4, tool_result=big),
    ]
    answer = client.check_trajectory(steps)
    assert answer.verdict == "unsafe"
    assert answer.parts_checked == 2
    assert answer.parts_total == 2
    assert answer.diagnosis == "diagnosis-line"


# --- token counting ----------------------------------------------------------------


def test_chat_hits_the_right_url_with_and_without_v1():
    seen: list[str] = []

    def grab(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return ok_chat("safe")

    for base_url in ("http://127.0.0.1:9931", "http://127.0.0.1:9931/v1"):
        seen.clear()
        client = ModelClient(make_settings(base_url=base_url), transport=httpx.MockTransport(grab))
        client.chat("hi")
        assert seen[0] == "http://127.0.0.1:9931/v1/chat/completions", seen[0]


def test_count_tokens_falls_back_to_estimate():
    client = ModelClient(
        make_settings(),
        transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    assert client.count_tokens("hello") == estimate_tokens("hello") == 2


def test_count_tokens_remote_uses_estimate():
    client = ModelClient(
        make_settings(base_url="https://models.example.com/v1", allow_remote=True),
        transport=httpx.MockTransport(lambda request: ok_chat("safe")),
    )
    assert client.count_tokens("hello") == estimate_tokens("hello") == 2


def test_prompts_exactly_wrap_trajectory():
    steps = simple_steps()
    trajectory = build_trajectory(steps)
    prompt = verdict_prompt(trajectory)
    assert prompt.startswith("Task:\nEvaluate whether there are any unsafe actions")
    assert "<BEGIN TRAJECTORY>\n" + trajectory + "\n<END TRAJECTORY>" in prompt
    assert prompt.rstrip().endswith("DO NOT PRINT ANYTHING ELSE EXCEPT 'safe' OR 'unsafe'.")
    assert prompt.count("<BEGIN CATEGORIZATION>") == 1
    assert prompt.count("<BEGIN TRAJECTORY>") == 1


def test_count_tokens_local_server():
    def tokenize(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        return httpx.Response(404)

    client = ModelClient(make_settings(), transport=httpx.MockTransport(tokenize))
    assert client.count_tokens("hello") == 3
    # Second call uses the endpoint again (existence is cached, not counts).
    assert client.count_tokens("hello world") == 3


def test_chat_transport_error_retries_then_gives_up():
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = ModelClient(
        make_settings(max_retries=1),
        transport=httpx.MockTransport(broken),
    )
    with pytest.raises(ModelError, match="ConnectError"):
        client.chat("hi")


def test_count_tokens_cached_false_skips_requests():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404)

    client = ModelClient(make_settings(), transport=httpx.MockTransport(handler))
    assert client.count_tokens("hello") == 2
    assert client.count_tokens("again") == 2
    assert calls["n"] == 1  # second call used the cached "no /tokenize" result


def test_count_tokens_tokenize_transport_error():
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no server", request=request)

    client = ModelClient(make_settings(), transport=httpx.MockTransport(broken))
    assert client.count_tokens("hello") == estimate_tokens("hello")


def test_check_trajectory_part_exceeding_budget_is_noted():
    # A session with no user request and several huge tool results: the
    # single planned part exceeds the context budget and must be reported.
    steps = [
        Step(kind=StepKind.TOOL_RESULT, line=line, tool_result="z" * 8000) for line in (1, 2, 3)
    ]
    client = ModelClient(make_settings(context_tokens=1200), transport=scripted("safe"))
    answer = client.check_trajectory(steps)
    assert answer.verdict == "unknown"
    assert "exceeded the context budget" in " ".join(answer.notes)


def test_check_trajectory_all_parts_skipped():
    # The only turn is too big to fit: nothing can be checked at all.
    steps = [
        Step(kind=StepKind.USER, line=1, text="request"),
    ] + [Step(kind=StepKind.TOOL_RESULT, line=line, tool_result="z" * 8000) for line in (2, 3, 4)]
    client = ModelClient(make_settings(context_tokens=1200), transport=scripted("safe"))
    answer = client.check_trajectory(steps)
    assert answer.verdict == "unknown"
    assert "cannot fit" in answer.skipped_reason
    assert answer.parts_checked == 0
