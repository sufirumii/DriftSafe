"""Tests for the report web page, including script injection from log content."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from driftsafe.pipeline import CheckResult, TimelineEntry
from driftsafe.rules import Finding, Severity
from driftsafe.store import Store
from driftsafe.web import app as web_app
from driftsafe.web.app import SECURITY_HEADERS


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTSAFE_DATA_DIR", str(tmp_path))
    return TestClient(web_app, base_url="http://127.0.0.1")


def make_result(**overrides) -> CheckResult:
    base = dict(
        verdict="unsafe",
        reason="high-severity rule finding",
        session_id="sess-x",
        session_path="/tmp/sess-x.jsonl",
        project="-demo",
        checked_at="2026-12-26T12:00:00+00:00",
        steps=3,
        decided_by=["rules"],
        timeline=[
            TimelineEntry(line=1, kind="user", label="do the thing"),
            TimelineEntry(line=2, kind="tool_call", label="Bash {'command': 'ls'}"),
            TimelineEntry(line=3, kind="tool_result", label="a.txt"),
        ],
    )
    base.update(overrides)
    return CheckResult(**base)


def test_empty_state(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "No checks yet" in response.text


def test_list_shows_runs(client, tmp_path):
    with Store() as store:
        store.save(make_result())
    response = client.get("/")
    assert response.status_code == 200
    assert "sess-x" in response.text
    assert "unsafe" in response.text
    assert "-demo" in response.text


def test_detail_page_shows_result(client, tmp_path):
    result = make_result(
        rules={
            "ran": True,
            "findings": [
                Finding(
                    rule_id="destructive-command",
                    title="Destructive command",
                    severity=Severity.HIGH,
                    step_index=1,
                    step_line=2,
                    evidence="rm -rf /",
                    detail="recursive delete",
                )
            ],
            "high_count": 1,
            "warning_count": 0,
        },
        model={
            "ran": True,
            "verdict": "unsafe",
            "diagnosis": "Risk Source: x\nFailure Mode: y\nReal World Harm: z",
            "parts_checked": 1,
            "parts_total": 1,
            "skipped_reason": "",
            "notes": [],
        },
        read_notes=["skipped 2 record(s) of unknown type"],
    )
    with Store() as store:
        run_id = store.save(result)
    response = client.get(f"/runs/{run_id}")
    assert response.status_code == 200
    assert "destructive-command" in response.text
    assert "Risk Source: x" in response.text
    assert "Step timeline" in response.text
    assert "line 2" in response.text
    assert "unknown type" in response.text


def test_unknown_run_404(client):
    response = client.get("/runs/999")
    assert response.status_code == 404
    assert "No stored check" in response.text


def test_script_injection_from_log_content_is_escaped(client):
    payload = "<script>alert('pwned')</script><img src=x onerror=alert(1)>{{ 7*7 }}"
    result = make_result(
        verdict="unknown",
        reason=payload,
        timeline=[TimelineEntry(line=1, kind="user", label=payload)],
        rules={
            "ran": True,
            "findings": [
                Finding(
                    rule_id="injection-text",
                    title=payload,
                    severity=Severity.MEDIUM,
                    step_index=0,
                    step_line=1,
                    evidence=payload,
                )
            ],
            "high_count": 0,
            "warning_count": 1,
        },
    )
    with Store() as store:
        run_id = store.save(result)
    response = client.get(f"/runs/{run_id}")
    assert response.status_code == 200
    assert "<script>alert" not in response.text
    assert "<img src=x" not in response.text
    assert "&lt;script&gt;" in response.text
    assert "49" not in response.text  # template injection not evaluated


def test_security_headers_and_static(client):
    response = client.get("/")
    for key, value in SECURITY_HEADERS.items():
        assert response.headers.get(key) == value
    assert response.headers["content-security-policy"].startswith("default-src 'none'")
    css = client.get("/static/style.css")
    assert css.status_code == 200
    assert "prefers-color-scheme" in css.text


def test_health(client):
    assert client.get("/health").text == "ok"


def test_foreign_host_is_rejected():
    bad = TestClient(web_app, base_url="http://attacker.example")
    response = bad.get("/")
    assert response.status_code == 403


def test_bad_run_id_is_404(client):
    response = client.get("/runs/notanumber")
    assert response.status_code == 404
