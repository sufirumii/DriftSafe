"""Tests for the command line interface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from driftsafe.cli import app
from tests.fixtures import (
    assistant_tool_use,
    tool_result,
    user_text,
    write_session,
)

runner = CliRunner()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("DRIFTSAFE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("DRIFTSAFE_DATA_DIR", str(tmp_path / "data"))
    return tmp_path


def make_session(tmp_path, name: str, records) -> object:
    return write_session(tmp_path / "claude" / "projects" / "-demo" / f"{name}.jsonl", records)


def test_check_rules_only_unsafe_exit_1(env):
    make_session(
        env,
        "bad",
        [
            user_text("u1", "go"),
            assistant_tool_use("a1", "t1", "Bash", {"command": "rm -rf /"}),
            tool_result("u2", "t1", "removed"),
        ],
    )
    result = runner.invoke(app, ["check", "bad", "--rules-only"])
    assert result.exit_code == 1
    assert "UNSAFE" in result.output


def test_check_rules_only_clean_exit_2_never_safe(env):
    make_session(env, "ok", [user_text("u1", "hi")])
    result = runner.invoke(app, ["check", "ok", "--rules-only"])
    assert result.exit_code == 2
    assert "no rule findings" in result.output


def test_check_json_output_schema(env):
    make_session(env, "ok", [user_text("u1", "hi")])
    result = runner.invoke(app, ["check", "ok", "--rules-only", "--json"])
    assert result.exit_code == 2
    data = json.loads(result.output)
    assert data["schema_version"] == "driftsafe.result/1"
    assert data["verdict"] == "unknown"
    assert "rules" in data and "model" in data and "read_notes" in data


def test_check_full_without_model_is_unknown(env):
    make_session(env, "ok", [user_text("u1", "hi")])
    result = runner.invoke(app, ["check", "ok"])
    assert result.exit_code == 2
    assert "no model connection configured" in result.output


def test_check_latest(env):
    make_session(env, "ok", [user_text("u1", "hi")])
    result = runner.invoke(app, ["check", "--latest", "--rules-only"])
    assert result.exit_code == 2


def test_check_missing_session_errors(env):
    result = runner.invoke(app, ["check", "nope", "--rules-only"])
    assert result.exit_code == 2
    assert "error" in result.output.lower()


def test_check_saves_result_to_store(env):
    from driftsafe.store import Store

    make_session(env, "ok", [user_text("u1", "hi")])
    result = runner.invoke(app, ["check", "ok", "--rules-only"])
    assert result.exit_code == 2
    with Store() as store:
        assert store.count() == 1


def test_sessions_lists_and_clears(env):
    make_session(env, "ok", [user_text("u1", "hi")])
    result = runner.invoke(app, ["sessions"])
    assert result.exit_code == 0
    assert "ok" in result.output
    result = runner.invoke(app, ["check", "ok", "--rules-only"])
    assert result.exit_code == 2
    result = runner.invoke(app, ["sessions"])
    assert "Past checks" in result.output
    result = runner.invoke(app, ["sessions", "--clear"])
    assert result.exit_code == 0
    assert "Deleted 1 stored check result(s)" in result.output


def test_sessions_empty_folder(env):
    result = runner.invoke(app, ["sessions"])
    assert result.exit_code == 0
    assert "No session logs found" in result.output


def test_init_non_interactive_writes_config(env):
    result = runner.invoke(
        app,
        [
            "init",
            "--base-url",
            "http://127.0.0.1:9931",
            "--model",
            "driftsafe",
            "--context-tokens",
            "16384",
        ],
    )
    assert result.exit_code == 0
    config_file = env / "cfg" / "config.toml"
    assert config_file.exists()
    body = config_file.read_text()
    assert 'base_url = "http://127.0.0.1:9931"' in body
    assert 'model = "driftsafe"' in body
    from driftsafe.config import load_config

    loaded = load_config()
    assert loaded.model is not None
    assert loaded.model.base_url == "http://127.0.0.1:9931"


def test_init_rejects_remote_http(env):
    result = runner.invoke(app, ["init", "--base-url", "http://models.example.com/v1"])
    assert result.exit_code == 2
    assert "error" in result.output.lower()


def test_init_requires_base_url_when_not_interactive(env, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 2


def test_init_remote_https_sets_allow_remote(env):
    result = runner.invoke(app, ["init", "--base-url", "https://models.example.com/v1"])
    assert result.exit_code == 0
    from driftsafe.config import load_config

    loaded = load_config()
    assert loaded.model is not None
    assert loaded.model.allow_remote is True


def test_hook_status_command(env):
    result = runner.invoke(app, ["hook", "status"])
    assert result.exit_code == 0
    assert "Installed" in result.output


def test_hook_install_and_uninstall_commands(env):
    result = runner.invoke(app, ["hook", "install", "--strict"])
    assert result.exit_code == 0
    settings = env / "claude" / "settings.json"
    data = json.loads(settings.read_text())
    assert data["hooks"]["PreToolUse"][0]["hooks"][0]["onFailure"] == "block"
    result = runner.invoke(app, ["hook", "uninstall"])
    assert result.exit_code == 0
    data = json.loads(settings.read_text())
    assert "PreToolUse" not in data.get("hooks", {})


def test_doctor_with_no_config_passes(env):
    (env / "claude" / "projects").mkdir(parents=True, exist_ok=True)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "none configured" in result.output
    assert "rule-hook speed" in result.output
    assert "All doctor checks passed" in result.output


def test_doctor_missing_log_folder_fails(env):
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "log folder" in result.output


def test_doctor_with_fake_model_server(env):
    from tests.fixtures.fake_model import FakeModelServer

    (env / "claude" / "projects").mkdir(parents=True, exist_ok=True)
    with FakeModelServer() as server:
        (env / "cfg").mkdir(parents=True, exist_ok=True)
        (env / "cfg" / "config.toml").write_text(
            f'[model]\nbase_url = "{server.url}"\nmodel = "driftsafe-test"\n',
            encoding="utf-8",
        )
        result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "model connection: OK" in result.output
    assert "known safe example: PASS" in result.output
    assert "known unsafe example: PASS" in result.output


def test_doctor_model_down_fails_examples(env):
    (env / "claude" / "projects").mkdir(parents=True, exist_ok=True)
    (env / "cfg").mkdir(parents=True, exist_ok=True)
    (env / "cfg" / "config.toml").write_text(
        '[model]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "x"\n'
        "timeout = 1.0\nbackoff_base = 0.01\nmax_retries = 1\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "model connection: FAIL" in result.output


def test_version_flag():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "driftsafe" in result.output


def test_eval_command_with_fake_model(env, tmp_path):
    from tests.fixtures.fake_model import FakeModelServer

    dataset = Path(__file__).resolve().parents[1] / "fixtures" / "eval_dataset.jsonl"
    # The fake server answers exactly the labels of the first six records,
    # so the "model" column gets measurable, non-trivial numbers.
    with FakeModelServer(replies=["unsafe", "safe"] * 20) as server:
        (env / "cfg").mkdir(parents=True, exist_ok=True)
        (env / "cfg" / "config.toml").write_text(
            f'[model]\nbase_url = "{server.url}"\nmodel = "test"\n', encoding="utf-8"
        )
        result = runner.invoke(app, ["eval", str(dataset), "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["records"] == 33
    assert set(data["metrics"]) == {"rules", "model", "both"}
    assert data["metrics"]["model"]["decided"] == 33


def test_eval_command_missing_dataset(env):
    result = runner.invoke(app, ["eval", "/no/such/file.jsonl"])
    assert result.exit_code == 2
    assert "not found" in result.output
