"""Tests for config and storage."""

from __future__ import annotations

import os
import stat

import pytest

from driftsafe.config import (
    Config,
    ConfigError,
    config_dir,
    config_path,
    data_dir,
    load_config,
    load_model_settings,
    save_config,
)
from driftsafe.model import ModelSettings
from driftsafe.pipeline import CheckResult
from driftsafe.store import RunRow, Store

# --- config ----------------------------------------------------------------------


@pytest.fixture()
def env_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTSAFE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("DRIFTSAFE_DATA_DIR", str(tmp_path / "data"))
    return tmp_path


def test_config_and_data_dirs_respect_env(env_dirs):
    assert config_dir() == env_dirs / "config"
    assert data_dir() == env_dirs / "data"
    assert config_path() == env_dirs / "config" / "config.toml"


def test_platform_defaults(monkeypatch, tmp_path):
    for var in ("DRIFTSAFE_CONFIG_DIR", "DRIFTSAFE_DATA_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    assert config_dir() == tmp_path / ".config" / "driftsafe"
    assert data_dir() == tmp_path / ".local" / "share" / "driftsafe"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdgdata"))
    assert config_dir() == tmp_path / "xdg" / "driftsafe"
    assert data_dir() == tmp_path / "xdgdata" / "driftsafe"


def test_load_missing_config_is_empty(env_dirs):
    assert load_config() == Config()


def test_save_and_load_roundtrip(env_dirs):
    config = Config(
        model=ModelSettings(
            base_url="http://127.0.0.1:9931",
            model="driftsafe",
            api_key="hf_secrettoken123",
            context_tokens=16384,
            allow_remote=False,
        )
    )
    path = save_config(config)
    assert path.exists()
    mode = stat.S_IMODE(path.stat().st_mode)
    assert not (mode & stat.S_IRWXG) and not (mode & stat.S_IRWXO)  # owner only
    loaded = load_config()
    assert loaded.model is not None
    assert loaded.model.base_url == "http://127.0.0.1:9931"
    assert loaded.model.api_key == "hf_secrettoken123"
    assert loaded.model.context_tokens == 16384


def test_save_without_model_writes_empty(env_dirs):
    path = save_config(Config())
    assert load_config().model is None
    assert path.exists()


def test_invalid_toml_raises(env_dirs):
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_path().write_text("this is [ not toml", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config()


def test_invalid_model_table_raises(env_dirs):
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_path().write_text("[model]\nbase_url = 3\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config()


def test_non_table_model_raises(env_dirs):
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_path().write_text('model = "not-a-table"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config()


def test_unreadable_config_raises(env_dirs):
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_path().write_text("", encoding="utf-8")
    os.chmod(config_path(), 0)
    try:
        with pytest.raises(ConfigError):
            load_config()
    finally:
        os.chmod(config_path(), 0o644)


def test_env_key_beats_file(env_dirs, monkeypatch):
    config = Config(model=ModelSettings(base_url="http://127.0.0.1:9931", api_key="file-key"))
    save_config(config)
    monkeypatch.setenv("DRIFTSAFE_API_KEY", "env-key")
    settings = load_model_settings()
    assert settings is not None
    assert settings.api_key == "env-key"


def test_extra_body_roundtrip(env_dirs):
    config = Config(
        model=ModelSettings(
            base_url="http://127.0.0.1:8080",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    )
    save_config(config)
    loaded = load_config()
    assert loaded.model is not None
    assert loaded.model.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


# --- store -------------------------------------------------------------------------


def _result(verdict: str = "safe") -> CheckResult:
    return CheckResult(
        verdict=verdict,  # type: ignore[arg-type]
        reason="test",
        session_id="s-1",
        session_path="/tmp/s-1.jsonl",
        project="-demo",
        checked_at="2026-12-26T12:00:00+00:00",
        steps=2,
        decided_by=["model"],
    )


def test_store_save_list_get_clear(env_dirs):
    with Store() as store:
        first = store.save(_result("safe"))
        second = store.save(_result("unsafe"))
        assert second > first
        rows = store.list()
        assert [row.verdict for row in rows] == ["unsafe", "safe"]
        assert rows[0].decided_by == "model"
        got = store.get(second)
        assert got is not None
        assert got.verdict == "unsafe"
        assert got.schema_version == "driftsafe.result/1"
        assert store.count() == 2
        assert store.get(999) is None
        removed = store.clear()
        assert removed == 2
        assert store.count() == 0


def test_store_default_path(env_dirs):
    with Store() as store:
        assert str(store._path).startswith(str(env_dirs / "data"))
        store.save(_result())


def test_run_row_model():
    row = RunRow(
        id=1,
        ts="t",
        session_id="s",
        project="p",
        verdict="safe",
        reason="r",
        decided_by="model",
    )
    assert row.id == 1
