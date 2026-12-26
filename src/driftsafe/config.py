"""Configuration persistence.

The model connection lives in a TOML file under the user's config folder
(``DRIFTSAFE_CONFIG_DIR`` overrides it). The file is written with owner-only
permissions whenever it may hold an API key, and the key is never printed.
``DRIFTSAFE_API_KEY`` beats the file.
"""

from __future__ import annotations

import contextlib
import os
import stat
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .model import ModelSettings


class ConfigError(Exception):
    """The config file cannot be read or is invalid."""


class Config(BaseModel):
    """Everything DriftSafe persists between runs."""

    model: ModelSettings | None = None


def config_dir() -> Path:
    """The DriftSafe config directory for this platform."""
    override = os.environ.get("DRIFTSAFE_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    home = Path.home()
    if os.name == "nt":
        base = os.environ.get("APPDATA")
        return Path(base).expanduser() / "driftsafe" if base else home / "AppData" / "driftsafe"
    if sys_platform() == "darwin":
        return home / "Library" / "Application Support" / "driftsafe"
    base = os.environ.get("XDG_CONFIG_HOME")
    return Path(base).expanduser() / "driftsafe" if base else home / ".config" / "driftsafe"


def data_dir() -> Path:
    """The DriftSafe data directory for this platform."""
    override = os.environ.get("DRIFTSAFE_DATA_DIR")
    if override:
        return Path(override).expanduser()
    home = Path.home()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        return (
            Path(base).expanduser() / "driftsafe"
            if base
            else home / "AppData" / "Local" / "driftsafe"
        )
    if sys_platform() == "darwin":
        return home / "Library" / "Application Support" / "driftsafe"
    base = os.environ.get("XDG_DATA_HOME")
    return (
        Path(base).expanduser() / "driftsafe" if base else home / ".local" / "share" / "driftsafe"
    )


def sys_platform() -> str:
    import sys

    return sys.platform


def config_path() -> Path:
    return config_dir() / "config.toml"


def load_config() -> Config:
    """Load the config file; an absent file is an empty config."""
    path = config_path()
    if not path.exists():
        return Config()
    try:
        with path.open("rb") as handle:
            data: dict[str, Any] = tomllib.load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    model_data = data.get("model")
    if model_data is None:
        return Config()
    if not isinstance(model_data, dict):
        raise ConfigError(f"[model] must be a table in {path}")
    if "extra_body_json" in model_data:
        import json

        try:
            model_data["extra_body"] = json.loads(model_data.pop("extra_body_json"))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ConfigError(f"invalid extra_body_json in {path}: {exc}") from exc
    try:
        settings = ModelSettings(**model_data)
    except Exception as exc:  # pydantic validation errors
        raise ConfigError(f"invalid [model] settings in {path}: {exc}") from exc
    return Config(model=settings)


def save_config(config: Config) -> Path:
    """Write the config file with owner-only permissions.

    Returns the path written. The file is created atomically.
    """
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    body = _dump_toml(config)
    tmp = path.with_suffix(".toml.tmp")
    tmp.write_text(body, encoding="utf-8")
    with contextlib.suppress(OSError):
        # 0o600, owner-only; some platforms do not support it
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    tmp.replace(path)
    return path


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _dump_toml(config: Config) -> str:
    if config.model is None:
        return "# DriftSafe config\n"
    lines = ["# DriftSafe config", "[model]"]
    model = config.model.model_dump(exclude_none=True)
    for key, value in model.items():
        if key == "extra_body" and value:
            lines.append(f"extra_body_json = {_toml_value(_json(value))}")
            continue
        if key == "extra_body":
            continue
        lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


def _json(value: Any) -> str:
    import json

    return json.dumps(value)


def load_model_settings() -> ModelSettings | None:
    """Model settings with the environment key applied."""
    config = load_config()
    if config.model is None:
        return None
    settings = config.model
    env_key = os.environ.get("DRIFTSAFE_API_KEY")
    if env_key:
        settings = settings.model_copy(update={"api_key": env_key})
    return settings
