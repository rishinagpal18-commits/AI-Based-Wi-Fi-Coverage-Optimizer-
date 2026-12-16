"""Central configuration and offline-friendly rotating logging for wifi_twin."""
from __future__ import annotations

import json
import logging
import logging.handlers
import math
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("WIFITWIN_CONFIG", ROOT / "config.json")).resolve()
DEFAULTS: dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 8000,
    "log_level": "INFO",
    "log_file": "logs/wifi_twin.log",
    "cache_size": 16,
    "default_engine": "physics",
    "default_cell_size_m": 0.25,
    "max_grid_cells": 1000000,
    "cors_origin": "*",
    "model_path": "models/wifi_twin_unet.onnx",
    "offline_mode": True,
}


def normalize_cors_origins(raw_value: Any) -> list[str]:
    """Convert legacy single-origin strings and comma-separated lists into a list."""
    if raw_value is None:
        return ["*"]
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return ["*"]
        if text == "*":
            return ["*"]
        items = [item.strip() for item in text.split(",") if item.strip()]
        return items or ["*"]
    if isinstance(raw_value, (list, tuple, set)):
        items = [str(item).strip() for item in raw_value if str(item).strip()]
        return items or ["*"]
    return [str(raw_value).strip() or "*"]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load JSON config, then apply documented environment-variable overrides."""
    config_path = Path(path).resolve() if path else CONFIG_PATH
    config = dict(DEFAULTS)
    if config_path.is_file():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read config file {config_path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError("config.json must contain a JSON object")
        config.update(loaded)
    env_map: dict[str, tuple[str, Any]] = {
        "WIFITWIN_HOST": ("host", str),
        "WIFITWIN_PORT": ("port", int),
        "WIFITWIN_LOG_LEVEL": ("log_level", str),
        "WIFITWIN_LOG_FILE": ("log_file", str),
        "WIFITWIN_MODEL_PATH": ("model_path", str),
        "WIFITWIN_CORS_ORIGIN": ("cors_origin", str),
        "WIFITWIN_MAX_GRID_CELLS": ("max_grid_cells", int),
    }
    for env_name, (key, convert) in env_map.items():
        if env_name in os.environ:
            try:
                config[key] = convert(os.environ[env_name])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid value for {env_name}: {os.environ[env_name]!r}") from exc
    # Hosting platforms (Render, Heroku, Railway, Cloud Run) inject PORT and only
    # route traffic to that port, so it wins over config.json and WIFITWIN_PORT.
    # Such a platform must also reach the process from outside the container,
    # so the host defaults to 0.0.0.0 unless WIFITWIN_HOST says otherwise.
    if os.environ.get("PORT", "").strip():
        try:
            config["port"] = int(os.environ["PORT"])
        except ValueError as exc:
            raise ValueError(f"Invalid value for PORT: {os.environ['PORT']!r}") from exc
        if "WIFITWIN_HOST" not in os.environ:
            config["host"] = "0.0.0.0"
    if not isinstance(config.get("host"), str) or not config["host"].strip():
        raise ValueError("config host must be a non-empty string")
    if isinstance(config.get("port"), bool) or not isinstance(config.get("port"), int) or not 1 <= config["port"] <= 65535:
        raise ValueError("config port must be an integer between 1 and 65535")
    if isinstance(config.get("cache_size"), bool) or not isinstance(config.get("cache_size"), int) or config["cache_size"] < 0:
        raise ValueError("config cache_size must be a non-negative integer")
    if config.get("default_engine") not in ("physics", "ai"):
        raise ValueError("config default_engine must be 'physics' or 'ai'")
    cell_size = config.get("default_cell_size_m")
    if isinstance(cell_size, bool) or not isinstance(cell_size, (int, float)) or not math.isfinite(float(cell_size)) or not 0.05 <= cell_size <= 2:
        raise ValueError("config default_cell_size_m must be finite and between 0.05 and 2 metres")
    if isinstance(config.get("max_grid_cells"), bool) or not isinstance(config.get("max_grid_cells"), int) or config["max_grid_cells"] < 1:
        raise ValueError("config max_grid_cells must be a positive integer")
    for key in ("log_level", "log_file", "cors_origin"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"config {key} must be a non-empty string")
    if config["log_level"].upper() not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError("config log_level must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
    if not isinstance(config.get("offline_mode"), bool):
        raise ValueError("config offline_mode must be a boolean")
    if config.get("model_path") is not None and not isinstance(config.get("model_path"), str):
        raise ValueError("config model_path must be a string or null")
    return config


def configure_logging(config: dict[str, Any] | None = None) -> None:
    """Configure console + rotating file logs; never requires a network service."""
    values = config or load_config()
    level_name = str(values.get("log_level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)
    file_value = Path(str(values.get("log_file", "logs/wifi_twin.log")))
    log_path = file_value if file_value.is_absolute() else ROOT / file_value
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    handlers: list[logging.Handler] = [stream]
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        rotating = logging.handlers.RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        rotating.setFormatter(formatter)
        handlers.append(rotating)
    except OSError:
        logging.getLogger(__name__).exception("Unable to open configured log file %s; using console only", log_path)
    logging.basicConfig(level=level, handlers=handlers, force=True)
