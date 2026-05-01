"""Shared utilities: config loading, path management, logging."""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict

import yaml

from . import PROJECT_ROOT


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value: Any) -> Any:
    """Recursively expand ``${VAR}`` and ``${VAR:-default}`` in YAML scalars."""
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            return os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else "")
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML config; defaults to <project>/config.yaml.

    String values support ``${ENV_VAR}`` and ``${ENV_VAR:-default}``
    expansion so AWS credentials, bucket names and DB URLs can be
    injected from the environment without editing the file.
    """
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = _expand_env(cfg)
    # Resolve all paths relative to project root and ensure they exist.
    for key, rel in cfg.get("paths", {}).items():
        abs_path = (PROJECT_ROOT / rel).resolve()
        abs_path.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = str(abs_path)
    return cfg


def get_logger(name: str = "gps_analytics", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


# Quiet third-party noise
os.environ.setdefault("PYSPARK_SUBMIT_ARGS", "--driver-memory 2g pyspark-shell")
logging.getLogger("py4j").setLevel(logging.WARNING)
