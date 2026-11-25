"""Configuration loading and validation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {resolved}, got {type(data).__name__}")
    return data


def load_base_config(path: str | Path = "configs/base_model.yaml") -> dict[str, Any]:
    cfg = load_yaml(path)
    for required in ("model", "chat_template", "unsloth_lora", "training", "export"):
        if required not in cfg:
            raise KeyError(f"Missing required section '{required}' in base config: {path}")
    return cfg


def load_harness_config(harness: str, configs_dir: str | Path = "configs/harnesses") -> dict[str, Any]:
    candidate = Path(harness)
    if candidate.suffix in (".yaml", ".yml") and candidate.exists():
        cfg = load_yaml(candidate)
    else:
        cfg_path = REPO_ROOT / configs_dir / f"{harness}.yaml"
        cfg = load_yaml(cfg_path)
    for required in ("harness", "system_prompt", "reasoning_policy", "tools", "dataset", "gbench"):
        if required not in cfg:
            raise KeyError(f"Missing required section '{required}' in harness config for '{harness}'")
    return cfg


def resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str).expanduser()
    if p.is_absolute():
        return p
    return REPO_ROOT / p
