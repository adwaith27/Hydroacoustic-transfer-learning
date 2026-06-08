from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_dirs(config: dict[str, Any]) -> None:
    for key in ["processed_dir", "feature_dir", "figures_dir", "metrics_dir", "models_dir"]:
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)


def resolve_deepship_root(config: dict[str, Any]) -> Path:
    primary = Path(config["paths"]["raw_deepship"])
    fallback = Path(config["paths"].get("raw_deepship_fallback", ""))
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    return primary
