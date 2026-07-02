"""Configuration helpers for the PM10 analysis pipeline."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "analysis.yaml"


@lru_cache(maxsize=1)
def load_analysis_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def config_section(name: str) -> dict[str, Any]:
    return load_analysis_config()[name]


def project_path(relative_path: str | Path) -> Path:
    path = Path(relative_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sampling_kwargs(show_console: bool = False) -> dict[str, Any]:
    sampling = config_section("sampling")
    return {
        "seed": int(sampling["seed"]),
        "chains": int(sampling["chains"]),
        "parallel_chains": int(sampling["parallel_chains"]),
        "iter_warmup": int(sampling["warmup"]),
        "iter_sampling": int(sampling["draws"]),
        "adapt_delta": float(sampling["target_accept"]),
        "max_treedepth": int(sampling["max_treedepth"]),
        "show_console": show_console,
    }
