"""Discovery and metadata parsing for CmdStan CSV output runs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from src.config import config_section, project_path


CMDSTAN_FITS_DIR = project_path(config_section("outputs")["cmdstan_dir"])

MODEL_RUNS = {
    "M1_meteorological": {
        "output_dir": CMDSTAN_FITS_DIR / "m1_meteorological",
        "prefix": "m1_meteorological",
    },
    "M2_fourier_seasonality": {
        "output_dir": CMDSTAN_FITS_DIR / "m2_fourier_seasonality",
        "prefix": "m2_fourier_seasonality",
    },
    "M3_dynamic_regression": {
        "output_dir": CMDSTAN_FITS_DIR / "m3_dynamic_regression",
        "prefix": "m3_dynamic_regression",
    },
}


@dataclass(frozen=True)
class CmdStanRun:
    model: str
    run_id: str
    csv_paths: tuple[Path, ...]
    metadata: dict[str, str]
    columns: tuple[str, ...]


def _parse_metadata(line: str) -> tuple[str, str] | None:
    match = re.match(r"#\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^(\n]+)", line)
    if not match:
        return None
    return match.group(1), match.group(2).strip()


def _read_csv_header_and_metadata(path: Path) -> tuple[tuple[str, ...], dict[str, str]]:
    metadata: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                parsed = _parse_metadata(line)
                if parsed is not None:
                    key, value = parsed
                    metadata[key] = value
                continue
            return tuple(line.strip().split(",")), metadata
    raise ValueError(f"No data header found in {path}")


def _group_run_files(output_dir: Path, prefix: str) -> dict[str, list[Path]]:
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d{{14}})_(\d+)\.csv$")
    grouped: dict[str, list[Path]] = {}
    for path in output_dir.glob(f"{prefix}-*.csv"):
        match = pattern.match(path.name)
        if match:
            grouped.setdefault(match.group(1), []).append(path)
    return grouped


def find_latest_run(model: str, output_dir: Path, prefix: str) -> CmdStanRun:
    grouped = _group_run_files(output_dir, prefix)
    if not grouped:
        raise FileNotFoundError(f"No CmdStan CSV files found for {model} in {output_dir}")

    run_id = sorted(grouped)[-1]
    csv_paths = tuple(sorted(grouped[run_id], key=lambda path: path.name))
    columns, metadata = _read_csv_header_and_metadata(csv_paths[0])
    return CmdStanRun(
        model=model,
        run_id=run_id,
        csv_paths=csv_paths,
        metadata=metadata,
        columns=columns,
    )
