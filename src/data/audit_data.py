"""Audit hourly PM10 and meteorological data for the Krakow study.

The script creates the tables and figures.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MERGED = PROJECT_ROOT / "data" / "processed" / "krakow_zloty_rog_weather_pm10_2020_2024.csv"
DEFAULT_WEATHER = PROJECT_ROOT / "data" / "raw" / "weather_zloty_rog_2020_2024.csv"
DEFAULT_PM10 = PROJECT_ROOT / "data" / "processed" / "pm10_zloty_rog_2020_2024.csv"
DEFAULT_RESULTS = PROJECT_ROOT / "results"
VARIABLES = ["PM10", "temp", "humidity", "windspeed", "sealevelpressure"]
METEO_VARIABLES = ["temp", "humidity", "windspeed", "sealevelpressure"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged", type=Path, default=DEFAULT_MERGED)
    parser.add_argument("--weather", type=Path, default=DEFAULT_WEATHER)
    parser.add_argument("--pm10", type=Path, default=DEFAULT_PM10)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--ffill-limit", type=int, default=2)
    return parser.parse_args()


def read_hourly_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "datetime" not in df.columns:
        raise ValueError(f"{path} must contain a datetime column")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["datetime"] = df["datetime"].dt.floor("h")
    df = df.drop_duplicates("datetime").sort_values("datetime")
    return df


def complete_hourly_grid(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame({"datetime": pd.date_range(start, end, freq="h")})


def longest_missing_run(mask: pd.Series) -> int:
    if mask.empty or not mask.any():
        return 0
    groups = mask.ne(mask.shift()).cumsum()
    return int(mask.groupby(groups).sum().max())


def build_grid(weather: pd.DataFrame, pm10: pd.DataFrame) -> pd.DataFrame:
    start = min(weather["datetime"].min(), pm10["datetime"].min())
    end = max(weather["datetime"].max(), pm10["datetime"].max())
    grid = complete_hourly_grid(start, end)
    grid = grid.merge(weather, on="datetime", how="left")
    grid = grid.merge(pm10[["datetime", "PM10"]], on="datetime", how="left")
    return grid


def compute_imputation_counts(grid: pd.DataFrame, ffill_limit: int) -> tuple[pd.DataFrame, dict[str, int], int]:
    filled = grid.copy()
    filled_counts: dict[str, int] = {}

    for variable in METEO_VARIABLES:
        before = filled[variable].isna()
        filled[variable] = filled[variable].ffill(limit=ffill_limit)
        after = filled[variable].isna()
        filled_counts[variable] = int(before.sum() - after.sum())

    removed_after_rules = int(filled[VARIABLES].isna().any(axis=1).sum())
    return filled, filled_counts, removed_after_rules


def audit_table(
    grid: pd.DataFrame,
    merged: pd.DataFrame,
    raw_counts: dict[str, int],
    filled_counts: dict[str, int],
    removed_after_rules: int,
) -> pd.DataFrame:
    rows = []
    for variable in VARIABLES:
        series = grid[variable]
        observed = series.dropna()
        quantiles = observed.quantile([0.05, 0.25, 0.75, 0.95, 0.99])
        rows.append(
            {
                "variable": variable,
                "raw_observations": raw_counts.get(variable, int(observed.shape[0])),
                "observations_after_merge": int(merged[variable].notna().sum()) if variable in merged else 0,
                "complete_grid_observations": int(grid.shape[0]),
                "missing_count": int(series.isna().sum()),
                "missing_share": float(series.isna().mean()),
                "longest_missing_run_hours": longest_missing_run(series.isna()),
                "filled_by_forward_fill_max_2h": int(filled_counts.get(variable, 0)),
                "rows_removed_after_missing_rules": removed_after_rules,
                "min": float(observed.min()) if not observed.empty else np.nan,
                "max": float(observed.max()) if not observed.empty else np.nan,
                "mean": float(observed.mean()) if not observed.empty else np.nan,
                "median": float(observed.median()) if not observed.empty else np.nan,
                "std": float(observed.std()) if not observed.empty else np.nan,
                "q05": float(quantiles.loc[0.05]) if not observed.empty else np.nan,
                "q25": float(quantiles.loc[0.25]) if not observed.empty else np.nan,
                "q75": float(quantiles.loc[0.75]) if not observed.empty else np.nan,
                "q95": float(quantiles.loc[0.95]) if not observed.empty else np.nan,
                "q99": float(quantiles.loc[0.99]) if not observed.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)


def missingness_by_variable(grid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variable in VARIABLES:
        missing = grid[variable].isna()
        rows.append(
            {
                "variable": variable,
                "total_hours": int(grid.shape[0]),
                "observed_hours": int((~missing).sum()),
                "missing_hours": int(missing.sum()),
                "missing_share": float(missing.mean()),
                "longest_missing_run_hours": longest_missing_run(missing),
            }
        )
    return pd.DataFrame(rows)


def missingness_by_month(grid: pd.DataFrame) -> pd.DataFrame:
    long = grid[["datetime", *VARIABLES]].copy()
    long["month"] = long["datetime"].dt.to_period("M").astype(str)
    rows = []
    for month, group in long.groupby("month"):
        for variable in VARIABLES:
            missing = group[variable].isna()
            rows.append(
                {
                    "month": month,
                    "variable": variable,
                    "total_hours": int(group.shape[0]),
                    "missing_hours": int(missing.sum()),
                    "missing_share": float(missing.mean()),
                }
            )
    return pd.DataFrame(rows)


def save_figures(grid: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    mplconfig_dir = PROJECT_ROOT / "tmp" / "matplotlib"
    mplconfig_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mplconfig_dir))

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(grid["datetime"], grid["PM10"], linewidth=0.4, color="#1f77b4")
    ax.set_title("Raw hourly PM10 time series, Krakow Zloty Rog, 2020-2024")
    ax.set_xlabel("Datetime")
    ax.set_ylabel("PM10 [ug/m3]")
    fig.tight_layout()
    fig.savefig(figures_dir / "raw_pm10_timeseries.pdf")
    plt.close(fig)

    missing = grid[VARIABLES].isna().astype(int)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.imshow(missing.T, aspect="auto", interpolation="nearest", cmap="Greys")
    ax.set_yticks(range(len(VARIABLES)))
    ax.set_yticklabels(VARIABLES)
    ax.set_title("Missingness timeline on complete hourly grid")
    tick_positions = np.linspace(0, len(grid) - 1, 6, dtype=int)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(grid["datetime"].iloc[tick_positions].dt.strftime("%Y-%m"))
    ax.set_xlabel("Datetime")
    fig.tight_layout()
    fig.savefig(figures_dir / "missingness_timeline.pdf")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    tables_dir = args.results / "tables"
    figures_dir = args.results / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    merged = read_hourly_csv(args.merged)
    weather = read_hourly_csv(args.weather)
    pm10 = read_hourly_csv(args.pm10)

    grid = build_grid(weather, pm10)
    _, filled_counts, removed_after_rules = compute_imputation_counts(grid, args.ffill_limit)
    raw_counts = {
        "PM10": int(pm10["PM10"].notna().sum()),
        "temp": int(weather["temp"].notna().sum()),
        "humidity": int(weather["humidity"].notna().sum()),
        "windspeed": int(weather["windspeed"].notna().sum()),
        "sealevelpressure": int(weather["sealevelpressure"].notna().sum()),
    }

    audit_table(grid, merged, raw_counts, filled_counts, removed_after_rules).to_csv(
        tables_dir / "data_audit.csv", index=False
    )
    missingness_by_variable(grid).to_csv(tables_dir / "missingness_by_variable.csv", index=False)
    missingness_by_month(grid).to_csv(tables_dir / "missingness_by_month.csv", index=False)
    save_figures(grid, figures_dir)

    print(f"Audit completed for {grid['datetime'].min()} to {grid['datetime'].max()}")
    print(f"Complete hourly grid: {len(grid)} rows")
    print(f"Merged modelling rows: {len(merged)} rows")
    print(f"Tables written to: {tables_dir}")
    print(f"Figures written to: {figures_dir}")


if __name__ == "__main__":
    main()
