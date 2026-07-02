# PM10 Bayesian Analysis

This repository contains a reproducible workflow for hourly PM10 modelling in Krakow using Bayesian regression models, reference baselines, posterior predictive checks, model comparison, and sensitivity analysis.

## Project Layout

- `data/raw/` - raw downloaded PM10 and meteorological data.
- `data/processed/` - merged hourly modelling data.
- `src/data/` - data download and audit scripts.
- `src/baselines/` - deterministic and SARIMAX reference models.
- `src/evaluation/` - metrics, diagnostics, posterior predictive checks, sensitivity analysis, and parameter effects.
- `stan/` - Stan model source files.
- `results/` - generated splits, scalers, tables, figures, predictions, and CmdStan fit outputs.
- `proj/analysis.ipynb` - notebook version of the main analysis workflow.
- `MDPI_Article_Template__1_/main.md` - article draft.

## Main Commands

```bash
make data
make fit
make evaluate
make figures
make all
```

`make data` uses local project data files and does not download data from external APIs.
CmdStan outputs are generated under `results/fits/cmdstan/` and are not intended to be committed to Git.
