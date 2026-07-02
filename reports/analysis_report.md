# PM10 Bayesian Analysis - technical report

This report documents the reproducible PM10 modelling workflow for the Krakow
Zloty Rog station. It is a technical record of the analysis decisions,
generated outputs, model diagnostics, and main analysis findings.

## Data description

The analysis uses hourly data from `2020-01-01 00:00:00` to
`2024-12-31 23:00:00` for Krakow, ul. Zloty Rog. The modelling target is hourly
PM10 concentration in ug/m3. Meteorological predictors are aligned to the same
hourly grid.

Data sources are recorded in `data/data_sources.csv`:

| Variable | Source | Query or station | Frequency |
|---|---|---|---|
| PM10 | GIOS archival air-quality API | sensor `16786`, station code `MpKrakZloRog-PM10-1g` | hourly |
| temp | Open-Meteo Historical Weather API | latitude `50.081197`, longitude `19.895358` | hourly |
| humidity | Open-Meteo Historical Weather API | latitude `50.081197`, longitude `19.895358` | hourly |
| windspeed | Open-Meteo Historical Weather API | latitude `50.081197`, longitude `19.895358` | hourly |
| sealevelpressure | Open-Meteo Historical Weather API | source variable `surface_pressure`; column name retained from the project data file | hourly |

Input and processed files:

| File | Role |
|---|---|
| `data/raw/pm10_raw_zloty_rog_2020_2024.csv` | Raw PM10 download. |
| `data/raw/weather_zloty_rog_2020_2024.csv` | Raw meteorological download. |
| `data/processed/pm10_zloty_rog_2020_2024.csv` | Cleaned PM10 series. |
| `data/processed/krakow_zloty_rog_weather_pm10_2020_2024.csv` | Merged hourly PM10 and weather table used by the analysis. |

The complete hourly grid contains 43,848 timestamps. The merged PM10-weather
table contains 43,080 rows with observed PM10. The model-ready table contains
42,828 rows after adding one-hour lags and dropping rows with missing target or
needed lagged predictors.

Basic audit summary from `results/tables/data_audit.csv`:

| Variable | Observed hours after merge | Missing hours on full grid | Missing share | Mean | Median | Q95 | Q99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PM10 | 43,080 | 768 | 0.0175 | 27.99 | 22.20 | 69.98 | 105.47 |
| temp | 43,080 | 0 | 0.0000 | 10.15 | 9.80 | 24.20 | 28.50 |
| humidity | 43,080 | 0 | 0.0000 | 75.51 | 79.00 | 96.00 | 99.00 |
| windspeed | 43,080 | 0 | 0.0000 | 11.47 | 10.10 | 24.20 | 31.10 |
| sealevelpressure | 43,080 | 0 | 0.0000 | 990.09 | 990.50 | 1003.80 | 1009.20 |

## Cleaning and preparation decisions

PM10 is treated as the target variable and is not interpolated. Missing PM10
hours are excluded from the model-ready table. This is important because
interpolating the target would create artificial observations and could make
forecast evaluation too optimistic.

Meteorological variables are aligned to the hourly grid. The current audit
shows no missing meteorological hours on the complete grid. The preparation
code still allows short forward fill for meteorological variables up to two
hours, as configured in `config/analysis.yaml`, but the current audit reports
zero filled weather values.

The model-ready table adds:

- one-hour lagged meteorological predictors;
- one-hour lagged PM10 for the dynamic model;
- log-transformed PM10 response `z = log(PM10)`;
- annual and daily Fourier terms;
- standardized meteorological predictors estimated only on the relevant
  training window;
- centered lagged log-PM10 for the dynamic regression.

The first timestamp in the model-ready data is `2020-01-01T01:00:00`, because
one-hour lag variables require a previous observed hour.

## Time resolution

The analysis is hourly. All models are fitted and evaluated on hourly rows.
The forecast horizon is one hour ahead: the target is PM10 at hour `t`, using
meteorological lag-1 variables and, for M3, PM10 at hour `t-1`.

## Forecasting task

The forecasting task is to predict hourly PM10 concentration on chronological
validation and final test windows. The test period is never used for fitting,
standardization, prior tuning, or model selection.

The chronological split saved in `results/splits/splits.json` is:

| Window | Training period | Prediction period | Training rows | Prediction rows |
|---|---|---|---:|---:|
| fold_1 | 2020-01-01 01:00 to 2022-12-25 18:00 | 2022-12-25 19:00 to 2023-03-27 05:00 | 25,696 | 2,142 |
| fold_2 | 2020-01-01 01:00 to 2023-03-27 05:00 | 2023-03-27 06:00 to 2023-06-28 17:00 | 27,838 | 2,141 |
| fold_3 | 2020-01-01 01:00 to 2023-06-28 17:00 | 2023-06-28 18:00 to 2023-09-28 22:00 | 29,979 | 2,142 |
| fold_4 | 2020-01-01 01:00 to 2023-09-28 22:00 | 2023-09-28 23:00 to 2023-12-31 18:00 | 32,121 | 2,141 |
| final test | 2020-01-01 01:00 to 2023-12-31 18:00 | 2023-12-31 19:00 to 2024-12-31 23:00 | 34,262 | 8,566 |

Each fold is fitted once on its training window and then used to generate
predictions for the whole validation window.

## Models

Reference models:

| Model | Description |
|---|---|
| `B0_historical_median` | Constant forecast equal to the training-window median PM10. |
| `B1_persistence` | One-hour persistence forecast based on previous-hour PM10. |
| `B2_sarimax` | SARIMAX reference model with exogenous standardized meteorological and Fourier predictors. |

Bayesian Stan models:

| Model | Stan file | Description |
|---|---|---|
| `M1_meteorological` | `stan/m1_meteorological.stan` | Log-PM10 regression on lagged meteorological predictors. |
| `M2_fourier_seasonality` | `stan/m2_fourier_seasonality.stan` | M1 plus annual and daily Fourier terms. |
| `M3_dynamic_regression` | `stan/m3_dynamic_regression.stan` | M2 plus lagged log-PM10 dynamic term. |

Sensitivity variants:

| Model | Stan file | Purpose |
|---|---|---|
| `M3_wide_priors` | `stan/m3_dynamic_wide_priors.stan` | Checks sensitivity to wider beta priors. |
| `M3_dynamic_student_t` | `stan/m3_dynamic_student_t.stan` | Checks sensitivity to a Student-t log-PM10 likelihood. |

## Validation and evaluation

Validation is chronological rolling-origin validation, not random
cross-validation. The final test set is the last 20% of model-ready rows and is
used only for the final reported evaluation.

Metrics:

- MAE and RMSE measure point forecast error in ug/m3.
- sMAPE reports relative percentage error.
- CRPS evaluates the full predictive distribution; lower is better.
- `coverage_50` and `coverage_90` evaluate empirical coverage of posterior
  predictive intervals.
- `width_90` reports the average width of the 90% interval in ug/m3.

For deterministic B0 and B1, interval widths are zero because those methods do
not produce predictive intervals in the current implementation. They are useful
as point-forecast baselines, but they should not be interpreted as uncertainty
models.

## Sampling diagnostics

Sampling diagnostics from `results/tables/sampling_diagnostics.csv`:

| Model | Chains | Warmup | Draws per chain | Max Rhat | Min bulk ESS | Min tail ESS | Divergences | Max treedepth hits | Min E-BFMI | Problematic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| M1_meteorological | 4 | 1000 | 1000 | 1.00 | 4285 | 2878 | 0 | 0 | 0.984 | no |
| M2_fourier_seasonality | 4 | 1000 | 1000 | 1.00 | 2579 | 2547 | 0 | 0 | 0.991 | no |
| M3_dynamic_regression | 4 | 1000 | 1000 | 1.00 | 2104 | 2442 | 0 | 0 | 0.997 | no |

No sampling problems are indicated for the final Bayesian model fits. Trace
plots and energy diagnostics are stored in:

- `results/figures/traceplots/`
- `results/figures/energy_plots/`

## Model-comparison diagnostics

LOO/WAIC comparison from `results/tables/loo_waic_comparison.csv`:

| Model | elpd_loo | se_loo | elpd_waic | Pareto k > 0.7 | Max Pareto k | Rank | Weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| M3_dynamic_regression | -82997.65 | 225.96 | -82997.64 | 0 | 0.273 | 0 | 0.980 |
| M2_fourier_seasonality | -101474.68 | 159.52 | -101474.66 | 0 | 0.182 | 1 | 0.014 |
| M1_meteorological | -102694.27 | 158.88 | -102694.26 | 0 | 0.180 | 2 | 0.006 |

All Pareto-k values are below 0.7, so the PSIS-LOO diagnostic does not flag
influential observations that would make the reported LOO comparison unreliable.
The comparison strongly favours M3 among the three Bayesian models.

## Predictive metrics

Final test metrics from `results/tables/test_metrics.csv`:

| Model | MAE | RMSE | sMAPE | CRPS | 90% coverage | 90% width |
|---|---:|---:|---:|---:|---:|---:|
| B0_historical_median | 13.02 | 20.66 | 49.50 | 13.02 | 0.000 | 0.00 |
| B1_persistence | 4.89 | 7.32 | 21.67 | 4.89 | 0.008 | 0.00 |
| B2_sarimax | 11.93 | 27.87 | 45.80 | 10.76 | 0.988 | 151.52 |
| M1_meteorological | 11.80 | 19.06 | 44.94 | 8.77 | 0.865 | 52.04 |
| M2_fourier_seasonality | 11.64 | 19.08 | 43.80 | 8.66 | 0.857 | 52.15 |
| M3_dynamic_regression | 4.89 | 7.52 | 21.30 | 3.66 | 0.872 | 23.54 |

Rolling-origin CV mean metrics from `results/tables/cv_metrics.csv`:

| Model | MAE mean | RMSE mean | sMAPE mean | CRPS mean | 90% coverage mean | 90% width mean |
|---|---:|---:|---:|---:|---:|---:|
| B0_historical_median | 11.69 | 15.92 | 49.16 | 11.69 | 0.000 | 0.00 |
| B1_persistence | 4.35 | 6.20 | 21.22 | 4.35 | 0.001 | 0.00 |
| B2_sarimax | 12.07 | 34.53 | 52.84 | 11.05 | 0.994 | 173.92 |
| M1_meteorological | 10.10 | 14.52 | 42.62 | 7.30 | 0.898 | 49.37 |
| M2_fourier_seasonality | 10.21 | 14.61 | 42.90 | 7.38 | 0.878 | 49.34 |
| M3_dynamic_regression | 4.16 | 5.87 | 20.21 | 3.09 | 0.895 | 20.71 |

## Did the Bayesian models beat persistence?

Persistence is a strong benchmark for hourly PM10 because PM10 is highly
autocorrelated over short horizons.

On the final test set:

- M1 and M2 do not beat persistence on MAE, RMSE, or sMAPE.
- M3 has a slightly lower MAE than persistence, but the difference is
  negligible: 4.8856 vs 4.8866 ug/m3.
- M3 has lower sMAPE than persistence: 21.30% vs 21.67%.
- M3 has much lower CRPS than persistence: 3.66 vs 4.89, because it provides a
  useful predictive distribution.
- M3 does not beat persistence on RMSE: 7.52 vs 7.32 ug/m3.

On rolling-origin CV means, M3 beats persistence on MAE, RMSE, sMAPE, and CRPS.
The honest conclusion is therefore: M3 is the best Bayesian and probabilistic
model, but on the final test set it does not dominate persistence on every point
metric.

## High-pollution performance

High-pollution metrics from `results/tables/high_pollution_metrics.csv` use the
training-window 90th percentile as the threshold. On the final test set this
threshold is 54.85 ug/m3, with 636 high-PM10 observations.

| Model | MAE high | RMSE high |
|---|---:|---:|
| B0_historical_median | 56.21 | 63.50 |
| B1_persistence | 10.44 | 14.61 |
| B2_sarimax | 47.90 | 41.39 |
| M1_meteorological | 42.71 | 50.01 |
| M2_fourier_seasonality | 38.52 | 47.27 |
| M3_dynamic_regression | 11.06 | 15.58 |

This limitation should be reported. M3 is close to persistence for
high-pollution periods, but it does not beat persistence on high-PM10 MAE or
RMSE in the final test set. M1 and M2 substantially underperform for high
concentrations. The residual plots also show positive residual spikes, meaning
that large observed pollution peaks are still difficult for the models to
capture.

## Posterior predictive checks

Posterior predictive checks are stored in
`results/tables/ppc_summary_statistics.csv` and in the PDF figures under
`results/figures/`.

The distributional checks show that M3 follows the short-term PM10 trajectory
much better than M1 and M2 because it includes lagged PM10. Residual ACF plots
show strong remaining autocorrelation in M1 and M2, while residual
autocorrelation is much smaller for M3. The final forecast time-series figure
also shows that M3 tracks observed PM10 peaks more closely, although very high
episodes remain imperfectly predicted.

## Sensitivity analysis

Sensitivity results are stored in:

- `results/tables/sensitivity_metrics.csv`
- `results/tables/sensitivity_coefficients.csv`
- `results/tables/sensitivity_assessment.csv`

The sensitivity analysis compares the baseline M3 model with a wide-prior M3
variant and a Student-t likelihood variant. The predictive metrics are stable:

| Variant | MAE | RMSE | CRPS | 90% coverage | 90% width |
|---|---:|---:|---:|---:|---:|
| M3 baseline prior | 4.83 | 7.40 | 3.57 | 0.876 | 22.46 |
| M3 beta prior Normal(0, 0.6) | 4.83 | 7.40 | 3.57 | 0.876 | 22.46 |
| M3 Student-t log-PM10 likelihood | 4.78 | 7.47 | 3.52 | 0.862 | 21.43 |

No predictive metric change is material under the 5% relative-change rule used
in `sensitivity_assessment.csv`. Some posterior interval widths for selected
meteorological coefficients change by more than 5%, especially for beta.3 and
beta.4, but this does not materially change final predictive performance.

The sensitivity metrics are intended for within-sensitivity comparison. They
are computed from a controlled subset of posterior predictive draws and should
not replace the main test metrics table above.

## Deviations and implementation notes

The following deviations or implementation choices should be stated explicitly:

1. `make data` prepares and audits local data files. It does not download data
   from external APIs, because the project now uses the local CSV files already
   stored under `data/raw/` and `data/processed/`. Download code remains in
   `src/data/download_data.py`.
2. LOO and model ranking use ArviZ `az.loo` and `az.compare` from exported
   NetCDF files. WAIC is computed manually from the NetCDF `log_likelihood`
   group because the ArviZ version available in the working environment does
   not expose `az.waic`.
3. NetCDF files are exported without storing the latent `eta` columns. The
   exported objects keep posterior parameters, posterior predictive draws,
   log-likelihood, observed data, and sampling diagnostics, while avoiding an
   unnecessary additional large latent matrix.
4. Full CmdStan CSV outputs and NetCDF fit objects are large and are stored
   under `results/fits/`; they are not intended to be committed to Git.
5. Deterministic B0 and B1 do not provide true predictive intervals. Their
   interval coverage and width columns are therefore not comparable with the
   Bayesian predictive intervals.

## Files generating tables and figures

The current analysis is orchestrated by `Makefile`:

| Make target | Commands | Main outputs |
|---|---|---|
| `make data` | `python -m src.data.prepare_data`; `python -m src.data.audit_data` | `results/scalers/holdout_60_20_20.json`, `results/tables/data_audit.csv`, `results/tables/missingness_by_variable.csv`, `results/tables/missingness_by_month.csv`, `results/figures/raw_pm10_timeseries.pdf`, `results/figures/missingness_timeline.pdf` |
| `make fit` | `python -m src.models.fit_stan --scope cv`; `python -m src.models.fit_stan --scope final`; `python -m src.models.export_inference_data --scope all --posterior-summary` | CmdStan outputs in `results/fits/cmdstan/`, NetCDF files in `results/fits/cv/` and `results/fits/final/`, `results/tables/posterior_summary.csv` |
| `make evaluate` | `python -m src.baselines.run_reference_models`; `python -m src.models.posterior_predict --scope all`; `python -m src.evaluation.metrics`; `python -m src.evaluation.diagnostics`; `python -m src.evaluation.loo_waic` | `results/predictions/cv_predictions.csv`, `results/predictions/test_predictions.csv`, `results/tables/cv_metrics.csv`, `results/tables/test_metrics.csv`, `results/tables/high_pollution_metrics.csv`, `results/tables/sampling_diagnostics.csv`, `results/tables/loo_waic_comparison.csv`, `results/figures/model_metrics_comparison.pdf`, `results/figures/pareto_k_diagnostics.pdf`, traceplots and energy plots |
| `make figures` | `python -m src.analysis.prior_predictive`; `python -m src.evaluation.posterior_predictive_checks`; `python -m src.evaluation.parameter_effects`; `python -m src.evaluation.sensitivity` | `results/tables/prior_predictive_summary.csv`, `results/tables/ppc_summary_statistics.csv`, `results/tables/multiplicative_effects.csv`, `results/tables/sensitivity_metrics.csv`, `results/tables/sensitivity_coefficients.csv`, `results/tables/sensitivity_assessment.csv`, prior predictive, PPC, residual, coefficient, and sensitivity outputs |

Detailed file-to-output mapping:

| Source file | Directly generated outputs |
|---|---|
| `src/data/audit_data.py` | `data_audit.csv`, `missingness_by_variable.csv`, `missingness_by_month.csv`, `raw_pm10_timeseries.pdf`, `missingness_timeline.pdf` |
| `src/baselines/run_reference_models.py` | reference-model rows in `cv_predictions.csv` and `test_predictions.csv`, plus `results/splits/splits.json` |
| `src/models/fit_stan.py` | raw CmdStan model outputs under `results/fits/cmdstan/` |
| `src/models/export_inference_data.py` | NetCDF fit objects under `results/fits/cv/` and `results/fits/final/`, `posterior_summary.csv` |
| `src/models/posterior_predict.py` | Bayesian rows in `cv_predictions.csv` and `test_predictions.csv` |
| `src/evaluation/metrics.py` | `cv_metrics.csv`, `test_metrics.csv`, `high_pollution_metrics.csv`, `model_metrics_comparison.pdf` |
| `src/evaluation/diagnostics.py` | `sampling_diagnostics.csv`, traceplots, energy plots |
| `src/evaluation/loo_waic.py` | `loo_waic_comparison.csv`, `pareto_k_diagnostics.pdf` |
| `src/analysis/prior_predictive.py` | `prior_predictive_summary.csv`, `prior_predictive_models.pdf` |
| `src/evaluation/posterior_predictive_checks.py` | `ppc_summary_statistics.csv`, `test_forecast_timeseries.pdf`, `residuals_over_time.pdf`, `residual_acf.pdf`, `residual_distribution.pdf` |
| `src/evaluation/parameter_effects.py` | `multiplicative_effects.csv`, `coefficient_forest_plot.pdf` |
| `src/evaluation/sensitivity.py` | `sensitivity_metrics.csv`, `sensitivity_coefficients.csv`, `sensitivity_assessment.csv` |

## Generated final artifacts

The final tables are present under `results/tables/`:

- `data_audit.csv`
- `missingness_by_variable.csv`
- `missingness_by_month.csv`
- `prior_predictive_summary.csv`
- `posterior_summary.csv`
- `multiplicative_effects.csv`
- `sampling_diagnostics.csv`
- `cv_metrics.csv`
- `test_metrics.csv`
- `high_pollution_metrics.csv`
- `loo_waic_comparison.csv`
- `ppc_summary_statistics.csv`

Additional sensitivity tables are also present:

- `sensitivity_metrics.csv`
- `sensitivity_coefficients.csv`
- `sensitivity_assessment.csv`

The prediction files are present under `results/predictions/`:

- `cv_predictions.csv`
- `test_predictions.csv`

The figures are present under `results/figures/`:

- `raw_pm10_timeseries.pdf`
- `missingness_timeline.pdf`
- `prior_predictive_models.pdf`
- `coefficient_forest_plot.pdf`
- `test_forecast_timeseries.pdf`
- `model_metrics_comparison.pdf`
- `residuals_over_time.pdf`
- `residual_acf.pdf`
- `residual_distribution.pdf`
- `pareto_k_diagnostics.pdf`
