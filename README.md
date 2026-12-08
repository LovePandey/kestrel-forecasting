# kestrel-forecasting

[![ci](https://github.com/LovePandey/kestrel-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/LovePandey/kestrel-forecasting/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![mlflow](https://img.shields.io/badge/tracking-MLflow-0194E2)

A rolling P&L forecast for a 9-entity group that has to answer the question every CFO asks of a model: **does it beat our own budget?**

Short answer, from a 10-origin backtest on 2025: yes where it matters, no where it doesn't. The champion forecasts group EBITDA with **3.2% error against the budget's 7.1%**, and with almost no bias (+1.4%) where the budget was optimistic by 6.6%. Line by line, at entity level, the budget still wins (3.1% against 3.9%). Both results are in the report, because a forecast you can't trust on the second claim isn't worth much on the first.

![Group revenue and EBITDA: actual, budget, forecast with 80% interval](docs/group_forecast.png)

```bash
pip install -e ".[dev]"
kestrel-forecast run          # backtest 33 configurations, pick the champion, forecast Q1 2026, write docs/, log to MLflow
pytest -q                     # 16 tests, ~10 s
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Data: the budget-vs-actual mart from [kestrel-finance-dbt](https://github.com/LovePandey/finance-ai-portfolio-New), 2023 to 2025, committed as parquet.

## What it does

**A hierarchy where EBITDA has to add up.** 72 bottom series (9 entities × 8 P&L lines), plus 8 group line totals, 9 entity EBITDAs and the group EBITDA: 90 series in all. Aggregation is a summing matrix with +1/-1 weights, so coherence means more than totals adding up: every EBITDA forecast equals its revenue forecast minus its cost forecasts, at every level.

**One-offs out before fitting.** A €130k legal settlement in a €30k line will drag every model's next forecast up. Months whose actual-to-budget ratio is far outside that series' norm (a z-score built on the median and MAD) are replaced with budget × the usual ratio before training. All four planted one-offs are caught (z from 11.7 to 79.4), and every adjustment is written to [`one_off_adjustments.csv`](docs/one_off_adjustments.csv) for review. Two borderline months from 2024 (z of 3.6 and 3.7) get adjusted too, which is the cost of a 3.5 threshold and the reason the list exists.

**Four base models.**

| Model | What it is |
|---|---|
| `seasonal_naive` | Same month last year × last year's growth. The baseline everything must beat |
| `ets` | Damped-trend Holt-Winters per series |
| `gbm` | One gradient-boosting model of year-on-year growth across all 90 series, recursive over the horizon. Modelling growth instead of levels takes seasonality out of the problem, and pooling series makes up for each having only 24 to 35 months |
| `combo` | Average of `ets` and `seasonal_naive` |

**Four ways to reconcile.** `base` (none), `bottom_up`, `ols` and `wls` (MinT with a diagonal covariance from in-sample noise). Unreconciled ETS forecasts were up to €430k out of line with their own parts; every reconciled configuration is coherent to the cent, and the tests check it.

**A backtest that can't cheat.** 10 monthly origins through 2025, 3-month horizon, 4 models × 4 reconciliations × with and without cleaning, plus the budget scored the same way. Each origin sees only earlier months; one-off detection and noise estimates use only the training window too. A test spies on the models and asserts exactly how many months each one received.

**Intervals with a stated, measured coverage.** Split-conformal: calibrated on the first five origins' errors, coverage measured on the last five.

## Results

Full table in [`docs/report.md`](docs/report.md). WAPE in %, lower is better.

| Configuration | entity × line | group line | entity EBITDA | group EBITDA | group revenue | group EBITDA bias |
|---|---|---|---|---|---|---|
| **gbm / bottom_up / cleaned** | 3.94 | **1.67** | 9.91 | **3.17** | **1.48** | +1.40 |
| gbm / bottom_up | 4.01 | 1.78 | 10.17 | 3.46 | 1.63 | +0.53 |
| budget | **3.05** | 2.27 | **9.64** | 7.13 | 2.41 | +6.64 |
| combo / wls / cleaned | 3.94 | 2.34 | 10.77 | 6.06 | 2.63 | +4.39 |
| ets / base / cleaned | 4.22 | 2.32 | 10.65 | 6.22 | 2.53 | +1.24 |

What the numbers say:

- **The budget's weakness is bias, not noise.** It was set before revenue slowed in mid-2025 and never moved; the chart shows it drifting above actuals from July. A model refitted every month follows the turn. That's the case for a rolling forecast in one picture.
- **Cleaning helps every model** (gbm 3.46 → 3.17 on group EBITDA, ets 7.00 → 6.22), because one-offs otherwise teach the model that spikes repeat.
- **Bottom-up suits the global model and is the worst choice for ETS.** The global model is good at the bottom, and its direct aggregate forecasts add nothing. Per-series ETS is the opposite: summing 72 noisy bottom forecasts gives the worst group EBITDA (7.07), while OLS makes the same forecasts coherent at no cost to accuracy (6.22, the same as unreconciled). No reconciliation method wins everywhere, so the backtest picks, not a rule of thumb.
- **Out-of-sample 80% interval coverage** is 81% at entity × line and 78% for group lines, but only 72% for entity EBITDA and 60% for group EBITDA. The group-level intervals are too narrow: 15 test points straddling a regime change. I'd widen them or use more history before quoting them to a board.

## MLflow

Each run logs one parent run with the champion, origins and interval coverage, and a nested run per configuration with every WAPE and bias metric. The report, leaderboard, forecast and chart are attached as artifacts. Local SQLite by default; set `MLFLOW_TRACKING_URI` to log to a Databricks workspace or a tracking server instead. The CI workflow uploads `mlflow.db` and `docs/` as artifacts of every run.

## Layout

```
src/kestrel_forecast/data.py        load, hierarchy, summing matrix
src/kestrel_forecast/cleaning.py    one-off detection and adjustment
src/kestrel_forecast/models.py      seasonal naive, ETS, global GBM
src/kestrel_forecast/reconcile.py   bottom-up, OLS, WLS
src/kestrel_forecast/backtest.py    rolling origins, WAPE, bias, coherence check
src/kestrel_forecast/pipeline.py    champion, intervals, forecast, chart, report, MLflow
docs/                               report, leaderboard, forecast, one-off log, chart (generated)
```

## Limits

- Three years of monthly data is short. The global model copes by pooling series; it would still benefit from drivers (pipeline, headcount plan, pricing) that this dataset doesn't have.
- The horizon is one quarter. A full-year outlook needs a 12-month backtest and, honestly, driver-based planning alongside.
- Group-level intervals under-cover, as above.
- The data is synthetic, and generated from the budget with noise, which flatters the budget at line level. On real data I'd expect the model's line-level gap to the budget to be smaller or reversed.

---

Built by [Love Pandey](https://github.com/LovePandey). Part of the Kestrel platform with [kestrel-finance-dbt](https://github.com/LovePandey/finance-ai-portfolio-New), [kestrel-lakehouse](https://github.com/LovePandey/coursera-test), [kestrel-finance-agent](https://github.com/LovePandey/kestrel-finance-agent) and [fpa-ai-toolkit](https://github.com/LovePandey/finance-ai-portfolio). MIT licence.
