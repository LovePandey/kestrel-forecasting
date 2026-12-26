# kestrel-forecasting

[![ci](https://github.com/LovePandey/kestrel-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/LovePandey/kestrel-forecasting/actions/workflows/ci.yml)

Rolling three-month P&L forecast for a fictional 9-entity group, backtested against the group's own budget. Data is the budget-vs-actual mart from [kestrel-finance-dbt](https://github.com/LovePandey/finance-ai-portfolio-New), 2023 to 2025.

```bash
pip install -e ".[dev]"
kestrel-forecast run     # backtest, pick the best configuration, forecast Q1 2026, write docs/, log to MLflow
pytest -q                # 18 tests, about 10 seconds
```

![Group revenue and EBITDA: actual, budget, forecast with 80% interval](docs/group_forecast.png)

## Result

Over ten monthly origins in 2025, the best configuration forecast group EBITDA with 3.2% error against 7.1% for the budget, and +1.4% bias against the budget's +6.6%. The budget was set before revenue slowed in mid-2025 and never moved; the chart shows it running above actuals from July. At entity and P&L line level the budget is still more accurate, 3.1% against 3.9%.

| Configuration | entity × line | group line | entity EBITDA | group EBITDA | group revenue | group EBITDA bias |
|---|---|---|---|---|---|---|
| gbm / bottom_up / cleaned | 3.94 | 1.67 | 9.91 | 3.17 | 1.48 | +1.40 |
| gbm / bottom_up | 4.01 | 1.78 | 10.17 | 3.46 | 1.63 | +0.53 |
| budget | 3.05 | 2.27 | 9.64 | 7.13 | 2.41 | +6.64 |
| combo / wls / cleaned | 3.94 | 2.34 | 10.77 | 6.06 | 2.63 | +4.39 |
| ets / base / cleaned | 4.22 | 2.32 | 10.65 | 6.22 | 2.53 | +1.24 |

WAPE and bias in %. All 33 configurations, the interval coverage and the Q1 2026 forecast are in [docs/report.md](docs/report.md).

## How it works

The hierarchy has 72 bottom series (9 entities × 8 P&L lines), 8 group line totals, 9 entity EBITDAs and a group EBITDA. The summing matrix uses −1 for cost lines in the EBITDA rows, so after reconciliation every EBITDA equals revenue minus costs.

Before fitting, months whose actual/budget ratio is far from that series' usual level (a median-based z-score above 3.5) are replaced by budget × the usual ratio. All four planted one-offs are caught, with z from 11.7 to 79.4. Two ordinary months from 2024 are adjusted too, at z 3.6 and 3.7. Every adjustment is written to [docs/one_off_adjustments.csv](docs/one_off_adjustments.csv).

Four models: seasonal naive with growth, damped Holt-Winters per series, one gradient-boosting model of year-on-year growth across all 90 series, and the average of the first two. Four reconciliation options: none, bottom-up, OLS, and WLS with in-sample error variances. Every combination runs with and without cleaning, plus the budget, at ten origins from January to October 2025 with a three-month horizon. Each origin only sees earlier data, including for cleaning and error variances; a test checks how many months each model receives.

Intervals are conformal on relative errors. Errors are divided by their level's median and by the square root of the horizon, pooled across levels, and the 80th percentile is scaled back, so each level and horizon gets its own width. Six ways of setting widths are compared on the last five origins, and the one closest to 80% at every level is used.

## What the backtest shows

Cleaning helped every model: group EBITDA error went from 3.46 to 3.17 for gradient boosting and from 7.00 to 6.22 for Holt-Winters.

Bottom-up worked best for the gradient-boosting model, which is accurate at the bottom. For Holt-Winters it was the worst option (7.07), while OLS kept the same accuracy as unreconciled forecasts (6.22) and made them consistent. Unreconciled aggregates were up to €430k out of line with their own parts.

80% intervals covered 84% of outcomes at entity × line, 79% for group lines, 77% for entity EBITDA and 67% for group EBITDA. One width per level, calibrated once on the first five origins, gave 81%, 78%, 72% and 60%. Most of the gain comes from recalibrating at each origin on every month already reported, rather than once; pooling and horizon scaling on their own made group EBITDA worse. The group EBITDA figure rests on 15 test points that include the mid-2025 slowdown, so one point moves it by 6.7 percentage points, and intervals at that level are still too narrow.

## MLflow

Each run logs a parent run with the chosen configuration, origins and coverage, and a child run per configuration with its metrics. The report, leaderboard, forecast and chart are attached as artifacts. Tracking goes to a local SQLite file unless `MLFLOW_TRACKING_URI` is set, for example to a Databricks workspace. CI uploads `mlflow.db` and `docs/`.

## Limits

Three years of monthly data is short, and there are no drivers such as pipeline, headcount plan or pricing. The horizon is one quarter. The synthetic actuals were generated from the budget plus noise, which favours the budget at line level; on real data I'd expect that gap to be smaller.
