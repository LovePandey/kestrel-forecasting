# Backtest and forecast report

Rolling-origin backtest: 10 origins (2025-01 to 2025-10), 3-month horizon,
90 series (72 entity x line, plus group lines, entity EBITDA and group EBITDA).
WAPE in %, lower is better. Bias in %, positive means the forecast was too high.

## Leaderboard (top 6 and the budget)

| config | entity x line | group line | entity EBITDA | group EBITDA | group revenue | group EBITDA bias | score |
|---|---|---|---|---|---|---|---|
| gbm / bottom_up / cleaned | 3.94 | 1.67 | 9.91 | 3.17 | 1.48 | 1.4 | 4.67 |
| gbm / bottom_up | 4.01 | 1.78 | 10.17 | 3.46 | 1.63 | 0.53 | 4.85 |
| budget | 3.05 | 2.27 | 9.64 | 7.13 | 2.41 | 6.64 | 5.53 |
| combo / wls / cleaned | 3.94 | 2.34 | 10.77 | 6.06 | 2.63 | 4.39 | 5.78 |
| combo / bottom_up / cleaned | 3.94 | 2.43 | 10.58 | 6.28 | 2.78 | 3.6 | 5.81 |
| combo / bottom_up | 3.94 | 2.43 | 10.59 | 6.3 | 2.77 | 3.53 | 5.82 |

## Champion: `gbm / bottom_up / cleaned`

- Group EBITDA error 3.2% against the budget's 7.1%; bias +1.4% against the budget's +6.6%.
- Group revenue error 1.5% against the budget's 2.4%.
- At entity x line level the budget is still more accurate (3.1% against 3.9%).
- Largest coherence gap between any forecast aggregate and its parts: EUR 0.00.

## 80% interval coverage (out of sample)

Calibrated on the first 5 origins, measured on the last 5.

| level | coverage_pct |
|---|---|
| entity x line | 80.8 |
| group line | 78.3 |
| entity EBITDA | 71.9 |
| group EBITDA | 60.0 |

## Forecast, next quarter

| series | period | forecast (EUR m) | low (EUR m) | high (EUR m) |
|---|---|---|---|---|
| Group|Revenue | 2026-01 | 12.59 | 12.28 | 12.9 |
| Group|EBITDA | 2026-01 | 4.63 | 4.39 | 4.88 |
| Group|Revenue | 2026-02 | 13.14 | 12.82 | 13.47 |
| Group|EBITDA | 2026-02 | 5.02 | 4.75 | 5.29 |
| Group|Revenue | 2026-03 | 13.79 | 13.45 | 14.13 |
| Group|EBITDA | 2026-03 | 5.27 | 4.99 | 5.55 |

Full forecast for all 90 series: [`forecast.csv`](forecast.csv).

## One-off adjustments applied before the final fit

| series | period | actual (EUR k) | adjusted to (EUR k) | robust_z |
|---|---|---|---|---|
| NL01|Personnel | 2024-06 | 302.4 | 334.1 | -3.6 |
| FR01|COGS | 2024-08 | 395.9 | 366.4 | 3.7 |
| UK01|COGS | 2025-09 | 121.5 | 327.8 | -26.2 |
| FR01|Professional fees | 2025-11 | 132.2 | 32.0 | 71.6 |
| DE02|Marketing | 2025-12 | 209.5 | 154.2 | 11.7 |
| RO01|IT & Software | 2025-12 | 85.2 | 29.3 | 79.4 |
