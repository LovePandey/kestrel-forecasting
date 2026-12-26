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

Coverage measured on the last 5 origins. `split` calibrates once on the first 5;
`expanding` recalibrates at each test origin on every earlier forecast whose month is already reported.
`level` sets one width per level; `pooled` pools errors across levels after dividing by each level's median;
`pooled_h` also scales by the square root of the horizon. Ranked by the largest gap from 80% at any level.

| method | calibration | entity x line | group line | entity EBITDA | group EBITDA | max gap | mean gap |
|---|---|---|---|---|---|---|---|
| pooled_h | expanding | 83.5 | 79.2 | 77.0 | 66.7 | 13.3 | 5.2 |
| level | expanding | 80.7 | 77.5 | 70.4 | 66.7 | 13.3 | 6.6 |
| level | split | 80.8 | 78.3 | 71.9 | 60.0 | 20.0 | 7.7 |
| pooled_h | split | 82.9 | 79.2 | 78.5 | 53.3 | 26.7 | 8.0 |
| pooled | expanding | 80.1 | 75.0 | 74.1 | 53.3 | 26.7 | 9.4 |
| pooled | split | 80.6 | 75.0 | 74.8 | 46.7 | 33.3 | 11.0 |

The final forecast uses `pooled_h / expanding`, calibrated on all 10 origins.

## Forecast, next quarter

| series | period | forecast (EUR m) | low (EUR m) | high (EUR m) |
|---|---|---|---|---|
| Group|Revenue | 2026-01 | 12.59 | 12.37 | 12.8 |
| Group|EBITDA | 2026-01 | 4.63 | 4.49 | 4.78 |
| Group|Revenue | 2026-02 | 13.14 | 12.83 | 13.46 |
| Group|EBITDA | 2026-02 | 5.02 | 4.8 | 5.24 |
| Group|Revenue | 2026-03 | 13.79 | 13.38 | 14.2 |
| Group|EBITDA | 2026-03 | 5.27 | 4.98 | 5.56 |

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
