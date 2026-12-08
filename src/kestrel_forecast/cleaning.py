"""One-off adjustment before forecasting.

A €500k legal settlement booked in one month will drag every statistical model's next
forecast upwards. Controllers adjust for one-offs by hand; this does it the same way the
GL anomaly detector in fpa-ai-toolkit does: score actual/budget per series with a robust
z-score (median and MAD), and replace flagged months with budget x the series' usual ratio.
Every adjustment is returned so it can be reviewed, not just silently applied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def adjust_one_offs(actual: pd.DataFrame, budget: pd.DataFrame, threshold: float = 3.5,
                    min_abs: float = 10_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bottom-level wide frames in, (adjusted actuals, adjustment log) out."""
    ratio = actual / budget.replace(0, np.nan)
    med = ratio.median()
    mad = (ratio - med).abs().median().replace(0, np.nan)
    z = 0.6745 * (ratio - med) / mad
    expected = budget * med
    flag = (z.abs() > threshold) & ((actual - expected).abs() >= min_abs)

    adjusted = actual.where(~flag, expected)
    log = []
    for period, series in zip(*np.where(flag.to_numpy()), strict=True):
        log.append({
            "series": actual.columns[series], "period": actual.index[period],
            "actual": actual.iat[period, series], "adjusted_to": expected.iat[period, series],
            "robust_z": z.iat[period, series],
        })
    return adjusted, pd.DataFrame(log, columns=["series", "period", "actual", "adjusted_to", "robust_z"])
