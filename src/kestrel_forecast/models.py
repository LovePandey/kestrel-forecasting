"""Base forecasters. Each takes a (T x n) history and returns an (h x n) forecast.

  seasonal_naive   same month last year, scaled by last year's growth. The baseline to beat.
  ets              damped-trend Holt-Winters per series (statsmodels).
  gbm              one global gradient-boosting model of year-on-year growth across all 90
                   series, recursive multi-step. Pools evidence instead of fitting each
                   series on 24-35 points.
  combo            equal-weight average of ets and seasonal_naive (built in the backtest
                   from the two base forecasts, so it costs nothing extra).
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def seasonal_naive(y: np.ndarray, h: int, months: np.ndarray | None = None) -> np.ndarray:
    s = 12
    last, prev = y[-s:], y[-2 * s:-s]
    growth = np.where(np.abs(prev.sum(0)) > 0, last.sum(0) / np.where(prev.sum(0) == 0, 1, prev.sum(0)), 1.0)
    growth = np.clip(growth, 0.5, 2.0)
    return np.vstack([y[-s + (i % s)] * growth ** (1 + i // s) for i in range(h)])


def ets(y: np.ndarray, h: int, months: np.ndarray | None = None) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    out = np.empty((h, y.shape[1]))
    for j in range(y.shape[1]):
        col = y[:, j]
        if np.allclose(col, 0):
            out[:, j] = 0.0
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit = ExponentialSmoothing(col, trend="add", damped_trend=True, seasonal="add",
                                           seasonal_periods=12, initialization_method="estimated").fit()
                out[:, j] = fit.forecast(h)
            except (ValueError, np.linalg.LinAlgError):
                out[:, j] = seasonal_naive(col[:, None], h)[:, 0]
    return out


LAGS = (1, 2, 3)


def gbm(y: np.ndarray, h: int, months: np.ndarray) -> np.ndarray:
    """Global model of year-on-year growth: g_t = y_t / y_(t-12) - 1.

    Modelling growth instead of levels takes seasonality out of the problem, so the
    trees only have to learn how growth evolves, shared across all 90 series. The
    forecast is last year's same month x (1 + predicted growth), built recursively.
    """
    T, n = y.shape
    base = np.where(np.abs(y[:-12]) < 1e-9, np.nan, y[:-12])
    g = np.clip(y[12:] / base - 1, -0.9, 2.0)          # growth series, length T-12
    g = np.nan_to_num(g)
    X, target = [], []
    for j in range(n):
        for t in range(max(LAGS), g.shape[0]):
            X.append([g[t - lag, j] for lag in LAGS] + [months[t + 12], j / n])
            target.append(g[t, j])
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                                          min_samples_leaf=20, l2_regularization=1.0, random_state=7)
    model.fit(np.array(X), np.array(target))

    g_ext = np.vstack([g, np.zeros((h, n))])
    y_ext = np.vstack([y, np.zeros((h, n))])
    for step in range(h):
        tg, ty = g.shape[0] + step, T + step
        m = (months[-1] + step) % 12 + 1
        g_ext[tg] = model.predict(np.array([[g_ext[tg - lag, j] for lag in LAGS] + [m, j / n] for j in range(n)]))
        y_ext[ty] = y_ext[ty - 12] * (1 + g_ext[tg])
    return y_ext[T:]


MODELS = {"seasonal_naive": seasonal_naive, "ets": ets, "gbm": gbm}
