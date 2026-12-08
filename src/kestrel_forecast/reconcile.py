"""Forecast reconciliation: make independently forecast series agree with the hierarchy.

Forecast every series on its own and the entity revenues won't add up to the group
revenue forecast, and EBITDA won't equal revenue minus costs. Reconciliation projects
the base forecasts onto the coherent subspace: y_tilde = S P y_hat.

  base         no reconciliation (incoherent, for comparison)
  bottom_up    P picks the bottom series; aggregates are sums of entity x line forecasts
  ols          P = (S'S)^-1 S'                      every series weighted equally
  wls          P = (S'W^-1 S)^-1 S'W^-1             W = in-sample error variance per series,
                                                    so noisy series are trusted less (MinT, diagonal)
"""

from __future__ import annotations

import numpy as np


def projection(S: np.ndarray, method: str, error_var: np.ndarray | None = None) -> np.ndarray | None:
    n_all, m = S.shape
    if method == "base":
        return None
    if method == "bottom_up":
        return np.hstack([np.eye(m), np.zeros((m, n_all - m))])
    if method == "ols":
        return np.linalg.solve(S.T @ S, S.T)
    if method == "wls":
        if error_var is None:
            raise ValueError("wls needs error_var")
        w_inv = 1.0 / np.maximum(error_var, 1e-9 * error_var.max())
        StW = S.T * w_inv
        return np.linalg.solve(StW @ S, StW)
    raise ValueError(method)


def reconcile(base: np.ndarray, S: np.ndarray, method: str, error_var: np.ndarray | None = None) -> np.ndarray:
    """base: (h x n_all) base forecasts. Returns (h x n_all) reconciled forecasts."""
    P = projection(S, method, error_var)
    return base if P is None else base @ P.T @ S.T


def insample_error_var(y: np.ndarray) -> np.ndarray:
    """Variance of year-on-year differences per series: a cheap, scale-aware noise estimate
    that needs no model fit and no look at the test window."""
    err = y[12:] - y[:-12]
    return err.var(0) + 1e-6
