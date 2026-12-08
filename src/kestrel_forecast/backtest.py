"""Rolling-origin backtest: every model x reconciliation x cleaning combination, every origin.

For each origin month the models see only data before it (cleaning included: one-offs
are detected inside the training window only), forecast the next h months, and are
scored against the actuals as reported. The budget is scored the same way, so the
question "does the model beat the plan?" gets a straight answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cleaning import adjust_one_offs
from .data import Hierarchy, wide
from .models import MODELS
from .reconcile import insample_error_var, reconcile

RECONCILERS = ("base", "bottom_up", "ols", "wls")


@dataclass(frozen=True)
class Config:
    model: str
    reconciliation: str
    clean: bool

    @property
    def name(self) -> str:
        return f"{self.model} / {self.reconciliation}{' / cleaned' if self.clean else ''}"


ALL_MODELS = (*MODELS, "combo")


def base_forecasts(train_bottom: pd.DataFrame, h: int, hier: Hierarchy,
                   models: tuple[str, ...]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Base forecasts for every series (aggregates forecast directly, not summed)."""
    y_all = train_bottom.to_numpy() @ hier.S.T
    months = train_bottom.index.month.to_numpy()
    need = set(models) | ({"ets", "seasonal_naive"} if "combo" in models else set())
    out = {m: MODELS[m](y_all, h, months) for m in MODELS if m in need}
    if "combo" in models:
        out["combo"] = (out["ets"] + out["seasonal_naive"]) / 2
    return {m: out[m] for m in models}, insample_error_var(y_all)


def run(long: pd.DataFrame, hier: Hierarchy, origins: list[str], h: int = 3,
        models: tuple[str, ...] = ALL_MODELS, recons: tuple[str, ...] = RECONCILERS,
        clean_options: tuple[bool, ...] = (False, True)) -> pd.DataFrame:
    actual_b = wide(long, "actual", hier)[hier.bottom]
    budget_b = wide(long, "budget", hier)[hier.bottom]
    actual_all = actual_b.to_numpy() @ hier.S.T
    budget_all = budget_b.to_numpy() @ hier.S.T
    periods = actual_b.index
    rows = []

    for origin in origins:
        o = periods.get_loc(pd.Timestamp(origin))
        target = slice(o, o + h)
        truth = actual_all[target]
        if len(truth) < h:
            raise ValueError(f"origin {origin} + {h} months runs past the data")

        def record(cfg_name, model, recon, clean, fc, origin=origin, truth=truth):
            for k in range(h):
                for j, name in enumerate(hier.names):
                    rows.append((cfg_name, model, recon, clean, origin, k + 1, name, hier.levels[j],
                                 truth[k, j], fc[k, j]))

        record("budget", "budget", "-", False, budget_all[target])

        for clean in clean_options:
            train = actual_b.iloc[:o]
            if clean:
                train, _ = adjust_one_offs(train, budget_b.iloc[:o])
            bases, err_var = base_forecasts(train, h, hier, models)
            for model, base in bases.items():
                for recon in recons:
                    fc = reconcile(base, hier.S, recon, err_var)
                    cfg = Config(model, recon, clean)
                    record(cfg.name, model, recon, clean, fc)

    return pd.DataFrame(rows, columns=["config", "model", "reconciliation", "clean", "origin", "horizon",
                                       "series", "level", "actual", "forecast"])


def wape(g: pd.DataFrame) -> float:
    return float((g.actual - g.forecast).abs().sum() / g.actual.abs().sum() * 100)


def bias(g: pd.DataFrame) -> float:
    return float((g.forecast - g.actual).sum() / g.actual.abs().sum() * 100)


def leaderboard(errors: pd.DataFrame) -> pd.DataFrame:
    """WAPE (%) per config at each level, plus group revenue and group EBITDA on their own.
    Ranked by the mean of the level WAPEs."""
    levels = ["entity x line", "group line", "entity EBITDA", "group EBITDA"]
    out = []
    for cfg, g in errors.groupby("config", sort=False):
        row = {"config": cfg}
        for lv in levels:
            row[lv] = wape(g[g.level == lv])
        row["group revenue"] = wape(g[g.series == "Group|Revenue"])
        row["group EBITDA bias"] = bias(g[g.series == "Group|EBITDA"])
        row["score"] = np.mean([row[lv] for lv in levels])
        out.append(row)
    return pd.DataFrame(out).sort_values("score").reset_index(drop=True)


def coherence_gap(errors: pd.DataFrame, hier: Hierarchy, config: str) -> float:
    """Largest absolute difference (EUR) between a forecast aggregate and the same aggregate
    rebuilt from its bottom-level forecasts. Zero means the forecast is coherent."""
    g = errors[errors.config == config].pivot_table(index=["origin", "horizon"], columns="series",
                                                    values="forecast")[hier.names]
    rebuilt = g[hier.bottom].to_numpy() @ hier.S.T
    return float(np.abs(g.to_numpy() - rebuilt).max())
