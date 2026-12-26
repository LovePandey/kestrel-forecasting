import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kestrel_forecast import backtest as B  # noqa: E402
from kestrel_forecast import models as M  # noqa: E402
from kestrel_forecast.cleaning import adjust_one_offs  # noqa: E402
from kestrel_forecast.data import LINES, build_hierarchy, load, wide  # noqa: E402
from kestrel_forecast.reconcile import insample_error_var, reconcile  # noqa: E402

FAST = ("seasonal_naive", "gbm")


@pytest.fixture(scope="module")
def long():
    return load()


@pytest.fixture(scope="module")
def hier(long):
    return build_hierarchy(sorted(long.entity.unique()))


# ------------------------------------------------------------------ hierarchy

def test_hierarchy_shape_and_ebitda_signs(hier):
    assert hier.S.shape == (90, 72)
    row = hier.S[hier.index("DE02|EBITDA")]
    assert row[hier.bottom.index("DE02|Revenue")] == 1
    assert all(row[hier.bottom.index(f"DE02|{line}")] == -1 for line in LINES if line != "Revenue")
    assert row.sum() == 1 - (len(LINES) - 1)


def test_aggregates_are_coherent(long, hier):
    w = wide(long, "actual", hier)
    ebitda = w[[f"DE01|{line}" for line in LINES]].to_numpy() @ np.array([1] + [-1] * (len(LINES) - 1))
    np.testing.assert_allclose(w["DE01|EBITDA"], ebitda)
    np.testing.assert_allclose(w["Group|Revenue"], w[[b for b in hier.bottom if b.endswith("|Revenue")]].sum(axis=1))


# ------------------------------------------------------------------ reconciliation

@pytest.mark.parametrize("method", ["bottom_up", "ols", "wls"])
def test_reconciled_forecasts_are_coherent(hier, method):
    rng = np.random.default_rng(1)
    base = rng.normal(100, 30, (3, len(hier.names)))  # deliberately incoherent
    out = reconcile(base, hier.S, method, error_var=rng.uniform(1, 5, len(hier.names)))
    np.testing.assert_allclose(out, out[:, : hier.n_bottom] @ hier.S.T, atol=1e-6)


def test_ols_leaves_coherent_forecasts_unchanged(hier):
    bottom = np.random.default_rng(2).normal(100, 10, (3, hier.n_bottom))
    coherent = bottom @ hier.S.T
    np.testing.assert_allclose(reconcile(coherent, hier.S, "ols"), coherent, atol=1e-6)


def test_wls_trusts_less_noisy_series_more(hier):
    """If the group EBITDA forecast is far more reliable than its parts, WLS should keep it."""
    base = np.ones((1, len(hier.names))) * 100
    j = hier.index("Group|EBITDA")
    base[0, j] = 5_000
    var = np.ones(len(hier.names))
    var[j] = 1e-6
    out = reconcile(base, hier.S, "wls", var)
    assert out[0, j] == pytest.approx(5_000, rel=0.01)


# ------------------------------------------------------------------ models

def _seasonal(T=36, n=3, growth=0.01, noise=0.0, seed=0):
    t = np.arange(T)
    season = 1 + 0.1 * np.sin(2 * np.pi * t / 12)
    y = np.outer(100 * (1 + growth) ** t * season, np.arange(1, n + 1))
    return y + np.random.default_rng(seed).normal(0, noise, y.shape)


def test_seasonal_naive_repeats_a_flat_season():
    y = _seasonal(growth=0.0)
    np.testing.assert_allclose(M.seasonal_naive(y, 3), y[-12:-9], rtol=1e-9)


def test_gbm_learns_growth_and_season():
    y = _seasonal(T=48, growth=0.015, noise=0.5)
    train, test = y[:-3], y[-3:]
    months = (np.arange(45) % 12) + 1
    fc = M.gbm(train, 3, months)
    assert np.mean(np.abs(fc - test) / test) < 0.03


def test_ets_shapes_and_zero_series():
    y = _seasonal(T=30)
    y[:, 1] = 0
    fc = M.ets(y, 3)
    assert fc.shape == (3, 3) and np.all(fc[:, 1] == 0)


# ------------------------------------------------------------------ one-off cleaning

def test_cleaning_finds_the_planted_one_offs(long, hier):
    actual = wide(long, "actual", hier)[hier.bottom]
    budget = wide(long, "budget", hier)[hier.bottom]
    _, log = adjust_one_offs(actual, budget)
    strong = {(r.series, r.period.strftime("%Y-%m")) for r in log.itertuples() if abs(r.robust_z) > 10}
    assert strong == {("FR01|Professional fees", "2025-11"), ("DE02|Marketing", "2025-12"),
                      ("UK01|COGS", "2025-09"), ("RO01|IT & Software", "2025-12")}


def test_cleaning_leaves_clean_data_alone():
    idx = pd.date_range("2023-01-01", periods=36, freq="MS")
    budget = pd.DataFrame(_seasonal(), index=idx, columns=list("abc"))
    actual = budget * (1 + np.random.default_rng(3).normal(0, 0.01, budget.shape))
    adjusted, log = adjust_one_offs(actual, budget, threshold=5)
    assert log.empty and adjusted.equals(actual)


# ------------------------------------------------------------------ backtest

def test_backtest_never_sees_the_future(long, hier, monkeypatch):
    seen = []

    def spy(y, h, months=None):
        seen.append(len(y))
        return np.zeros((h, y.shape[1]))

    monkeypatch.setitem(M.MODELS, "seasonal_naive", spy)
    B.run(long, hier, ["2025-03", "2025-06"], h=3, models=("seasonal_naive",), recons=("base",), clean_options=(False,))
    # 2023-01 .. 2025-02 is 26 months; 2023-01 .. 2025-05 is 29
    assert seen == [26, 29]


def test_backtest_scores_budget_and_reconciled_configs_are_coherent(long, hier):
    err = B.run(long, hier, ["2025-04", "2025-08"], h=3, models=FAST, recons=("base", "bottom_up", "wls"),
                clean_options=(True,))
    lb = B.leaderboard(err)
    assert "budget" in set(lb.config)
    assert B.coherence_gap(err, hier, "gbm / bottom_up / cleaned") < 0.01
    assert B.coherence_gap(err, hier, "gbm / wls / cleaned") < 0.01
    assert B.coherence_gap(err, hier, "gbm / base / cleaned") > 1_000


def test_insample_variance_is_positive(long, hier):
    w = wide(long, "actual", hier).to_numpy()
    assert (insample_error_var(w) > 0).all()


# ------------------------------------------------------------------ intervals

def _errors(rows):
    """rows of (origin, horizon, level, rel): forecast 100, actual 100 * (1 + rel)."""
    df = pd.DataFrame(rows, columns=["origin", "horizon", "level", "rel"])
    return df.assign(forecast=100.0, actual=100.0 * (1 + df.rel)).drop(columns="rel")


def test_interval_methods_scale_as_documented():
    from kestrel_forecast import pipeline as P

    rng = np.random.default_rng(4)
    rows = [(f"2025-{o:02d}", h, lv, rng.uniform(0, 0.1) * k)
            for o in range(1, 6) for h in (1, 2, 3) for k, lv in enumerate(P.LEVELS, 1) for _ in range(5)]
    err = _errors(rows)
    level = P.interval_table(err, "level").set_index(["level", "horizon"]).q_hi
    assert level.groupby("level").nunique().eq(1).all()  # same width at every horizon
    pooled_h = P.interval_table(err, "pooled_h").set_index(["level", "horizon"]).q_hi
    np.testing.assert_allclose(pooled_h.xs(3, level="horizon") / pooled_h.xs(1, level="horizon"), np.sqrt(3))
    pooled = P.interval_table(err, "pooled").set_index(["level", "horizon"]).q_hi.xs(1, level="horizon")
    rel = (err.actual / err.forecast - 1).abs()
    medians = rel.groupby(err.level).median().reindex(pooled.index)
    np.testing.assert_allclose(pooled / pooled.iloc[0], medians / medians.iloc[0])


def test_expanding_calibration_only_uses_reported_months():
    """Forecasts for months not yet reported at a test origin carry wide errors; if the
    calibration saw them, the narrow-error test points would be covered."""
    from kestrel_forecast import pipeline as P

    origins = ["2025-01", "2025-02", "2025-03", "2025-04"]
    rows = []
    for i, o in enumerate(origins):
        for h in (1, 2, 3):
            if i >= 2:
                rel = 0.05  # test origins
            else:
                target_month = i + h  # 1-based month of the forecast target
                rel = 0.01 if target_month < 3 else 0.10  # not yet reported at the first test origin
            rows.append((o, h, "group EBITDA", rel))
    cov = P.coverage(_errors(rows), origins, "level", "expanding").set_index("level").coverage_pct
    # 2025-03 calibrates on Jan and Feb only (0% covered); by 2025-04 March is reported (100%).
    # With a leak both origins would be fully covered.
    assert cov["group EBITDA"] == 50


# ------------------------------------------------------------------ end to end

def test_pipeline_end_to_end(tmp_path, monkeypatch):
    from kestrel_forecast import pipeline as P

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    out = P.run([f"2025-{m:02d}" for m in range(3, 9)], models=FAST, docs=tmp_path / "docs", use_mlflow=True)
    fc = out["forecast"]
    assert set(fc.period) == {"2026-01", "2026-02", "2026-03"}
    assert (fc.lower_80 <= fc.forecast).all() and (fc.forecast <= fc.upper_80).all()
    for f in ("report.md", "forecast.csv", "group_forecast.png", "backtest_leaderboard.csv"):
        assert (tmp_path / "docs" / f).exists()
    assert out["mlflow_run_id"]
    iv = out["intervals"]
    assert len(iv) == 6 and iv["max gap"].is_monotonic_increasing
