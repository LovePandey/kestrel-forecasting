"""kestrel-forecast run: backtest, pick the champion, forecast the next quarter, write
docs/, log to MLflow.

Intervals are conformal on the champion's relative errors. Several ways of setting the
half-widths are compared on origins the calibration didn't see, and the one closest to 80%
coverage at every level is used for the final forecast.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as B
from .cleaning import adjust_one_offs
from .data import build_hierarchy, load, wide
from .reconcile import reconcile

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
LEVELS = ["entity x line", "group line", "entity EBITDA", "group EBITDA"]
ALPHA = 0.20  # 80% intervals


def parse_config(name: str) -> B.Config:
    parts = [p.strip() for p in name.split("/")]
    return B.Config(parts[0], parts[1], len(parts) > 2 and parts[2] == "cleaned")


HORIZONS = (1, 2, 3)
INTERVAL_METHODS = ("level", "pooled", "pooled_h")
CALIBRATIONS = ("split", "expanding")


def _conformal_q(abs_rel: pd.Series) -> float:
    r = np.sort(np.asarray(abs_rel))
    k = min(len(r), math.ceil((len(r) + 1) * (1 - ALPHA)))
    return float(r[k - 1])


def _rel_errors(errors: pd.DataFrame) -> pd.DataFrame:
    """Absolute relative error per row, plus the month each forecast was for."""
    e = errors.assign(rel=(errors.actual / errors.forecast.where(errors.forecast.abs() > 1) - 1).abs()).dropna(subset=["rel"])
    start = pd.to_datetime(e.origin)
    return e.assign(target=[t + pd.DateOffset(months=h - 1) for t, h in zip(start, e.horizon, strict=True)])


def interval_table(errors: pd.DataFrame, method: str = "pooled_h") -> pd.DataFrame:
    """Relative half-width per level and horizon.

    level: one conformal quantile per level, the same at every horizon.
    pooled: errors divided by their level's median, one quantile over all levels, scaled back.
    pooled_h: as pooled, and also divided by sqrt(horizon) before the quantile.
    """
    e = errors if "rel" in errors else _rel_errors(errors)
    grid = pd.MultiIndex.from_product([LEVELS, HORIZONS], names=["level", "horizon"]).to_frame(index=False)
    if method == "level":
        q = grid.level.map(e.groupby("level").rel.apply(_conformal_q))
    elif method in ("pooled", "pooled_h"):
        scale = e.groupby("level").rel.median()
        h_e = np.sqrt(e.horizon) if method == "pooled_h" else 1.0
        h_g = np.sqrt(grid.horizon) if method == "pooled_h" else 1.0
        q = grid.level.map(scale) * h_g * _conformal_q(e.rel / e.level.map(scale) / h_e)
    else:
        raise ValueError(f"unknown interval method {method!r}")
    return grid.assign(q_lo=-q, q_hi=q)


def coverage(errors: pd.DataFrame, origins: list[str], method: str = "pooled_h",
             calibration: str = "expanding") -> pd.DataFrame:
    """Coverage (%) per level on the second half of origins.

    split: calibrate once on the first half of origins.
    expanding: at each test origin, calibrate on every earlier forecast whose month has
    already been reported, as a live process would.
    """
    e = _rel_errors(errors)
    test_origins = origins[len(origins) // 2:]
    if calibration == "split":
        parts = [(e[e.origin.isin(origins[: len(origins) // 2])], e[e.origin.isin(test_origins)])]
    elif calibration == "expanding":
        parts = [(e[e.target < pd.Timestamp(o)], e[e.origin == o]) for o in test_origins]
    else:
        raise ValueError(f"unknown calibration {calibration!r}")
    t = pd.concat([test.merge(interval_table(cal, method), on=["level", "horizon"]) for cal, test in parts])
    inside = (t.actual >= t.forecast * (1 + t.q_lo)) & (t.actual <= t.forecast * (1 + t.q_hi))
    return t.assign(inside=inside).groupby("level").inside.mean().mul(100).reindex(LEVELS).rename("coverage_pct").reset_index()


def compare_intervals(errors: pd.DataFrame, origins: list[str]) -> pd.DataFrame:
    """Out-of-sample coverage for every method and calibration, best first.
    Ranked by the largest gap from 80% at any level, then the mean gap."""
    rows = []
    for cal in CALIBRATIONS:
        for m in INTERVAL_METHODS:
            cov = coverage(errors, origins, m, cal).set_index("level").coverage_pct
            gap = (cov - 100 * (1 - ALPHA)).abs()
            rows.append({"method": m, "calibration": cal, **cov.to_dict(), "max gap": gap.max(), "mean gap": gap.mean()})
    return pd.DataFrame(rows).sort_values(["max gap", "mean gap"], kind="stable").reset_index(drop=True)


def final_forecast(long: pd.DataFrame, hier, cfg: B.Config, h: int, intervals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    actual_b = wide(long, "actual", hier)[hier.bottom]
    budget_b = wide(long, "budget", hier)[hier.bottom]
    train, log = adjust_one_offs(actual_b, budget_b) if cfg.clean else (actual_b, pd.DataFrame())
    bases, err_var = B.base_forecasts(train, h, hier, (cfg.model,))
    fc = reconcile(bases[cfg.model], hier.S, cfg.reconciliation, err_var)
    periods = pd.date_range(actual_b.index[-1] + pd.offsets.MonthBegin(1), periods=h, freq="MS")
    rows = [(hier.names[j], hier.levels[j], periods[k].strftime("%Y-%m"), k + 1, fc[k, j])
            for k in range(h) for j in range(len(hier.names))]
    out = pd.DataFrame(rows, columns=["series", "level", "period", "horizon", "forecast"]).merge(
        intervals, on=["level", "horizon"])
    out["lower_80"] = out.forecast * (1 + out.q_lo)
    out["upper_80"] = out.forecast * (1 + out.q_hi)
    return out.drop(columns=["q_lo", "q_hi"]).round(2), log


def chart(long: pd.DataFrame, hier, fc: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    act = wide(long, "actual", hier)
    bud = wide(long, "budget", hier)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    for ax, series, title in zip(axes, ["Group|Revenue", "Group|EBITDA"], ["Group revenue", "Group EBITDA"], strict=True):
        f = fc[fc.series == series]
        x = pd.to_datetime(f.period)
        ax.plot(act.index, act[series] / 1e6, color="#1f2937", lw=1.6, label="Actual")
        ax.plot(bud.index, bud[series] / 1e6, color="#9ca3af", lw=1.2, ls="--", label="Budget")
        ax.fill_between(x, f.lower_80 / 1e6, f.upper_80 / 1e6, color="#2563eb", alpha=0.18, label="80% interval")
        ax.plot([act.index[-1], *x], [act[series].iloc[-1] / 1e6, *(f.forecast / 1e6)], color="#2563eb", lw=2,
                label="Forecast")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("EUR m")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def log_mlflow(lb: pd.DataFrame, champion: str, cov: pd.DataFrame, interval_method: str, artifacts: list[Path],
               origins: list[str]) -> str:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("kestrel-forecasting")
    with mlflow.start_run(run_name="backtest") as parent:
        mlflow.log_params({"origins": f"{origins[0]}..{origins[-1]}", "n_origins": len(origins), "champion": champion,
                           "interval_method": interval_method})
        for r in lb.itertuples():
            with mlflow.start_run(run_name=r.config, nested=True):
                mlflow.log_param("config", r.config)
                mlflow.log_metrics({
                    "wape_entity_line": r._2, "wape_group_line": r._3, "wape_entity_ebitda": r._4,
                    "wape_group_ebitda": r._5, "wape_group_revenue": r._6, "bias_group_ebitda": r._7, "score": r.score,
                })
        mlflow.log_metrics({f"coverage_{c.level.replace(' ', '_')}": c.coverage_pct for c in cov.itertuples()})
        for a in artifacts:
            mlflow.log_artifact(str(a))
        return parent.info.run_id


def run(origins: list[str], h: int = 3, use_mlflow: bool = True,
        models: tuple[str, ...] = B.ALL_MODELS, docs: Path = DOCS) -> dict:
    long = load()
    hier = build_hierarchy(sorted(long.entity.unique()))
    errors = B.run(long, hier, origins, h, models=models)
    lb = B.leaderboard(errors)

    champion = next(c for c in lb.config if c != "budget")
    cfg = parse_config(champion)
    champ_err = errors[errors.config == champion]
    intervals = compare_intervals(champ_err, origins)
    best = intervals.iloc[0]
    cov = coverage(champ_err, origins, best.method, best.calibration)
    fc, adjustments = final_forecast(long, hier, cfg, h, interval_table(champ_err, best.method))

    docs.mkdir(parents=True, exist_ok=True)
    lb.round(2).to_csv(docs / "backtest_leaderboard.csv", index=False)
    fc.to_csv(docs / "forecast.csv", index=False)
    adjustments.to_csv(docs / "one_off_adjustments.csv", index=False, float_format="%.2f")
    chart(long, hier, fc, docs / "group_forecast.png")
    report = write_report(lb, champion, intervals, fc, adjustments, origins, errors, hier, docs)

    run_id = None
    if use_mlflow:
        run_id = log_mlflow(lb, champion, cov, f"{best.method} / {best.calibration}",
                            [docs / f for f in ("backtest_leaderboard.csv", "forecast.csv", "group_forecast.png", "report.md")],
                            origins)
    return {"champion": champion, "leaderboard": lb, "coverage": cov, "intervals": intervals, "forecast": fc,
            "adjustments": adjustments, "report": report, "mlflow_run_id": run_id}


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write_report(lb, champion, intervals, fc, adjustments, origins, errors, hier, docs: Path = DOCS) -> Path:
    b = lb.set_index("config")
    c, bud = b.loc[champion], b.loc["budget"]
    show = pd.concat([lb.head(6), lb[lb.config == "budget"]]).drop_duplicates("config").round(2)
    group = fc[fc.level.isin(["group EBITDA", "group line"]) & fc.series.isin(["Group|Revenue", "Group|EBITDA"])]
    group = group.assign(**{k: (group[k] / 1e6).round(2) for k in ("forecast", "lower_80", "upper_80")})
    group = group.rename(columns={"forecast": "forecast (EUR m)", "lower_80": "low (EUR m)", "upper_80": "high (EUR m)"})
    adj = adjustments.assign(period=pd.to_datetime(adjustments.period).dt.strftime("%Y-%m"),
                             actual=(adjustments.actual / 1e3).round(1), adjusted_to=(adjustments.adjusted_to / 1e3).round(1),
                             robust_z=adjustments.robust_z.round(1)).rename(
        columns={"actual": "actual (EUR k)", "adjusted_to": "adjusted to (EUR k)"}) if len(adjustments) else adjustments
    gap = B.coherence_gap(errors, hier, champion)

    text = f"""# Backtest and forecast report

Rolling-origin backtest: {len(origins)} origins ({origins[0]} to {origins[-1]}), 3-month horizon,
{len(hier.names)} series ({hier.n_bottom} entity x line, plus group lines, entity EBITDA and group EBITDA).
WAPE in %, lower is better. Bias in %, positive means the forecast was too high.

## Leaderboard (top 6 and the budget)

{_md(show)}

## Champion: `{champion}`

- Group EBITDA error {c['group EBITDA']:.1f}% against the budget's {bud['group EBITDA']:.1f}%; bias {c['group EBITDA bias']:+.1f}% against the budget's {bud['group EBITDA bias']:+.1f}%.
- Group revenue error {c['group revenue']:.1f}% against the budget's {bud['group revenue']:.1f}%.
- At entity x line level the budget is still more accurate ({bud['entity x line']:.1f}% against {c['entity x line']:.1f}%).
- Largest coherence gap between any forecast aggregate and its parts: EUR {gap:,.2f}.

## 80% interval coverage (out of sample)

Coverage measured on the last {len(origins) - len(origins) // 2} origins. `split` calibrates once on the first {len(origins) // 2};
`expanding` recalibrates at each test origin on every earlier forecast whose month is already reported.
`level` sets one width per level; `pooled` pools errors across levels after dividing by each level's median;
`pooled_h` also scales by the square root of the horizon. Ranked by the largest gap from 80% at any level.

{_md(intervals.round(1))}

The final forecast uses `{intervals.method[0]} / {intervals.calibration[0]}`, calibrated on all {len(origins)} origins.

## Forecast, next quarter

{_md(group[["series", "period", "forecast (EUR m)", "low (EUR m)", "high (EUR m)"]])}

Full forecast for all {len(hier.names)} series: [`forecast.csv`](forecast.csv).

## One-off adjustments applied before the final fit

{_md(adj) if len(adj) else "None."}
"""
    path = docs / "report.md"
    path.write_text(text)
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kestrel-forecast")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="backtest, pick champion, forecast, report")
    r.add_argument("--first-origin", default="2025-01")
    r.add_argument("--last-origin", default="2025-10")
    r.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args(argv)
    origins = [d.strftime("%Y-%m") for d in pd.date_range(a.first_origin + "-01", a.last_origin + "-01", freq="MS")]
    out = run(origins, use_mlflow=not a.no_mlflow)
    print(f"champion: {out['champion']}\nreport:   {out['report']}")
    if out["mlflow_run_id"]:
        print(f"mlflow:   run {out['mlflow_run_id']} (mlflow ui --backend-store-uri sqlite:///mlflow.db)")
    return 0
