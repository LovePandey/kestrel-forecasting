"""Monthly actuals by entity and P&L line, and the hierarchy that ties them together.

Bottom level: 9 entities x 8 P&L lines = 72 series. Above them:
  - 8 line totals across the group (sum of the entities)
  - 9 entity EBITDAs (revenue minus every cost line)
  - 1 group EBITDA
Aggregates are rows of a summing matrix S with +1/-1 weights, so "coherent" means more
than totals adding up: every EBITDA equals revenue minus costs at every level.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "budget_vs_actual.parquet"
LINES = ["Revenue", "COGS", "Personnel", "Marketing", "IT & Software", "Facilities", "Travel", "Professional fees"]


def load(path: Path = DATA) -> pd.DataFrame:
    """Long frame: entity, pl_line, period, actual, budget. Suspense is excluded (it's a close
    finding to fix, not a line to forecast)."""
    df = pd.read_parquet(path)
    df = df[df.pl_line.isin(LINES)]
    df["period"] = pd.to_datetime(df["period"]).dt.to_period("M").dt.to_timestamp()
    out = (df.groupby(["entity", "pl_line", "period"], as_index=False)[["actual", "budget"]].sum())
    out[["actual", "budget"]] = out[["actual", "budget"]].astype(float)
    return out


@dataclass(frozen=True)
class Hierarchy:
    bottom: list[str]            # "DE01|Revenue"
    names: list[str]             # all series, bottom first
    levels: list[str]            # level label per series
    S: np.ndarray                # (n_all, n_bottom)

    @property
    def n_bottom(self) -> int:
        return len(self.bottom)

    def index(self, name: str) -> int:
        return self.names.index(name)


def build_hierarchy(entities: list[str], lines: list[str] = LINES) -> Hierarchy:
    bottom = [f"{e}|{line}" for e in entities for line in lines]
    rows, names, levels = [], [], []

    def add(name: str, level: str, weights: dict[str, float]):
        r = np.zeros(len(bottom))
        for b, w in weights.items():
            r[bottom.index(b)] = w
        rows.append(r)
        names.append(name)
        levels.append(level)

    for b in bottom:
        add(b, "entity x line", {b: 1.0})
    for line in lines:
        add(f"Group|{line}", "group line", {f"{e}|{line}": 1.0 for e in entities})
    sign = {line: (1.0 if line == "Revenue" else -1.0) for line in lines}
    for e in entities:
        add(f"{e}|EBITDA", "entity EBITDA", {f"{e}|{line}": sign[line] for line in lines})
    add("Group|EBITDA", "group EBITDA", {f"{e}|{line}": sign[line] for e in entities for line in lines})
    return Hierarchy(bottom, names, levels, np.vstack(rows))


def wide(long: pd.DataFrame, value: str, h: Hierarchy) -> pd.DataFrame:
    """Periods x all hierarchy series, aggregates computed through S."""
    b = (long.assign(series=long.entity + "|" + long.pl_line)
             .pivot_table(index="period", columns="series", values=value, aggfunc="sum")
             .reindex(columns=h.bottom).fillna(0.0).sort_index())
    return pd.DataFrame(b.to_numpy() @ h.S.T, index=b.index, columns=h.names)
