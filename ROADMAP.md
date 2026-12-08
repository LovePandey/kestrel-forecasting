# Roadmap

Worked top to bottom, one item per pull request. Tick the box in the same PR that does the work.

- [ ] **Better group-level intervals.** Group EBITDA coverage is 60% against a target of 80%. Try pooling relative errors across levels and scaling by horizon; pick the option whose out-of-sample coverage is closest to 80% at every level. Report before and after in docs/report.md.
- [ ] **Volume driver.** Add monthly transaction volume (derived from transaction revenue / 0.85, as in kestrel-finops) as a feature for the global model. Keep it only if the backtest improves; record the result either way.
- [ ] **Full-year horizon.** A 12-month backtest with origins in H2 2024, reported separately from the 3-month results, with the budget as benchmark.
- [ ] **Faster CI.** Cache ETS fits per origin so `kestrel-forecast run` finishes in under 40 seconds; assert the leaderboard is unchanged.
