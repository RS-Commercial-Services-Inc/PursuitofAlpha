"""Recompute cost, entry timing and conditional bootstrap diagnostics on a private run."""

import argparse
import csv

import numpy as np
import pandas as pd

from modules.backtesting_workflow import COMMISSION
from modules.sensitivity import (
    chain,
    design_groups,
    fit_windows,
    intervals,
    replay,
    scenarios,
)
from pipelines.audit import aggregate
from pipelines.backtest_pipeline import load_run
from pipelines.reports import record_run
from pipelines.settings import METRICS


def save_rows(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    bundle, data = load_run()
    windows = list(fit_windows(data))
    if not windows[0].bars.index.equals(
        windows[4].bars.index.append(windows[5].bars.index)
    ):
        raise ValueError("The two designs do not cover the same timestamps")
    target = METRICS / "sensitivity"
    target.mkdir(exist_ok=True, parents=True)
    base = [replay(w, COMMISSION * 10000) for w in windows]
    # Account trajectories can encode underlying prices. Keep this file private.
    panels = []
    for w, trial in zip(windows, base):
        frame = pd.DataFrame(
            dict(
                window=w.name,
                timestamp=w.bars.index,
                probability=w.scores,
                strategy_equity=trial.strategy,
                passive_equity=trial.passive,
            )
        )
        frame["label"] = pd.Series(w.labels, dtype="Int64")
        panels.append(frame)
    pd.concat(panels).to_csv(METRICS / "private_per_bar.csv", index=False)
    print("Snapshot:", bundle["sha256"], flush=True)
    save_rows(target / "aggregates.csv", map(aggregate, base))
    save_rows(target / "intervals.csv", intervals(base))
    timing = []
    for offset in range(4):
        trials = base if not offset else [replay(w, 5, offset) for w in windows]
        for name, group in design_groups(trials):
            timing.append(dict(delay_bars=offset, **chain(group, name).summary()))
    save_rows(target / "starts.csv", timing)
    costs = list(scenarios(windows))
    save_rows(target / "costs.csv", costs)
    record_run(
        target,
        bundle["sha256"],
        bundle["model"],
        reports=("aggregates.csv", "intervals.csv", "starts.csv", "costs.csv"),
    )
    print("bps | fixed | passive | chained folds | passive | difference")
    for row in costs:
        if row["window"] == "folds_1_5":
            hold = next(
                r
                for r in costs
                if r["bps_per_side"] == row["bps_per_side"] and r["window"] == "holdout"
            )
            print(
                f"{row['bps_per_side']:5.2f} {hold['strategy_return']:8.3%} "
                f"{hold['buy_hold_return']:8.3%} {row['strategy_return']:8.3%} "
                f"{row['buy_hold_return']:8.3%} {row['excess_return']:9.4%}"
            )
    for name, mean in zip(("sma_10", "sma_30"), (10, 30)):
        cutoff = windows[0].bars.index[0]
        trained = data.loc[data.index < cutoff].iloc[:-3][name]
        print(
            f"SMA {mean} above training maximum: "
            f"{np.mean(windows[0].bars[name] > trained.max()):.2%}"
        )


if __name__ == "__main__":
    main()
