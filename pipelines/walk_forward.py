"""Report the five fixed expanding-window evaluations on the same snapshot."""

import argparse

import pandas as pd

from modules.validation import walk_forward
from pipelines.backtest_pipeline import load_run
from pipelines.settings import METRICS
from pipelines.train_pipeline import format_auc


def run_folds(data, digest):
    """Refit from scratch per fold, without reusing the holdout classifier."""
    rows = walk_forward(data)
    METRICS.mkdir(exist_ok=True)
    pd.DataFrame(rows).assign(sha256=digest).to_csv(METRICS / "walk_forward.csv", index=False)
    print("Walk-forward | AAPL 1h | five fresh accounts, expanding training history")
    print(
        "Fold  Test dates (New York)    AUC     Return   Max DD   B&H ret   B&H DD   Fills  Rejected"
    )
    for row in rows:
        print(
            f"{row['fold']:>4}  {row['test_start']:%Y-%m-%d}..{row['test_end']:%Y-%m-%d}"
            f"  {format_auc(row['auc']):>6}  {row['strategy_return']:>8.2%}"
            f"  {row['max_drawdown']:>7.2%}  {row['buy_hold_return']:>8.2%}"
            f"  {row['buy_hold_max_drawdown']:>7.2%}  {row['entries']:>6}  {row['rejected']:>8}"
        )
    print(
        "Fills on zero-volume bars by fold (strategy / buy-and-hold): "
        + ", ".join(f"{r['zero_volume_fills']}/{r['buy_hold_zero_volume_fills']}" for r in rows)
    )
    print("Fold metrics: metrics/walk_forward.csv")
    return rows


def main() -> None:
    argparse.ArgumentParser(description="Refit five folds on the saved snapshot").parse_args()
    bundle, data = load_run()
    run_folds(data, bundle["sha256"])


if __name__ == "__main__":
    main()
