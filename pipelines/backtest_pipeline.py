"""Backtest the saved holdout using the training run's immutable input."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from modules.backtesting_workflow import backtest_report
from modules.split_ties import POLICY
from pipelines.settings import METRICS, MODEL_PATH, SNAPSHOTS, load_features


def load_run():
    """Refuse a missing, stale or misaligned model instead of fetching a new window."""
    if not MODEL_PATH.is_file():
        raise SystemExit("No trained model. Run make train first.")
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "snapshot" not in bundle:
        raise SystemExit("Incompatible model. Run make train again.")
    if getattr(bundle.get("model"), "split_policy_", None) != POLICY:
        raise SystemExit(
            "This model predates the current split policy. Refit with make train."
        )
    data, source = load_features(snapshot=Path(bundle["snapshot"]))
    if source["sha256"] != bundle["sha256"]:
        raise ValueError("Model and snapshot do not match")
    return bundle, data


def test_window(bundle, data):
    """Check both sides of the boundary for standalone backtest and evaluation."""
    unseen = data.loc[data.index > bundle["last_seen"]]
    if (
        len(unseen) != bundle["test_bars"]
        or unseen.index[0] != bundle["test_start"]
        or unseen.index[-1] != bundle["test_end"]
        or bundle["last_seen"] not in data.index
    ):
        raise ValueError("Test window differs from training run")
    return unseen


def backtest(bundle, data):
    """Publish local metrics for the 80/20 split."""
    unseen = test_window(bundle, data)
    report = backtest_report(bundle["model"], unseen)
    info = {k: v for k, v in bundle.items() if k != "model"}
    # Record the logical snapshot key, never a machine-specific absolute path.
    info["snapshot"] = (SNAPSHOTS / Path(bundle["snapshot"]).name).as_posix()
    METRICS.mkdir(exist_ok=True)
    pd.DataFrame([{**info, **report}]).to_csv(METRICS / "holdout.csv", index=False)
    print(f"Test: {unseen.index[0]} to {unseen.index[-1]} ({len(unseen)} bars)")
    print(f"Final portfolio value: {report['final_value']:.2f}")
    print(
        f"Strategy return: {report['strategy_return']:.2%} | Max drawdown: {report['max_drawdown']:.2%}"
    )
    print(
        f"Buy-and-hold return: {report['buy_hold_return']:.2%}"
        f" | Max drawdown: {report['buy_hold_max_drawdown']:.2%}"
    )
    print(f"Filled entries: {report['entries']} | Rejected: {report['rejected']}")
    print(
        f"Fills on zero-volume bars: strategy {report['zero_volume_fills']}"
        f" | buy-and-hold {report['buy_hold_zero_volume_fills']}"
    )
    return report


def main() -> None:
    argparse.ArgumentParser(
        description="Backtest the saved holdout without downloading"
    ).parse_args()
    backtest(*load_run())


if __name__ == "__main__":
    main()
