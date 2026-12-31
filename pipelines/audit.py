"""Check the six headline metrics without redistributing the underlying price paths."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from math import isclose

from modules.backtesting_workflow import START_CASH
from modules.model_training import LOOKAHEAD
from pipelines.reports import read_rows


def aggregate(trial):
    """Export counts of ordered score pairs and account extrema, without any timestamps."""
    positive = [p for p, y in zip(trial.scores, trial.labels, strict=True) if y == 1]
    negative = sorted(
        p for p, y in zip(trial.scores, trial.labels, strict=True) if y == 0
    )
    wins = sum(bisect_left(negative, p) for p in positive)
    ties = sum(bisect_right(negative, p) for p in positive) - wins
    stats = dict(
        window=trial.name,
        positive=len(positive),
        negative=len(negative),
        wins=wins,
        ties=ties,
        capital=START_CASH,
    )
    for key in ("strategy", "passive"):
        path = getattr(trial, key)
        if len(path) != len(positive) + len(negative) + LOOKAHEAD:
            raise ValueError("Account and labels refer to different samples")
        peak = high = low = START_CASH
        for value in path:
            peak = max(peak, value)
            if value / peak < low / high:
                high, low = peak, value
        stats.update(
            {key + "_end": path[-1], key + "_peak": high, key + "_trough": low}
        )
    return stats


def verify_aggregates(directory, results):
    """Independently reconstruct AUC, return and worst loss for each published window."""
    rows = read_rows(directory / "sensitivity/aggregates.csv")
    for a, row in zip(rows, read_rows(results), strict=True):
        pos, neg, wins, ties = (
            int(a[k]) for k in ("positive", "negative", "wins", "ties")
        )
        if (
            a["window"] != row["window"]
            or pos + neg != int(row["test_labels"])
            or min(pos, neg) < 1
            or min(wins, ties) < 0
            or wins + ties > pos * neg
            or float(a["capital"]) != START_CASH
        ):
            raise ValueError("Invalid counts, capital or window")
        computed = {
            "auc": (wins + ties / 2) / (pos * neg),
            "final_value": float(a["strategy_end"]),
        }
        for name, prefix in (("strategy", "strategy_"), ("passive", "buy_hold_")):
            end, high, low = (
                float(a[f"{name}_{k}"]) for k in ("end", "peak", "trough")
            )
            if high < START_CASH or not 0 < low <= high:
                raise ValueError("Invalid account extrema")
            computed[prefix + "return"] = end / START_CASH - 1
            computed[("" if name == "strategy" else prefix) + "max_drawdown"] = (
                1 - low / high
            )
        computed["excess_return"] = (
            computed["strategy_return"] - computed["buy_hold_return"]
        )
        for metric, value in computed.items():
            if not isclose(float(row[metric]), value, rel_tol=1e-13, abs_tol=1e-13):
                raise ValueError(
                    f"{a['window']} {metric} disagrees with independent aggregates"
                )
