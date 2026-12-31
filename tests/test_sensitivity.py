"""Execution diagnostics, paired resampling, and independent checks of reported results."""

import hashlib
import json
from math import prod

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from modules.backtesting_workflow import START_CASH
from modules.sensitivity import (
    Trial,
    Window,
    block_indices,
    chain,
    crossing,
    intervals,
    replay,
    sampled_auc,
)
from pipelines.audit import aggregate, verify_aggregates
from pipelines.reports import LEGACY, REFERENCE, ROOT, read_rows
from synthetic_backtest import BacktestParameters, generate_price_series

D = REFERENCE / "sensitivity"


def test_aggregate_reconstruction_and_provenance():
    verify_aggregates(REFERENCE, ROOT / "results.csv")
    for directory in [
        LEGACY,
        LEGACY / "sensitivity",
        REFERENCE,
        D,
        REFERENCE.parent / "forward-v2",
    ]:
        run = json.loads((directory / "run.json").read_text())
        assert run["dirty"] is False and len(run["commit"]) == 40
        assert run["snapshot_sha256"] == read_rows(ROOT / "results.csv")[0]["sha256"]
        assert run["model"]["n_estimators"] == 200
        for name, expected in run["reports"].items():
            path = (
                ROOT if name == "results.csv" and directory == REFERENCE else directory
            ) / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected


@pytest.mark.parametrize(
    "reference,bracket,fixed_sign,reset_sign",
    [
        (LEGACY, [2.97, 2.98], -1, [1, 1, 1, 1]),
        (REFERENCE, [0.71, 0.72], 1, [-1, -1, 1, -1]),
    ],
)
def test_published_cost_crossing_and_delay_grid(
    reference, bracket, fixed_sign, reset_sign
):
    current = reference / "sensitivity"
    table = read_rows((ROOT if reference == REFERENCE else reference) / "results.csv")
    rows = read_rows(current / "costs.csv")
    costs = {(float(r["bps_per_side"]), r["window"]): r for r in rows}
    brackets = [
        r for r in rows if r["bracket"] == "True" and r["window"] == "folds_1_5"
    ]
    assert [float(r["bps_per_side"]) for r in brackets] == bracket
    for r in brackets:
        bps = float(r["bps_per_side"])

        def compounded(field):
            return (
                prod(1 + float(costs[bps, f"fold_{i}"][field]) for i in range(1, 6)) - 1
            )

        gap = compounded("strategy_return") - compounded("buy_hold_return")
        assert gap == pytest.approx(float(r["excess_return"]))
        assert (gap > 0) == (bps == bracket[0])
    assert np.sign(float(costs[0, "holdout"]["excess_return"])) == fixed_sign
    offsets = {
        (int(r["delay_bars"]), r["window"]): r
        for r in read_rows(current / "starts.csv")
    }
    assert len(offsets) == 32
    for r in table:
        for metric in (
            "strategy_return",
            "buy_hold_return",
            "auc",
            "max_drawdown",
            "buy_hold_max_drawdown",
            "entries",
        ):
            for replayed in [costs[5, r["window"]], offsets[0, r["window"]]]:
                assert float(replayed[metric]) == pytest.approx(
                    float(r[metric]), abs=1e-12
                )
    for i in range(4):
        assert np.sign(float(offsets[i, "holdout"]["strategy_return"])) == fixed_sign
        assert (
            np.sign(float(offsets[i, "folds_4_5"]["strategy_return"])) == reset_sign[i]
        )


def test_crossing_requires_observed_reversal():
    assert crossing(lambda x: 297.25 - x) == (297, 298)
    assert crossing(lambda x: 1) is None
    assert crossing(lambda x: -1) is None


def test_bootstrap_is_circular_and_preserves_score_ties():
    ids = block_indices(11, np.random.default_rng(42), draws=20, block=4)
    assert ids.shape == (20, 11)
    for start in range(0, 11, 4):
        assert np.all(np.diff(ids[:, start : start + 4], axis=1) % 11 == 1)
    lab = np.array([[0, 1, 0, 1], [0, 1, 1, 0], [0, 0, 0, 0]])
    score = np.array([[0, 0, 0.1, 0.8], [0.6, 0.6, 0.1, 0.1], [0.7, 0.5, 0.2, 0.4]])
    auc = sampled_auc(lab, score)
    for i in (0, 1):
        assert auc[i] == pytest.approx(roc_auc_score(lab[i], score[i]))
    assert np.isnan(auc[2])


def test_pair_counts_and_rebased_drawdown():
    curve = np.array([100, 110, 105, 95, 105, 112, 109]) * 1000.0
    labels = np.array([0, 1, 0, 1])
    probs = np.array([0, 0, 0.1, 0.8])
    t = Trial("x", probs, labels, curve, curve, 1, 0)
    a = aggregate(t)
    assert (a["wins"], a["ties"], a["strategy_peak"], a["strategy_trough"]) == (
        2,
        1,
        110000,
        95000,
    )
    combined = chain([t, t], "test")
    assert combined.strategy[-1] == pytest.approx(START_CASH * 1.09**2)
    assert combined.summary()["max_drawdown"] == pytest.approx(1 - 95 / 110)
    rows = list(intervals([combined, t, t, t, t, t], draws=23))
    assert rows[-1]["metric"] == "refit_minus_fixed"
    for row in rows:
        if row["metric"] in ("refit_minus_fixed", "excess_return"):
            assert abs(row["low"]) < 1e-12 and abs(row["high"]) < 1e-12


def test_delay_changes_both_eligible_start_times_without_moving_targets():
    bars = generate_price_series(BacktestParameters()).iloc[:35]
    scores = np.linspace(0.2, 0.8, 35)
    labels = np.arange(32) % 2
    w = Window("example", bars, scores, labels)
    for i in range(4):
        t = replay(w, 5, i)
        np.testing.assert_array_equal(t.labels, labels[i:])
        np.testing.assert_array_equal(t.scores, scores[i:-3])
        assert len(t.passive) == len(t.strategy) == 35 - i
        assert t.strategy[0] == t.passive[0] == START_CASH
    with pytest.raises(ValueError):
        replay(w, 5, 4)
