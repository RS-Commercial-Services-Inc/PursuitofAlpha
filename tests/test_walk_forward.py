"""Adversarial chronology tests for the same code used by the Yahoo study."""

import numpy as np
import pandas as pd
import pytest

from modules import model_training, validation
from modules.feature_engineering import FEATURE_COLS, add_indicators
from modules.model_training import LOOKAHEAD, prepare_features
from synthetic_backtest import BacktestParameters, generate_price_series, run_backtest


def series():
    return generate_price_series(BacktestParameters(n_steps=352))


def test_features_are_prefix_invariant():
    raw = series()
    prefix = add_indicators(raw.iloc[:200])
    changed = raw.copy()
    changed.loc[changed.index[200] :, "Close"] *= 5
    pd.testing.assert_frame_equal(add_indicators(changed).iloc[: len(prefix)], prefix)


def test_all_folds_refit_on_resolved_labels_only(monkeypatch):
    data = add_indicators(series())
    fits = []
    fit = validation.fit_classifier

    def record(X, y):
        fits.append((X, y))
        return fit(X, y)

    monkeypatch.setattr(validation, "fit_classifier", record)
    folds = validation.walk_forward(data)
    assert len(folds) == len(fits) == 5
    tested = []
    for i, (row, (X, y)) in enumerate(zip(folds, fits)):
        start = (5 + i) * len(data) // 10
        stop = (6 + i) * len(data) // 10
        assert row["last_fit_feature"] == data.index[start - LOOKAHEAD - 1]
        assert row["last_seen"] == data.index[start - 1] < row["test_start"]
        assert row["test_start"] == data.index[start]
        assert row["test_end"] == data.index[stop - 1]
        assert row["constant_auc"] == 0.5
        assert row["test_labels"] == stop - start - LOOKAHEAD
        assert row["train_labels"] == len(X) == start - LOOKAHEAD
        np.testing.assert_array_equal(X, data.iloc[: start - LOOKAHEAD][list(FEATURE_COLS)].values)
        close = data["Close"].to_numpy()
        np.testing.assert_array_equal(y, close[3:start] > close[: start - 3])
        assert all(
            np.isfinite(row[key])
            for key in (
                "auc",
                "strategy_return",
                "max_drawdown",
                "buy_hold_return",
                "buy_hold_max_drawdown",
            )
        )
        tested.extend(data.loc[row["test_start"] : row["test_end"]].index)
    assert tested == list(data.index[len(data) // 2 :])
    assert folds[3]["test_start"] == data.index[validation.holdout_start(len(data))]


def test_changing_first_test_prices_cannot_influence_fit():
    raw = series()
    data = add_indicators(raw)
    split = validation.holdout_start(len(data))
    changed = raw.copy()
    changed.loc[data.index[split : split + 3], "Close"] = [1.0, 1.0, 1.0]
    original, _ = validation.fit_window(data, split)
    alternative, _ = validation.fit_window(add_indicators(changed), split)
    X = data[list(FEATURE_COLS)].to_numpy()
    np.testing.assert_array_equal(original.predict_proba(X), alternative.predict_proba(X))


def test_array_api_purges_and_seeds_the_estimator(monkeypatch):
    observed = []
    fit = model_training.fit_classifier

    def record(X, y, random_state):
        observed.append(X[:, 0].tolist())
        return fit(X, y, random_state)

    monkeypatch.setattr(model_training, "fit_classifier", record)
    X, y = np.arange(101).reshape(-1, 1), np.arange(101) % 2
    model, _ = model_training.train_classifier(X, y, random_state=7, lookahead=5)
    assert observed == [list(range(75))]
    assert model.random_state == 7


def test_unresolved_tail_dropped_and_single_class_auc_undefined():
    raw = pd.DataFrame({"Close": [5, 4, 4, 6, 3, 4]})
    X, y = prepare_features(raw, ["Close"])
    assert X.ravel().tolist() == [5, 4, 4] and y.tolist() == [1, 0, 0]
    assert model_training.auc_score(y[1:], np.array([0.3, 0.5])) is None
    with pytest.raises(ValueError, match="horizon"):
        prepare_features(raw, ["Close"], 0)
    with pytest.raises(ValueError, match="Insufficient"):
        validation.walk_forward(add_indicators(series()).iloc[:30])


def test_synthetic_demo_also_backtests_only_the_holdout(capsys):
    run_backtest(BacktestParameters(n_steps=352))
    assert "Synthetic holdout only: 61 bars" in capsys.readouterr().out
