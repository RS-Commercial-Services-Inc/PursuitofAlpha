"""Use one chronological boundary for fitting, classification and execution."""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd

from .backtesting_workflow import HOLD, backtest_report
from .feature_engineering import FEATURE_COLS
from .model_training import LOOKAHEAD, auc_score, fit_classifier, prepare_features


def holdout_start(n: int, test_size: float = 0.2) -> int:
    """Index of the first unseen bar, before any future labels are built."""
    if not 0 < test_size < 1:
        raise ValueError("Expected a test fraction between zero and one")
    return n - ceil(n * test_size)


def fit_window(data: pd.DataFrame, split: int):
    """Fit on a prefix and score the suffix, dropping each side's unresolved labels."""
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("Expected strictly increasing timestamps")
    if split <= LOOKAHEAD or len(data) - split < max(HOLD + 2, LOOKAHEAD + 1):
        raise ValueError("Insufficient data for independent train and test windows")
    train, test = data.iloc[:split], data.iloc[split:]
    X_train, y_train = prepare_features(train, FEATURE_COLS)
    model = fit_classifier(X_train, y_train)
    X_test, y_test = prepare_features(test, FEATURE_COLS)
    record = {
        "train_start": train.index[0],
        "last_fit_feature": train.index[len(X_train) - 1],
        "last_seen": train.index[-1],
        "train_labels": len(y_train),
        "test_start": test.index[0],
        "test_end": test.index[-1],
        "test_bars": len(test),
        "test_labels": len(y_test),
        "auc": auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        "constant_auc": auc_score(y_test, np.ones(len(y_test))),
    }
    return model, record


def fold_ranges(n):
    """Return the time boundaries shared by the primary and sensitivity runs."""
    for fold in range(1, 6):
        yield fold, n * (4 + fold) // 10, n * (5 + fold) // 10


def walk_forward(data: pd.DataFrame) -> list[dict]:
    """Expand from half the sample, testing each remaining tenth exactly once."""
    rows = []
    for fold, start, stop in fold_ranges(len(data)):
        model, record = fit_window(data.iloc[:stop], start)
        report = backtest_report(model, data.iloc[start:stop])
        rows.append({"fold": fold, **record, **report})
    return rows
