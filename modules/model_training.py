"""Causal labels and a fixed, seeded gradient boosting classifier."""

from __future__ import annotations

from math import ceil
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .split_ties import POLICY, resolve_split_ties

LOOKAHEAD = 3
SEED = 42


def prepare_features(
    df: pd.DataFrame, feature_cols: Iterable[str], lookahead: int = LOOKAHEAD
) -> tuple[np.ndarray, np.ndarray]:
    """Label up moves between closes t and t+h, only inside the supplied window."""
    if lookahead < 1 or len(df) <= lookahead:
        raise ValueError("Need a positive horizon and more bars than the horizon")
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise ValueError("Rows must be in strictly increasing order")
    features = df[list(feature_cols)].to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    if not np.isfinite(features).all() or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Invalid features or close prices")
    return features[:-lookahead], (close[lookahead:] > close[:-lookahead]).astype(int)


def fit_classifier(
    X: np.ndarray, y: np.ndarray, random_state: int = SEED
) -> GradientBoostingClassifier:
    """Fit only the examples explicitly supplied by the caller."""
    if np.unique(y).size != 2:
        raise ValueError("Training requires both classes")
    model = GradientBoostingClassifier(max_depth=3, n_estimators=200, random_state=random_state).fit(
        X, y
    )
    model.resolved_splits_ = resolve_split_ties(model, X)
    model.split_policy_ = POLICY
    return model


def auc_score(y: np.ndarray, scores: np.ndarray) -> float | None:
    """ROC AUC is undefined on single-class test windows."""
    return float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else None


def train_classifier(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = SEED,
    lookahead: int = LOOKAHEAD,
) -> tuple[GradientBoostingClassifier, float | None]:
    """Compatibility API for pre-labeled arrays. Purge labels crossing into the test."""
    split = len(X) - ceil(len(X) * test_size)
    if len(X) != len(y) or not 0 < test_size < 1 or lookahead < 1 or split <= lookahead:
        raise ValueError("Invalid chronological split or lookahead")
    stop = split - lookahead
    model = fit_classifier(X[:stop], y[:stop], random_state)
    return model, auc_score(y[split:], model.predict_proba(X[split:])[:, 1])


def save_model(model, path: str) -> None:
    """Persist a locally trained model or bundle."""
    joblib.dump(model, path)


def load_model(path: str):
    """Read a trusted local artifact."""
    return joblib.load(path)
