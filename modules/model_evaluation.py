"""Binary classification diagnostics for one evaluation window."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .model_training import auc_score


def evaluate_model(model, X: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    """Preserve both confusion matrix axes even on single-class windows."""
    predicted = model.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1_score": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": auc_score(y, model.predict_proba(X)[:, 1]),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
