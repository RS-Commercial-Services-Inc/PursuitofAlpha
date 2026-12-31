"""Resolve training-equivalent splits in fitted binary gradient boosting trees."""

from __future__ import annotations

import numpy as np

POLICY = "first-equivalent-training-partition-v1"
# Dense splitter in scikit-learn 1.6.1 compares feature values in float32.
# This is the upstream feature gap, never a tolerance on gains or predictions.
_FEATURE_THRESHOLD = np.float32(1e-7)


def _earlier_column(left, right):
    """Find the first column with a valid gap between these two sets of rows."""
    for col in range(left.shape[1]):
        a, b = left[:, col], right[:, col]
        for low, high, reverse in ((a, b, False), (b, a, True)):
            lo, hi = low.max(), high.min()
            if hi > lo + _FEATURE_THRESHOLD:
                return col, float(lo) / 2 + float(hi) / 2, reverse
    return None


def _resolve_node(tree, node, rows):
    """Use only rows reaching this node, keeping each child attached to its rows."""
    left, right = tree.children_left[node], tree.children_right[node]
    if left == -1:
        return 0
    col = tree.feature[node]
    mask = rows[:, col] <= tree.threshold[node]
    a, b = rows[mask], rows[~mask]
    choice = _earlier_column(a[:, :col], b[:, :col])
    if choice is not None:
        feature, threshold, reverse = choice
        tree.feature[node], tree.threshold[node] = feature, threshold
        if reverse:
            tree.children_left[node], tree.children_right[node] = right, left
            tree.missing_go_to_left[node] = 1 - tree.missing_go_to_left[node]
    # The original child ids still identify the same groups after a reversal.
    return (
        int(choice is not None)
        + _resolve_node(tree, left, a)
        + _resolve_node(tree, right, b)
    )


def resolve_split_ties(model, X) -> int:
    """Apply the fixed feature order after fitting. No targets or test bars are used.

    This pipeline fits dense trees on every training row and every feature. Two
    rules inducing identical child memberships have the same mathematical gain.
    Never change a leaf value, accept approximate partitions or retrain a tree.
    """
    rows = np.ascontiguousarray(X, dtype=np.float32)
    if (
        model.subsample != 1
        or model.max_features is not None
        or rows.ndim != 2
        or not np.isfinite(rows).all()
    ):
        raise ValueError(
            "Tie resolution requires complete finite training data and full sampling"
        )
    changed = 0
    for estimator in model.estimators_.flat:
        tree = estimator.tree_
        if tree.n_node_samples[0] != len(rows):
            raise ValueError("Expected exactly the fitted training rows")
        original = tree.apply(rows)
        changed += _resolve_node(tree, 0, rows)
        if not np.array_equal(original, tree.apply(rows)):
            raise RuntimeError("Tie resolution changed a training leaf")
    return changed
