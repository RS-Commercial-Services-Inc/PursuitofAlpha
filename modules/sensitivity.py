"""Post-study diagnostics. Only the execution assumptions or resampling indices vary."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .backtesting_workflow import START_CASH, simulate_scores
from .feature_engineering import FEATURE_COLS
from .model_training import LOOKAHEAD, auc_score, prepare_features
from .validation import fit_window, fold_ranges, holdout_start

COSTS_BP = (0, 1, 2, 3, 4, 5, 10)
BLOCK = 21
DRAWS = 2000
SEED = 20261230


@dataclass(frozen=True)
class Window:
    """A fit and its out-of-sample observations, including unresolved final bars."""

    name: str
    bars: pd.DataFrame
    scores: np.ndarray
    labels: np.ndarray


def fit_windows(data):
    """Only fit once per window, never refitting in response to a cost or delay."""
    n = len(data)
    for fold, start, stop in [(0, holdout_start(n), n), *fold_ranges(n)]:
        model, _ = fit_window(data.iloc[:stop], start)
        test = data.iloc[start:stop]
        scores = model.predict_proba(test[list(FEATURE_COLS)].to_numpy())[:, 1]
        _, labels = prepare_features(test, FEATURE_COLS)
        yield Window(f"fold_{fold}" if fold else "holdout", test, scores, labels)


@dataclass
class Trial:
    name: str
    scores: np.ndarray
    labels: np.ndarray
    strategy: np.ndarray
    passive: np.ndarray
    entries: int
    rejected: int

    def summary(self):
        return dict(
            window=self.name,
            auc=auc_score(self.labels, self.scores),
            strategy_return=self.strategy[-1] / START_CASH - 1,
            buy_hold_return=self.passive[-1] / START_CASH - 1,
            excess_return=(self.strategy[-1] - self.passive[-1]) / START_CASH,
            max_drawdown=drawdown(self.strategy),
            buy_hold_max_drawdown=drawdown(self.passive),
            entries=self.entries,
            rejected=self.rejected,
        )


def replay(window, bps, offset=0):
    """Delay the first eligible signal for both accounts without moving the fit cutoff."""
    if offset not in range(4):
        raise ValueError("Expected initial delay of 0 to 3 bars")
    scores = window.scores[offset:]
    report, strategy, passive = simulate_scores(
        window.bars.iloc[offset:], scores, commission=bps / 10_000
    )
    return Trial(
        window.name,
        scores[:-LOOKAHEAD],
        window.labels[offset:],
        strategy,
        passive,
        report["entries"],
        report["rejected"],
    )


def drawdown(values):
    return float(np.max(1 - values / np.maximum.accumulate(values)))


def chain(trials, name):
    """Rebase each separate account on the preceding terminal value, preserving whole shares."""

    def path(attr):
        end = START_CASH
        parts = []
        for trial in trials:
            part = getattr(trial, attr) * (end / START_CASH)
            parts.append(part)
            end = part[-1]
        return np.concatenate(parts)

    return Trial(
        name,
        np.concatenate([t.scores for t in trials]),
        np.concatenate([t.labels for t in trials]),
        path("strategy"),
        path("passive"),
        sum(t.entries for t in trials),
        sum(t.rejected for t in trials),
    )


def design_groups(trials):
    """Indices 4 and 5 match the holdout's dates for the reference sample."""
    return [(t.name, [t]) for t in trials] + [
        ("folds_4_5", trials[4:]),
        ("folds_1_5", trials[1:]),
    ]


def crossing(spread, hi=500):
    """Bracket an observed sign reversal in integer hundredths of a basis point."""
    lo = 0
    if spread(lo) <= 0 or spread(hi) > 0:
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if spread(mid) > 0:
            lo = mid
        else:
            hi = mid
    return lo, hi


def scenarios(windows):
    """Use the actual broker for each fee. No linear per-trade approximation."""
    cache = {}

    def run(hundredths):
        if hundredths not in cache:
            trials = [replay(w, hundredths / 100) for w in windows]
            cache[hundredths] = [
                chain(ts, name).summary() for name, ts in design_groups(trials)
            ]
        return cache[hundredths]

    for bp in COSTS_BP:
        run(bp * 100)
    bracket = crossing(lambda h: run(h)[-1]["excess_return"])
    for h, rows in sorted(cache.items()):
        for row in rows:
            yield dict(bps_per_side=h / 100, bracket=h in (bracket or ()), **row)


def block_indices(length, rng, draws=DRAWS, block=BLOCK):
    """Circular moving blocks. Generate new starts separately for every fold."""
    if min(length, block, draws) < 1:
        raise ValueError("Positive sample, block and draw counts required")
    starts = rng.integers(length, size=(draws, (length + block - 1) // block))
    return ((starts[:, :, None] + np.arange(block)) % length).reshape(draws, -1)[
        :, :length
    ]


def sampled_auc(labels, scores):
    """Mann-Whitney statistic with average ranks for ties, one replicate per row."""
    n_pos = labels.sum(axis=1)
    denom = n_pos * (labels.shape[1] - n_pos)
    num = (rankdata(scores, axis=1) * labels).sum(axis=1) - n_pos * (n_pos + 1) / 2
    return np.divide(num, denom, out=np.full(len(labels), np.nan), where=denom > 0)


def path_changes(path):
    return path / np.r_[START_CASH, path[:-1]] - 1


def interval_rows(name, samples):
    for metric, values in samples.items():
        valid = values[np.isfinite(values)]
        if not len(valid):
            raise ValueError(f"No defined bootstrap draws for {metric}")
        low, high = np.quantile(valid, [0.025, 0.975])
        yield dict(
            window=name,
            metric=metric,
            low=float(low),
            high=float(high),
            valid_draws=len(valid),
            draws=len(values),
            block_bars=BLOCK,
            seed=SEED,
        )


def intervals(trials, draws=DRAWS):
    """Conditional intervals on fixed forecasts and realized paths, without refitting."""
    rng = np.random.default_rng(SEED)
    for name, group in design_groups(trials):
        # Paired account returns use identical resampled times. For classification,
        # resample (score, label) pairs only from the resolved part of each window.
        chunks = []
        for start in range(0, draws, 200):
            size = min(draws - start, 200)
            samples = [block_indices(len(t.strategy), rng, size) for t in group]
            label_ids = [block_indices(len(t.labels), rng, size) for t in group]

            def gather(key, ids, transform):
                return np.hstack(
                    [transform(getattr(t, key))[ix] for t, ix in zip(group, ids)]
                )

            auc = sampled_auc(
                gather("labels", label_ids, np.asarray),
                gather("scores", label_ids, np.asarray),
            )
            returns = {}
            for key in ("strategy", "passive"):
                curve = np.cumprod(1 + gather(key, samples, path_changes), axis=1)
                peak = np.maximum(1, np.maximum.accumulate(curve, axis=1))
                returns[key + "_return"] = curve[:, -1] - 1
                returns[key + "_drawdown"] = np.max(1 - curve / peak, axis=1)
            returns["excess_return"] = (
                returns["strategy_return"] - returns["passive_return"]
            )
            chunks.append({"auc": auc, **returns})
        yield from interval_rows(
            name, {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        )

    # Pair both designs by actual time. Block boundaries stay within the two test windows.
    fixed, last = trials[0], trials[4:]
    n = len(last[0].strategy)
    if len(fixed.strategy) != n + len(last[1].strategy):
        raise ValueError("Holdout must align with folds 4 and 5")
    idx = np.hstack(
        [
            block_indices(n, rng, draws),
            n + block_indices(len(last[1].strategy), rng, draws),
        ]
    )
    one = np.prod(1 + path_changes(fixed.strategy)[idx], axis=1)
    two = np.prod(1 + path_changes(chain(last, "refit").strategy)[idx], axis=1)
    yield from interval_rows("paired_designs", {"refit_minus_fixed": two - one})
