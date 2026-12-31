"""Prospective feature experiment. Never evaluate the alternative on the v1 test dates."""

from __future__ import annotations

import argparse
import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from modules.backtesting_workflow import HOLD, simulate_scores
from modules.data_ingestion import download_data, validate_bars
from modules.feature_engineering import FEATURE_COLS, add_indicators
from modules.model_training import auc_score, fit_classifier, prepare_features
from pipelines.reports import record_run
from pipelines.settings import EXCHANGE, INTERVAL, METRICS, TICKER, read_snapshot

FIRST_UNSEEN = date(2026, 12, 30)
TRAIN_SHA = "d4b7fa5efcad469b0e228f39e35120fa0c61eabc78fef2d5221df54bcf281d09"
RELATIVE = ("relative_10", "relative_30", "rsi_14", "z_score_50")


def relative_features(bars):
    """Only the first known close sets the numerical scale. Orders still use actual prices."""
    validate_bars(bars)
    scaled = bars.copy()
    scaled["Close"] = (bars.Close / bars.Close.iloc[0]).round(11)
    stats = add_indicators(scaled)
    for period in (10, 30):
        stats[f"relative_{period}"] = stats.Close / stats[f"sma_{period}"] - 1
    return bars.loc[stats.index].join(stats[list(RELATIVE)].round(9))


def forward_split(history, future, relative):
    """Warm indicators on old prices but confine both sets of targets to their own side."""
    for frame in (history, future):
        validate_bars(frame)
        if frame.index.tz is None:
            raise ValueError("Expected timezone-aware bars")
    boundary = pd.Timestamp(FIRST_UNSEEN, tz=EXCHANGE)
    if history.index[-1] >= boundary or future.index[0] < boundary:
        raise ValueError("The new evaluation starts after December 29, 2026")
    if len(future) < HOLD + 2:
        raise ValueError("At least five unseen bars are required")
    all_bars = pd.concat([history, future])
    features = relative_features(all_bars) if relative else add_indicators(all_bars)
    if not features.index.equals(all_bars.index[49:]):
        raise ValueError("Missing features after the warm-up")
    fields = RELATIVE if relative else FEATURE_COLS
    train = features.loc[features.index < boundary]
    test = features.loc[features.index >= boundary]
    model = fit_classifier(*prepare_features(train, fields))
    _, labels = prepare_features(test, fields)
    probabilities = model.predict_proba(test[list(fields)].to_numpy())[:, 1]
    return model, test, labels, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", type=Path, required=True, help="Original private training file"
    )
    parser.add_argument(
        "--end", type=date.fromisoformat, help="Exclusive date in New York"
    )
    args = parser.parse_args()
    history, boundary, digest = read_snapshot(args.snapshot)
    if boundary != FIRST_UNSEEN or digest != TRAIN_SHA:
        raise SystemExit("v2 needs the original December 30 training snapshot")
    now = datetime.now(EXCHANGE)
    # Only use today's session once even extended hours have closed.
    latest_end = now.date() + timedelta(days=int(now.hour >= 21))
    end = args.end or latest_end
    if not FIRST_UNSEEN < end <= latest_end:
        raise SystemExit(
            "Choose an exclusive end after December 30 and only completed sessions"
        )
    frame = download_data(
        [TICKER], FIRST_UNSEEN, end, interval=INTERVAL, auto_adjust=False
    )
    if TICKER not in frame:
        raise SystemExit("No new Yahoo data. The original window is excluded.")
    future = frame[TICKER].tz_convert(EXCHANGE)
    if future.index[-1].date() >= end or future.index[0].date() != FIRST_UNSEEN:
        raise SystemExit("Incomplete or out-of-window forward history")
    out = METRICS / "forward_v2"
    out.mkdir(parents=True, exist_ok=True)
    raw = future.tz_convert("UTC").to_csv(lineterminator="\n").encode()
    future_sha = hashlib.sha256(raw).hexdigest()
    (out / f"private-{future_sha}.csv").write_bytes(raw)
    rows = []
    for relative in (False, True):
        model, bars, y, scores = forward_split(history, future, relative)
        report, _, _ = simulate_scores(bars, scores)
        rows.append(
            dict(
                features="relative_v2" if relative else "levels_v1",
                test_start=bars.index[0],
                test_end=bars.index[-1],
                bars=len(bars),
                labels=len(y),
                positives=int(y.sum()),
                auc=auc_score(y, scores[: len(y)]),
                train_sha256=digest,
                test_sha256=future_sha,
                **report,
            )
        )
    pd.DataFrame(rows).to_csv(out / "forward.csv", index=False)
    record_run(
        out,
        digest,
        model,
        reports=("forward.csv",),
        features={"levels_v1": FEATURE_COLS, "relative_v2": RELATIVE},
    )
    print(
        pd.DataFrame(rows)
        .drop(columns=["train_sha256", "test_sha256"])
        .to_string(index=False)
    )
    print(
        "Exploratory forward sample only. Both models refit on the same pre-cutoff history."
    )


if __name__ == "__main__":
    main()
