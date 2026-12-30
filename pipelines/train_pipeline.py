"""Train one AAPL model and save the exact evaluation boundary and input identity."""

import joblib

from modules.validation import fit_window, holdout_start
from pipelines.settings import MODEL_PATH, TEST_SIZE, input_args, load_features


def format_auc(value):
    """Do not substitute chance performance for an undefined AUC."""
    return "N/A" if value is None else f"{value:.4f}"


def train(end=None, snapshot=None):
    """Return the fitted bundle and features for reuse in the same process."""
    data, source = load_features(end, snapshot)
    split = holdout_start(len(data), TEST_SIZE)
    model, record = fit_window(data, split)
    bundle = {"model": model, **source, **record}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"AAPL 1h | {source['bars']} Yahoo bars | {source['first_bar']} to {source['last_bar']}")
    print(
        f"Data checks: {source['sessions']} sessions | "
        f"{source['sessions_under_seven_bars']} with fewer than 7 bars | "
        f"{source['zero_volume_bars']} zero-volume bars"
    )
    print(f"Input: {source['snapshot']}")
    print(
        f"Fit: {record['train_labels']} labels | last feature {record['last_fit_feature']}"
        f" | last label price {record['last_seen']}"
    )
    print(
        f"Test ROC AUC: {format_auc(record['auc'])} ({record['test_labels']} labels)"
        f" | Constant score: {format_auc(record['constant_auc'])}"
    )
    return bundle, data


def main() -> None:
    args = input_args("Train the AAPL classifier and record an independent test period")
    train(args.end, args.snapshot)


if __name__ == "__main__":
    main()
