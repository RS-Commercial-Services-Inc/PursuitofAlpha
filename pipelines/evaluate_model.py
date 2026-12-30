"""Export classification diagnostics for the original AAPL test window."""

import argparse

import pandas as pd

from modules.feature_engineering import FEATURE_COLS, add_indicators
from modules.model_evaluation import evaluate_model
from modules.model_training import prepare_features
from pipelines.backtest_pipeline import load_run, test_window
from pipelines.settings import METRICS, TICKER, download_bars


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the holdout and optional transfer tickers")
    parser.add_argument("--also", nargs="+", default=[], help="Extra Yahoo tickers, e.g. MSFT")
    args = parser.parse_args()
    bundle, data = load_run()
    rows = []
    for ticker in dict.fromkeys([TICKER, *map(str.upper, args.also)]):
        if ticker == TICKER:
            test = test_window(bundle, data)
        else:
            # Warm the indicators before restricting to the AAPL holdout timestamps.
            other = add_indicators(download_bars(ticker, bundle["request_end_exclusive"]))
            test = other.loc[bundle["test_start"] : bundle["test_end"]]
        X, y = prepare_features(test, FEATURE_COLS)
        scores = evaluate_model(bundle["model"], X, y)
        rows.append(
            {
                "ticker": ticker,
                "start": test.index[0],
                "end": test.index[-1],
                "labels": len(y),
                **scores,
            }
        )
    frame = pd.DataFrame(rows)
    METRICS.mkdir(exist_ok=True)
    frame.to_csv(METRICS / "evaluation_metrics.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
