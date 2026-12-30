"""Offline illustration of the same split, model and broker used for Yahoo data."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from modules.backtesting_workflow import backtest_report
from modules.feature_engineering import add_indicators
from modules.validation import fit_window, holdout_start


@dataclass
class BacktestParameters:
    """Parameters for the simulated price series only."""

    n_steps: int = 1000
    drift: float = 0.0002
    volatility: float = 0.01
    seed: int = 42


def generate_price_series(params: BacktestParameters) -> pd.DataFrame:
    """Make deterministic synthetic bars, each opening at the previous close."""
    rng = np.random.default_rng(params.seed)
    returns = rng.normal(params.drift, params.volatility, params.n_steps)
    close = 100 * np.exp(returns.cumsum())
    opens = np.r_[100, close[:-1]]
    return pd.DataFrame(
        {
            "Open": opens,
            "High": np.maximum(opens, close),
            "Low": np.minimum(opens, close),
            "Close": close,
            "Volume": 1_000_000,
        },
        index=pd.date_range("2020-01-01", periods=params.n_steps, freq="h"),
    )


def run_backtest(params: BacktestParameters) -> None:
    """Keep simulated results separate from all downloaded data and reports."""
    data = add_indicators(generate_price_series(params))
    start = holdout_start(len(data))
    model, record = fit_window(data, start)
    report = backtest_report(model, data.iloc[start:])
    print(f"Synthetic holdout only: {record['test_bars']} bars, AUC {record['auc']}")
    print(f"Strategy {report['strategy_return']:.2%}, buy-and-hold {report['buy_hold_return']:.2%}")


if __name__ == "__main__":
    run_backtest(BacktestParameters())
