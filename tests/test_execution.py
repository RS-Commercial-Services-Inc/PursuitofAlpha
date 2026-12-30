"""Small portfolios with hand-calculated fills, fees, and peak-to-trough losses."""

import numpy as np
import pandas as pd
import pytest

from modules.backtesting_workflow import backtest_report
from modules.feature_engineering import FEATURE_COLS


class Signals:
    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities)

    def predict_proba(self, X):
        assert len(X) == len(self.probabilities)
        return np.column_stack([1 - self.probabilities, self.probabilities])


def prices(opens, closes):
    df = pd.DataFrame(
        {
            "Open": opens,
            "High": np.maximum(opens, closes),
            "Low": np.minimum(opens, closes),
            "Close": closes,
            "Volume": 10_000,
        },
        index=pd.date_range("2024-01-01", periods=len(opens), freq="h"),
    )
    df[list(FEATURE_COLS)] = 0.0
    return df


@pytest.mark.parametrize("p,side", [(0.61, 1), (0.39, -1)])
def test_next_open_three_bar_hold_and_symmetric_fees(p, side):
    # 95% of $1,000 at the signal close of $100 means nine shares.
    # The last close is intentionally extreme. Both exits fill at the last open.
    df = prices([100, 101, 98, 110, 105], [100, 98, 110, 106, 150])
    report = backtest_report(Signals([p, 0.5, 0.5, 0.5, 0.5]), df, start_cash=1000, commission=0.01)
    fee_in, fee_out = 9 * 101 * 0.01, 9 * 105 * 0.01
    equity = np.array(
        [
            1000,
            *(1000 + side * 9 * (np.array([98, 110, 106]) - 101) - fee_in),
            1000 + side * 9 * (105 - 101) - fee_in - fee_out,
        ]
    )
    assert report["entries"] == 1 and report["rejected"] == 0
    assert report["final_value"] == pytest.approx(equity[-1])
    assert report["max_drawdown"] == pytest.approx(max(1 - equity / np.maximum.accumulate(equity)))
    assert report["buy_hold_return"] == pytest.approx((9 * 4 - fee_in - fee_out) / 1000)
    if side == 1:
        assert report["buy_hold_max_drawdown"] == pytest.approx(report["max_drawdown"])


def test_no_boundary_signals_or_entries_without_time_to_exit():
    df = prices([100] * 6, [100] * 6)
    report = backtest_report(Signals([0.6, 0.4, 1, 1, 0, 0]), df)
    assert report["entries"] == 0
    assert report["strategy_return"] == report["max_drawdown"] == 0
    assert report["buy_hold_return"] == pytest.approx(-0.00095)
    assert report["buy_hold_max_drawdown"] == pytest.approx(0.00095)


def test_rejected_entry_is_not_a_trade():
    # Passive entry fills at 100. The delayed model entry gaps above the cash balance.
    df = prices([100, 100, 130, 130, 130, 130], [100, 100, 130, 130, 130, 130])
    report = backtest_report(Signals([0.5, 1, 0.5, 0.5, 0.5, 0.5]), df)
    assert report["entries"] == 0 and report["rejected"] == 1
    assert report["strategy_return"] == 0
    assert report["buy_hold_return"] > 0.28


def test_one_hundred_thousand_dollar_account_uses_950_shares():
    df = prices([100, 100, 105, 107, 110], [100, 102, 105, 107, 110])
    report = backtest_report(Signals([1] * 5), df, commission=0)
    assert report["entries"] == 1
    assert report["final_value"] == pytest.approx(109_500)
    assert report["strategy_return"] == pytest.approx(report["buy_hold_return"])


def test_buy_and_hold_drawdown_uses_whole_period():
    df = prices([100, 100, 110, 80, 100, 120], [100, 110, 80, 100, 120, 125])
    report = backtest_report(Signals([0.5] * 6), df, commission=0)
    assert report["buy_hold_max_drawdown"] == pytest.approx(1 - 81000 / 109500)
    assert report["buy_hold_return"] == pytest.approx(0.19)


def test_zero_volume_is_flagged_after_execution_without_changing_the_signal():
    df = prices([100, 100, 105, 107, 110], [100, 102, 105, 107, 110])
    signals = Signals([1] * 5)
    baseline = backtest_report(signals, df)
    df.loc[df.index[[1, 4]], "Volume"] = 0
    report = backtest_report(signals, df)
    assert report["final_value"] == baseline["final_value"]
    assert report["zero_volume_fills"] == report["buy_hold_zero_volume_fills"] == 2
