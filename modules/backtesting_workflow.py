"""Evaluate a fixed probability rule and a matched passive portfolio in Backtrader."""

from __future__ import annotations

import backtrader as bt
import numpy as np
import pandas as pd

from .data_ingestion import OHLCV, validate_bars
from .feature_engineering import FEATURE_COLS, add_indicators

START_CASH = 100_000.0
COMMISSION = 0.0005
TARGET = 0.95
HOLD = 3
BUY = 0.60
SELL = 0.40


class MLStrategy(bt.Strategy):
    """Submit at bar close for next-open fills. The experiment end is known in advance."""

    params = dict(proba=None, target_pct=TARGET, passive=False)

    def __init__(self):
        self.equity = []
        self.entries = 0
        self.rejected = 0
        self.zero_volume_fills = 0
        self.exit_signal = None

    def notify_order(self, order):
        """Count fills, not signals. Never let a failed exit masquerade as flat."""
        if order.status == order.Completed:
            # Diagnostic only. Volume for the fill bar was unknown at submission.
            if self.data.volume[0] == 0:
                self.zero_volume_fills += 1
            if self.position:
                self.entries += 1
        elif order.status in (
            order.Margin,
            order.Rejected,
            order.Canceled,
            order.Expired,
        ):
            if self.position:
                raise RuntimeError("Exit order failed")
            self.rejected += 1

    def next(self):
        self.equity.append(float(self.broker.getvalue()))
        i = len(self) - 1
        last = len(self.p.proba) - 1
        if self.position:
            if i == self.exit_signal:
                self.close()
            return

        if self.p.passive:
            if i == 0:
                self.order_target_percent(target=self.p.target_pct)
                self.exit_signal = last - 1
            return

        # Signal at i, buy/sell at i+1, exit at i+1+HOLD. No open trades at a boundary.
        if i + 1 + HOLD > last:
            return
        prob = self.p.proba[i]
        if prob > BUY or prob < SELL:
            target = self.p.target_pct if prob > BUY else -self.p.target_pct
            if self.order_target_percent(target=target) is not None:
                self.exit_signal = i + HOLD


def _simulate(bars, proba, start_cash, commission, target_pct, passive):
    engine = bt.Cerebro(stdstats=False)
    engine.adddata(bt.feeds.PandasData(dataname=bars))
    engine.addstrategy(MLStrategy, proba=proba, target_pct=target_pct, passive=passive)
    engine.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    engine.broker.setcash(start_cash)
    engine.broker.setcommission(commission=commission)
    strategy = engine.run()[0]
    if strategy.position or engine.broker.get_orders_open():
        raise RuntimeError("Backtest ended with an open position or order")
    if passive and strategy.entries != 1:
        raise ValueError("Buy-and-hold entry did not fill")
    value = float(engine.broker.getvalue())
    drawdown = float(strategy.analyzers.drawdown.get_analysis().max.drawdown) / 100.0
    return (
        value,
        drawdown,
        strategy.entries,
        strategy.rejected,
        strategy.zero_volume_fills,
        np.asarray(strategy.equity),
    )


def backtest_report(
    model,
    df: pd.DataFrame,
    start_cash: float = START_CASH,
    commission: float = COMMISSION,
    target_pct: float = TARGET,
) -> dict[str, float]:
    """Use identical bars, sizing conventions and per-side charges for both accounts."""
    validate_bars(df)
    if not 0 < target_pct <= 1 or start_cash <= 0 or not 0 <= commission < 1:
        raise ValueError("Invalid cash, commission or target")
    if not set(FEATURE_COLS).issubset(df.columns):
        df = add_indicators(df)
    if len(df) < HOLD + 2:
        raise ValueError("Too few bars to complete a trade")
    # The fitted classifier scores each row independently. Only proba[i] is read at i.
    X = df[list(FEATURE_COLS)].to_numpy(dtype=float)
    proba = np.asarray(model.predict_proba(X))[:, 1]
    if proba.shape != (len(df),) or not ((0 <= proba) & (proba <= 1)).all():
        raise ValueError("Expected one valid probability per bar")
    return simulate_scores(df, proba, start_cash, commission, target_pct)[0]


def simulate_scores(
    df, proba, start_cash=START_CASH, commission=COMMISSION, target_pct=TARGET
):
    """Replay one fixed forecast vector at an explicit fee, returning both equity paths."""
    validate_bars(df)
    proba = np.asarray(proba, dtype=float)
    if (
        len(df) < HOLD + 2
        or proba.shape != (len(df),)
        or not ((0 <= proba) & (proba <= 1)).all()
    ):
        raise ValueError("Invalid probability path or insufficient bars")
    if not 0 < target_pct <= 1 or start_cash <= 0 or not 0 <= commission < 1:
        raise ValueError("Invalid cash, commission or target")
    args = (df[OHLCV], proba, start_cash, commission, target_pct)
    value, drawdown, entries, rejected, zero_volume, strategy_path = _simulate(
        *args, passive=False
    )
    passive, passive_drawdown, _, _, passive_zero_volume, passive_path = _simulate(
        *args, passive=True
    )
    report = {
        "final_value": value,
        "strategy_return": value / start_cash - 1,
        "max_drawdown": drawdown,
        "buy_hold_return": passive / start_cash - 1,
        "buy_hold_max_drawdown": passive_drawdown,
        "entries": entries,
        "rejected": rejected,
        "zero_volume_fills": zero_volume,
        "buy_hold_zero_volume_fills": passive_zero_volume,
    }
    return report, strategy_path, passive_path


def run_backtest(
    model,
    df: pd.DataFrame,
    start_cash: float = START_CASH,
    commission: float = COMMISSION,
) -> float:
    """Return the final portfolio value. See backtest_report for both accounts."""
    return backtest_report(model, df, start_cash, commission)["final_value"]
