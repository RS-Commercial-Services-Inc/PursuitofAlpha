"""Single-ticker Yahoo downloads and checks shared with snapshot replay."""

from __future__ import annotations

import datetime as dt
import tempfile
from functools import lru_cache
from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


@lru_cache(maxsize=1)
def _yahoo_cache():
    """Keep the one process-wide yfinance SQLite directory until process exit."""
    directory = tempfile.TemporaryDirectory(prefix="pursuit-yfinance-")
    yf.set_tz_cache_location(directory.name)
    return directory


def _normalize_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Select one symbol in either yfinance MultiIndex layout, or accept flat fields."""
    if isinstance(df.columns, pd.MultiIndex):
        levels = [
            i
            for i in range(df.columns.nlevels)
            if set(OHLCV).issubset(df.columns.get_level_values(i))
        ]
        if len(levels) != 1 or df.columns.nlevels != 2:
            raise ValueError(f"{ticker}: ambiguous Yahoo columns")
        try:
            df = df.xs(ticker.upper(), axis=1, level=1 - levels[0])
        except KeyError as exc:
            raise ValueError(f"{ticker}: symbol missing in Yahoo response") from exc
    if not df.columns.is_unique or not set(OHLCV).issubset(df.columns):
        raise ValueError(f"{ticker}: expected unique OHLCV fields")
    return df


def validate_bars(df: pd.DataFrame) -> None:
    """Reject malformed rows instead of silently compressing a prediction horizon."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must be indexed by DatetimeIndex")
    if (
        df.empty
        or df.index.hasnans
        or not df.index.is_monotonic_increasing
        or not df.index.is_unique
    ):
        raise ValueError("Expected nonempty, strictly increasing timestamps")
    if not df.columns.is_unique or not set(OHLCV).issubset(df.columns):
        raise ValueError("Expected unique OHLCV fields")
    prices = df[["Open", "Close"]]
    if (
        not np.isfinite(df[OHLCV].to_numpy(dtype=float)).all()
        or (df["Low"] <= 0).any()
        or (df["Volume"] < 0).any()
        or (df["High"] < prices.max(axis=1)).any()
        or (df["Low"] > prices.min(axis=1)).any()
    ):
        raise ValueError("Invalid OHLCV values")


def download_data(
    tickers: Iterable[str],
    start: str | dt.date,
    end: str | dt.date,
    interval: str = "1h",
    auto_adjust: bool = True,
) -> dict[str, pd.DataFrame]:
    """Request [start, end) one ticker at a time. Omit genuinely empty responses."""
    start, end = (v if isinstance(v, str) else v.strftime("%Y-%m-%d") for v in (start, end))
    _yahoo_cache()
    result = {}
    for ticker in tickers:
        frame = yf.download(
            ticker,
            start=start,
            end=end,
            interval=interval,
            progress=False,
            threads=False,
            auto_adjust=auto_adjust,
            actions=True,
            timeout=20,
        )
        if frame is None or frame.empty:
            continue
        frame = _normalize_columns(frame, ticker)
        if not auto_adjust and "Stock Splits" in frame and frame["Stock Splits"].ne(0).any():
            raise ValueError(f"{ticker}: split in sample, review price and share conventions")
        bars = frame[OHLCV].copy()
        bars.index = pd.to_datetime(bars.index)
        bars.index.name = "Datetime"
        bars.columns.name = None
        validate_bars(bars)
        result[ticker] = bars
    return result
