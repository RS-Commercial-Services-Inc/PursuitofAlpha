"""Fixed AAPL study settings and integrity-checked local Yahoo snapshots."""

from __future__ import annotations

import argparse
import hashlib
import io
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from modules.data_ingestion import OHLCV, download_data, validate_bars
from modules.feature_engineering import add_indicators

TICKER = "AAPL"
INTERVAL = "1h"
EXCHANGE = ZoneInfo("America/New_York")
LOOKBACK_DAYS = 725
TEST_SIZE = 0.2
MODEL_PATH = Path("models/gradient_boost_model.joblib")
METRICS = Path("metrics")
SNAPSHOTS = Path("data/snapshots")


def input_args(description: str):
    """Share the same data selection options between training and the full run."""
    parser = argparse.ArgumentParser(description=description)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--end", type=date.fromisoformat, help="Exclusive NY date (YYYY-MM-DD)")
    group.add_argument("--snapshot", type=Path, help="Replay a saved AAPL CSV without network I/O")
    return parser.parse_args()


def download_bars(ticker: str, end: date) -> pd.DataFrame:
    """Only use prior sessions and exclude adjusted close and dividend corrections."""
    if end > datetime.now(EXCHANGE).date():
        raise ValueError("End date must exclude the current session")
    start = end - timedelta(days=LOOKBACK_DAYS)
    prices = download_data([ticker], start, end, interval=INTERVAL, auto_adjust=False)
    if ticker not in prices:
        raise SystemExit(
            f"No {INTERVAL} data for {ticker} in [{start}, {end}). Check connectivity, the reported provider error and hourly retention."
        )
    bars = prices[ticker]
    if bars.index.tz is None:
        raise ValueError("Expected timezone-aware Yahoo intraday timestamps")
    bars.index = bars.index.tz_convert(EXCHANGE)
    _check_dates(bars, end)
    return bars


def _check_dates(bars, end):
    start = end - timedelta(days=LOOKBACK_DAYS)
    if bars.index[0].date() < start or bars.index[-1].date() >= end:
        raise ValueError("Bars outside the requested date range")


def read_snapshot(path: Path) -> tuple[pd.DataFrame, date, str]:
    """Verify the recorded bytes before parsing. The file name identifies the request."""
    match = re.fullmatch(
        rf"{TICKER}-{INTERVAL}-(\d{{4}}-\d{{2}}-\d{{2}})-([a-f0-9]{{64}})\.csv", path.name
    )
    if not match:
        raise ValueError("Expected an AAPL hourly snapshot produced by this pipeline")
    end = date.fromisoformat(match[1])
    if not path.is_file():
        raise SystemExit(
            f"Snapshot not found: {path}. Raw Yahoo prices are not bundled. "
            "Supply your saved CSV or run make full for a new rolling sample."
        )
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != match[2]:
        raise ValueError("Snapshot SHA-256 mismatch")
    bars = pd.read_csv(io.BytesIO(raw), index_col="Datetime", float_precision="round_trip")
    bars.index = pd.to_datetime(bars.index, utc=True).tz_convert(EXCHANGE)
    if list(bars.columns) != OHLCV:
        raise ValueError("Unexpected snapshot columns")
    validate_bars(bars)
    _check_dates(bars, end)
    return bars, end, digest


def load_features(end: date | None = None, snapshot: Path | None = None):
    """One download per run. Train, score and replay from exactly the same CSV bytes."""
    if snapshot is None:
        end = end or datetime.now(EXCHANGE).date()
        bars = download_bars(TICKER, end)
        raw = bars.tz_convert("UTC").to_csv(lineterminator="\n").encode()
        digest = hashlib.sha256(raw).hexdigest()
        SNAPSHOTS.mkdir(parents=True, exist_ok=True)
        snapshot = SNAPSHOTS / f"{TICKER}-{INTERVAL}-{end}-{digest}.csv"
        if not snapshot.exists():
            snapshot.write_bytes(raw)
    bars, end, digest = read_snapshot(snapshot)
    features = add_indicators(bars)
    if features.empty or not features.index.equals(bars.index[49:]):
        raise ValueError("Missing indicators after the 49-bar warm-up")
    counts = bars.groupby(bars.index.date).size()
    source = {
        "snapshot": str(snapshot),
        "sha256": digest,
        "request_start": end - timedelta(days=LOOKBACK_DAYS),
        "request_end_exclusive": end,
        "bars": len(bars),
        "sessions": len(counts),
        "sessions_under_seven_bars": int((counts < 7).sum()),
        "zero_volume_bars": int((bars.Volume == 0).sum()),
        "first_bar": bars.index[0],
        "last_bar": bars.index[-1],
    }
    return features, source
