"""Regression tests for ingestion, saved runs, and the CLI. No network required."""

from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import modules.data_ingestion as ingestion
from modules.backtesting_workflow import backtest_report
from modules.feature_engineering import FEATURE_COLS, add_indicators
from modules.model_training import LOOKAHEAD
from pipelines import backtest_pipeline, evaluate_model, full_pipeline, train_pipeline
from pipelines.settings import EXCHANGE, MODEL_PATH, load_features

END = date(2025, 10, 1)


def fake_download(ticker, start=None, end=None, **_):
    """Mimic yfinance columns, with generated hourly observations."""
    rng = np.random.default_rng(0)
    idx = pd.date_range(end=end, periods=550, freq="h", tz=EXCHANGE, inclusive="left")
    close = 150 * np.exp(np.cumsum(rng.normal(0, 0.004, len(idx))))
    df = pd.DataFrame(
        {
            "Close": close,
            "High": close * 1.002,
            "Low": close * 0.998,
            "Open": close,
            "Volume": rng.integers(1_000_000, 5_000_000, len(idx)),
        },
        index=idx,
    )
    df.columns = pd.MultiIndex.from_product([df.columns, [ticker]], names=["Price", "Ticker"])
    return df


@pytest.fixture
def offline(monkeypatch, tmp_path):
    calls = []

    def record(ticker, **kwargs):
        calls.append((ticker, kwargs))
        return fake_download(ticker, **kwargs)

    monkeypatch.setattr(ingestion.yf, "download", record)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["prog"])
    return calls


@pytest.mark.parametrize("layout", ["price_first", "ticker_first", "flat"])
def test_multiindex_columns_keep_price_names(layout, monkeypatch):
    raw = fake_download("AAPL", end=END)
    if layout == "ticker_first":
        raw = raw.swaplevel(axis=1)
    if layout == "flat":
        raw.columns = raw.columns.get_level_values("Price")
    monkeypatch.setattr(ingestion.yf, "download", lambda *a, **k: raw)
    df = ingestion.download_data(["AAPL"], "2025-01-01", END)["AAPL"]
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert df["Close"].iloc[0] == raw.iloc[0, 0]


def test_selects_only_requested_ticker(monkeypatch):
    raw = pd.concat(
        [fake_download(t, end=END) * factor for t, factor in [("MSFT", 3), ("AAPL", 1)]], axis=1
    )
    monkeypatch.setattr(ingestion.yf, "download", lambda *a, **k: raw)
    data = ingestion.download_data(["AAPL"], "2025-01-01", END)
    assert data["AAPL"]["Close"].iloc[0] == raw["Close", "AAPL"].iloc[0]
    with pytest.raises(ValueError, match="symbol missing"):
        ingestion.download_data(["SPY"], "2025-01-01", END)


@pytest.mark.parametrize("problem", ["duplicate", "reversed", "nan", "bad_high", "split"])
def test_bad_input_fails_closed(monkeypatch, problem):
    raw = fake_download("AAPL", end=END)
    if problem == "duplicate":
        raw = pd.concat([raw, raw.tail(1)])
    elif problem == "reversed":
        raw = raw.iloc[::-1]
    elif problem == "nan":
        raw.iloc[5, 0] = np.nan
    elif problem == "bad_high":
        raw.iloc[0, 1] = 0
    else:
        raw["Stock Splits", "AAPL"] = 2
    monkeypatch.setattr(ingestion.yf, "download", lambda *a, **k: raw)
    with pytest.raises(ValueError):
        load_features(end=END)


def test_backtest_scores_the_training_features(offline):
    df = add_indicators(ingestion.download_data(["AAPL"], "2025-01-01", END)["AAPL"])

    class Recorder:
        def predict_proba(self, X):
            self.X = X
            return np.full((len(X), 2), 0.5)

    model = Recorder()
    report = backtest_report(model, df)
    np.testing.assert_allclose(model.X, df[list(FEATURE_COLS)].to_numpy())
    assert report["entries"] == 0
    assert report["final_value"] == 100_000.0


def test_train_then_backtest_uses_only_unseen_bars(offline, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["prog", "--end", str(END)])
    train_pipeline.main()
    monkeypatch.setattr("sys.argv", ["prog"])
    backtest_pipeline.main()
    evaluate_model.main()
    assert "Buy-and-hold return" in capsys.readouterr().out
    assert len(offline) == 1
    ticker, kwargs = offline[0]
    assert ticker == "AAPL" and kwargs["interval"] == "1h" and not kwargs["auto_adjust"]
    assert kwargs["start"] == str(END - timedelta(days=725)) and kwargs["end"] == str(END)

    bundle = joblib.load(MODEL_PATH)
    df, _ = load_features(snapshot=Path(bundle["snapshot"]))
    n_train = len(df) * 8 // 10
    assert bundle["last_seen"] == df.index[n_train - 1]
    assert bundle["last_fit_feature"] == df.index[n_train - 1 - LOOKAHEAD]
    assert bundle["test_start"] == df.index[n_train]
    assert bundle["train_labels"] == n_train - LOOKAHEAD
    assert bundle["test_labels"] == len(df) - n_train - LOOKAHEAD
    diagnostics = pd.read_csv("metrics/evaluation_metrics.csv")
    assert diagnostics.loc[0, "roc_auc"] == pytest.approx(bundle["auc"])
    assert diagnostics.loc[0, "labels"] == bundle["test_labels"]
    bundle["last_seen"] = df.index[n_train - 2]
    with pytest.raises(ValueError, match="window differs"):
        backtest_pipeline.test_window(bundle, df)


def test_full_downloads_once_and_replay_is_identical(offline, monkeypatch):
    monkeypatch.setattr("sys.argv", ["prog", "--end", str(END)])
    full_pipeline.main()
    reports = {p: p.read_bytes() for p in Path("metrics").glob("*.csv")}
    assert set(x.name for x in reports) == {"holdout.csv", "walk_forward.csv", "results.csv"}
    snapshot = next(Path("data/snapshots").glob("*.csv"))
    monkeypatch.setattr("sys.argv", ["prog", "--snapshot", str(snapshot.resolve())])
    full_pipeline.main()
    assert len(offline) == 1
    assert all(p.read_bytes() == content for p, content in reports.items())
    snapshot.write_bytes(snapshot.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        backtest_pipeline.load_run()


def test_empty_download_gives_clear_error(offline, monkeypatch):
    monkeypatch.setattr(ingestion.yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(SystemExit, match="No 1h data"):
        load_features(end=END)
    assert not MODEL_PATH.exists()


def test_replay_checks_exclusive_end_date(offline):
    _, source = load_features(end=END)
    csv = Path(source["snapshot"])
    shifted = csv.with_name(csv.name.replace(str(END), str(END - timedelta(days=1))))
    csv.rename(shifted)
    with pytest.raises(ValueError, match="outside the requested date range"):
        load_features(snapshot=shifted)


def test_future_end_rejected_before_download(offline):
    with pytest.raises(ValueError, match="exclude the current session"):
        load_features(end=date.max)
    assert offline == []


def test_missing_snapshot_is_actionable_and_never_downloads(offline):
    missing = Path("AAPL-1h-2026-12-30-" + "a" * 64 + ".csv")
    with pytest.raises(SystemExit, match="Snapshot not found.*make full"):
        load_features(snapshot=missing)
    assert not offline


def test_two_transfer_tickers_share_real_yfinance_sqlite(offline, monkeypatch):
    """Exercise real yfinance store and lookup, mocking only provider prices."""
    from yfinance.cache import get_tz_cache

    train_pipeline.train(end=END)
    calls = []

    def cached_download(ticker, **kwargs):
        cache = get_tz_cache()
        if ticker == "GOOG":
            assert cache.lookup("MSFT") == "America/New_York"
        cache.store(ticker, "America/New_York")
        assert cache.lookup(ticker) == "America/New_York"
        calls.append(ticker)
        return fake_download(ticker, **kwargs)

    monkeypatch.setattr(ingestion.yf, "download", cached_download)
    monkeypatch.setattr("sys.argv", ["prog", "--also", "MSFT", "GOOG"])
    evaluate_model.main()
    assert calls == ["MSFT", "GOOG"]
    assert pd.read_csv("metrics/evaluation_metrics.csv").ticker.tolist() == ["AAPL", *calls]
    assert Path(ingestion._yahoo_cache().name).is_dir()


def test_refuse_bundles_fitted_before_split_policy(offline):
    bundle, _ = train_pipeline.train(END)
    del bundle["model"].split_policy_
    joblib.dump(bundle, MODEL_PATH)
    with pytest.raises(SystemExit, match="split policy"):
        backtest_pipeline.load_run()
