"""Black-box regression checks plus exact checks for the immutable published tables."""

import hashlib
import json

import pytest

from modules.backtesting_workflow import backtest_report
from modules.feature_engineering import add_indicators
from modules.validation import fit_window, holdout_start
from pipelines.reports import FIELDS, LEGACY, REFERENCE, ROOT, read_rows, summary_bytes
from synthetic_backtest import BacktestParameters, generate_price_series


def test_exact_published_table_and_dictionary():
    table = summary_bytes(REFERENCE)
    assert table == (ROOT / "results.csv").read_bytes()
    assert hashlib.sha256(table).hexdigest() == (
        "83afd72746eecc79a3e7c30bd49dac338e220a1275aecfd3a8ab928425235dde"
    )
    dictionary = read_rows(ROOT / "data_dictionary.csv")
    assert [row["field"] for row in dictionary] == FIELDS
    assert all(row["unit"] and row["definition"] for row in dictionary)


def test_seeded_reference_estimator_and_broker():
    data = add_indicators(generate_price_series(BacktestParameters()))
    start = holdout_start(len(data))
    model, record = fit_window(data, start)
    assert (model.n_estimators_, model.max_depth, model.random_state) == (200, 3, 42)
    assert record["test_labels"] == 188
    assert record["auc"] == pytest.approx(0.5195210532289184, abs=1e-12)
    result = backtest_report(model, data.iloc[start:])
    assert result["entries"] == 46
    assert result["final_value"] == pytest.approx(90313.80788204708, abs=1e-6)
    assert result["max_drawdown"] == pytest.approx(0.1767555018904997, abs=1e-10)
    assert result["buy_hold_return"] == pytest.approx(-0.025250346697830106, abs=1e-10)


def test_preserve_pre_correction_results_and_identical_model_and_cost_settings():
    original = summary_bytes(LEGACY)
    assert original == (LEGACY / "results.csv").read_bytes()
    assert hashlib.sha256(original).hexdigest() == (
        "51f5bd00bcc1430631cbc1a241175477f11aa059fed763c888d62fbdca002404"
    )
    before, after = [
        json.loads((p / "run.json").read_text()) for p in (LEGACY, REFERENCE)
    ]
    for key in ("snapshot_sha256", "features", "model", "execution"):
        assert before[key] == after[key]
    for a, b in zip(
        read_rows(LEGACY / "results.csv"), read_rows(ROOT / "results.csv"), strict=True
    ):
        for k in FIELDS[:9] + [
            "constant_auc",
            "buy_hold_return",
            "buy_hold_max_drawdown",
            "sha256",
        ]:
            assert a[k] == b[k]
