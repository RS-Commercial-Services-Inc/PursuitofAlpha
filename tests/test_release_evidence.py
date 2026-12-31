"""Black-box regression checks plus exact checks for the immutable published tables."""

import hashlib
import platform

import pytest

from modules.backtesting_workflow import backtest_report
from modules.feature_engineering import add_indicators
from modules.validation import fit_window, holdout_start
from pipelines.reports import FIELDS, REFERENCE, ROOT, read_rows, summary_bytes
from synthetic_backtest import BacktestParameters, generate_price_series


def test_exact_published_table_and_dictionary():
    table = summary_bytes(REFERENCE)
    assert table == (ROOT / "results.csv").read_bytes()
    assert hashlib.sha256(table).hexdigest() == (
        "51f5bd00bcc1430631cbc1a241175477f11aa059fed763c888d62fbdca002404"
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
    # These are independent measurements with the same seed and dependency lock.
    # Keep exact per-platform targets. An across-platform tolerance hides regressions.
    reference = {"Darwin": 0.5282601293837248, "Linux": 0.5271251844285552}
    system = platform.system()
    if system in reference:
        assert record["auc"] == pytest.approx(reference[system], abs=1e-12)
    else:
        assert any(abs(record["auc"] - v) < 1e-12 for v in reference.values())
    result = backtest_report(model, data.iloc[start:])
    assert result["entries"] == 45
    assert result["final_value"] == pytest.approx(86707.93761340244, abs=1e-6)
    assert result["max_drawdown"] == pytest.approx(0.18493284927021814, abs=1e-10)
    assert result["buy_hold_return"] == pytest.approx(-0.025250346697830106, abs=1e-10)
