"""The reserved dates use generated prices only in CI."""

import numpy as np
import pandas as pd
import pytest

from modules.data_ingestion import OHLCV
from pipelines.forward_v2 import FIRST_UNSEEN, RELATIVE, forward_split
from pipelines.settings import EXCHANGE
from synthetic_backtest import BacktestParameters, generate_price_series


def prices(factor=1):
    data = generate_price_series(BacktestParameters(n_steps=422))
    data.index = pd.date_range(
        start=pd.Timestamp(FIRST_UNSEEN, tz=EXCHANGE) - pd.Timedelta(hours=400),
        periods=422,
        freq="h",
    )
    data[OHLCV[:4]] *= factor
    return data.iloc[:-22], data.iloc[-22:]


def test_rescaling_leaves_relative_features_and_predictions_unchanged():
    _, test, y, score = forward_split(*prices(), relative=True)
    assert test.index[0].date() == FIRST_UNSEEN
    for factor in (0.01, 73, 1000):
        _, other, target, output = forward_split(*prices(factor), relative=True)
        np.testing.assert_array_equal(test[list(RELATIVE)], other[list(RELATIVE)])
        np.testing.assert_array_equal(y, target)
        np.testing.assert_array_equal(score, output)


def test_reject_old_dates_or_training_overlap():
    before, after = prices()
    with pytest.raises(ValueError, match="after December"):
        forward_split(before.iloc[:-30], before.iloc[-30:], relative=True)
    with pytest.raises(ValueError, match="after December"):
        forward_split(pd.concat([before, after.head(1)]), after, relative=True)


def test_appending_future_prices_cannot_change_fit_or_prior_predictions():
    before, after = prices()
    short = forward_split(before, after.iloc[:9], relative=True)[3]
    full = forward_split(before, after, relative=True)[3]
    np.testing.assert_array_equal(short, full[:9])
