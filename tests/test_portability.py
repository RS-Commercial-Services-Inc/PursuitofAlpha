"""Use the same public fixture and exact report hashes on every OS."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier

from modules.data_ingestion import OHLCV
from modules.model_training import fit_classifier
from modules.split_ties import POLICY, resolve_split_ties
from pipelines import full_pipeline, reports
from pipelines.settings import EXCHANGE


@pytest.mark.parametrize("reverse", [True, False])
def test_tied_splits_choose_first_feature_preserving_training_leaf_ids(reverse):
    first = np.arange(16, dtype=float)
    X = np.column_stack((first, -first if reverse else first))
    y = (first >= 8).astype(int)
    # Exercise both native outcomes. The features give the same partition but
    # the two rules disagree on a new row with mismatched feature values.
    options = {}
    for seed in range(20):
        candidate = GradientBoostingClassifier(
            n_estimators=1, max_depth=1, random_state=seed
        ).fit(X, y)
        options[candidate.estimators_[0, 0].tree_.feature[0]] = candidate
        if len(options) == 2:
            break
    assert set(options) == {0, 1}
    probe = np.array([[0.0, -15.0 if reverse else 15.0]])
    assert options[0].predict(probe)[0] != options[1].predict(probe)[0]
    for feature, model in options.items():
        ids = model.apply(X)
        scores = model.predict_proba(X)
        tree = model.estimators_[0, 0].tree_
        values = tree.value.copy()
        assert resolve_split_ties(model, X) == int(feature == 1)
        assert (tree.feature[0], tree.threshold[0]) == (0, 7.5)
        np.testing.assert_array_equal(model.apply(X), ids)
        np.testing.assert_array_equal(model.predict_proba(X), scores)
        np.testing.assert_array_equal(tree.value, values)
        assert resolve_split_ties(model, X) == 0
    np.testing.assert_array_equal(
        options[0].predict_proba(probe), options[1].predict_proba(probe)
    )


def test_near_tie_is_not_an_equivalent_partition():
    first = np.arange(20, dtype=float)
    second = first.copy()
    first[[9, 10]] = first[[10, 9]]
    X = np.column_stack([first, second])
    model = GradientBoostingClassifier(
        n_estimators=1, max_depth=1, random_state=42
    ).fit(X, second >= 10)
    tree = model.estimators_[0, 0].tree_
    assert tree.feature[0] == 1
    assert resolve_split_ties(model, X) == 0
    assert tree.feature[0] == 1


def test_all_native_training_predictions_and_settings_survive_tie_resolution():
    rng = np.random.default_rng(92)
    X = rng.integers(0, 16, (450, 3)).astype(float)
    X = np.column_stack([X, -X[:, 0], X[:, 1]])
    y = rng.integers(0, 2, len(X))
    original = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, random_state=42
    ).fit(X, y)
    model = fit_classifier(X, y)
    assert model.get_params() == original.get_params()
    assert model.split_policy_ == POLICY
    assert model.resolved_splits_ > 0
    np.testing.assert_array_equal(original.predict_proba(X), model.predict_proba(X))
    np.testing.assert_array_equal(original.apply(X), model.apply(X))
    with pytest.raises(ValueError, match="fitted training rows"):
        resolve_split_ties(model, X[:-1])


def test_portable_full_run_on_exact_synthetic_prices(tmp_path, monkeypatch):
    """Integer ticks give exactly the same input bytes, including on x86-64 and ARM."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(42)
    close = 150 + rng.integers(-16, 17, 720).cumsum() / 16
    op = np.r_[150.0, close[:-1]]
    bars = pd.DataFrame(
        dict(
            Open=op,
            High=np.maximum(op, close),
            Low=np.minimum(op, close),
            Close=close,
            Volume=1_000_000,
        ),
        index=pd.date_range(
            "2025-01-01", periods=len(close), freq="h", tz=EXCHANGE, name="Datetime"
        ),
    )
    data = bars[OHLCV].tz_convert("UTC").to_csv(lineterminator="\n").encode()
    digest = hashlib.sha256(data).hexdigest()
    source = tmp_path / f"AAPL-1h-2025-02-01-{digest}.csv"
    source.write_bytes(data)
    monkeypatch.setattr("sys.argv", ["full_pipeline", "--snapshot", str(source)])
    full_pipeline.main()
    observed = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path("metrics").glob("*.csv")
    }
    assert observed == FIXTURE_HASHES


FIXTURE_HASHES = {
    "holdout.csv": "0bf84c33a0a0c994d62846f51dc39124d32fdb286c4cecae52223b765fc64a6a",
    "results.csv": "d6fba3afeed86945050ad9b4c2b3d32e46bb6c496b0236438ec6437663942120",
    "walk_forward.csv": "6f282e85d711b20a84ece3064f053e94786f7f617f8b797261451e253926a28c",
}


def test_reference_verifier_fails_on_one_changed_cell(tmp_path):
    import shutil

    for folder in ("", "sensitivity"):
        dest = tmp_path / folder
        dest.mkdir(exist_ok=True)
        for path in (reports.REFERENCE / folder).glob("*"):
            if path.suffix in (".csv", ".json"):
                shutil.copy(path, dest)
    shutil.copy(reports.ROOT / "results.csv", tmp_path / "results.csv")
    reports.check_replay(tmp_path)
    table = tmp_path / "sensitivity/costs.csv"
    table.write_bytes(table.read_bytes().replace(b"holdout", b"changed", 1))
    with pytest.raises(ValueError, match="costs.csv"):
        reports.check_replay(tmp_path)


def test_published_comparison_identifies_the_seven_reference_tables():
    import json

    source = reports.REFERENCE
    record = json.loads((source / "portability.json").read_text())
    hashes = {}
    for prefix in ("", "sensitivity/"):
        run = json.loads((source / prefix / "run.json").read_text())
        assert run["commit"] == record["source_commit"]
        assert run["split_policy"] == POLICY
        assert run["snapshot_sha256"] == record["snapshot_sha256"]
        hashes.update({prefix + key: val for key, val in run["reports"].items()})
    assert len(hashes) == 7
    assert hashes == record["exact_csv_sha256"]
    assert record["observations_including_overlapping_windows"] == sum(
        int(row["test_bars"]) for row in reports.read_rows(reports.ROOT / "results.csv")
    )
