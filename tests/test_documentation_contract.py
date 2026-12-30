import re
from pathlib import Path


def test_documented_make_targets_exist():
    project_root = Path(__file__).resolve().parents[1]
    readme = (project_root / "README.md").read_text()
    makefile = (project_root / "Makefile").read_text()
    documented_targets = set(re.findall(r"\bmake ([a-z][a-z0-9-]*)", readme))
    available_targets = set(re.findall(r"^([a-z][a-z0-9-]*):", makefile, re.MULTILINE))

    assert documented_targets >= {"backtest", "full", "scaffold", "train", "verify"}
    assert documented_targets <= available_targets


def test_pipeline_commands_use_module_execution():
    project_root = Path(__file__).resolve().parents[1]
    readme = (project_root / "README.md").read_text()
    makefile = (project_root / "Makefile").read_text()
    full_pipeline = (project_root / "pipelines" / "full_pipeline.py").read_text()

    file_path_invocation = re.compile(r"(?:python|\$\(PYTHON\))\s+pipelines/[^\s]+\.py")
    assert not file_path_invocation.search(readme)
    assert not file_path_invocation.search(makefile)
    assert '"pipelines/train_pipeline.py"' not in full_pipeline
    assert '"pipelines/backtest_pipeline.py"' not in full_pipeline


def test_dated_results_agree_with_readme_and_citation():
    """Keep the published table linked to full-precision, dated evidence."""
    import csv

    import yaml

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    citation = yaml.safe_load((root / "CITATION.cff").read_text())
    assert citation["repository-code"] == "https://github.com/lionatzion/PursuitofAlpha"
    assert citation["authors"]
    results = root / "reports" / "2026-12-30"
    with (results / "holdout.csv").open() as f:
        holdout = next(csv.DictReader(f))
    with (results / "walk_forward.csv").open() as f:
        folds = list(csv.DictReader(f))
    assert len(folds) == 5
    assert holdout["test_start"] == folds[3]["test_start"]
    assert holdout["test_end"] == folds[4]["test_end"]
    assert holdout["sha256"] in readme
    for i, row in enumerate([holdout, *folds]):
        assert row["sha256"] == holdout["sha256"]
        assert row["last_fit_feature"] < row["last_seen"] < row["test_start"]
        if i > 1:
            assert folds[i - 2]["test_end"] == row["last_seen"]
        label = f"Fold {i}" if i else "Holdout"
        line = next(line for line in readme.splitlines() if line.startswith(f"| {label} |"))
        cells = [item.strip() for item in line.strip("|").split("|")]
        assert cells[3] == f"{float(row['auc']):.4f}"
        keys = ["strategy_return", "buy_hold_return", "max_drawdown", "buy_hold_max_drawdown"]
        assert cells[4:8] == [f"{float(row[key]):.2%}" for key in keys]
        assert cells[8] == row["entries"]
