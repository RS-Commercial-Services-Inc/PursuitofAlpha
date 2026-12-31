import re
from pathlib import Path


def test_documented_make_targets_exist():
    project_root = Path(__file__).resolve().parents[1]
    readme = (project_root / "README.md").read_text()
    readme += "\n" + (project_root / "AGENTS.md").read_text()
    makefile = (project_root / "Makefile").read_text()
    documented_targets = set(
        re.findall(r"(?:^|`)make ([a-z][a-z0-9-]*)", readme, re.MULTILINE)
    )
    available_targets = set(re.findall(r"^([a-z][a-z0-9-]*):", makefile, re.MULTILINE))

    assert documented_targets >= {"backtest", "full", "scaffold", "train", "verify"}
    assert documented_targets <= available_targets


def test_pipeline_commands_use_module_execution():
    project_root = Path(__file__).resolve().parents[1]
    readme = (project_root / "README.md").read_text()
    readme += "\n" + (project_root / "AGENTS.md").read_text()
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
        line = next(
            line for line in readme.splitlines() if line.startswith(f"| {label} |")
        )
        cells = [item.strip() for item in line.strip("|").split("|")]
        assert cells[3] == f"{float(row['auc']):.4f}"
        keys = [
            "strategy_return",
            "buy_hold_return",
            "max_drawdown",
            "buy_hold_max_drawdown",
        ]
        assert cells[4:8] == [f"{float(row[key]):.2%}" for key in keys]
        assert cells[8] == row["entries"]


def test_source_package_and_archived_examples():
    import hashlib

    root = Path(__file__).resolve().parents[1]
    assert hashlib.sha256((root / "LICENSE").read_bytes()).hexdigest() == (
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    )
    assert {p.name for p in root.glob("*.ipynb")} == {
        "BacktestAlpha.ipynb",
        "backtesting_workflow_py.ipynb",
    }
    assert not (root / "pursuit_of_alpha_spec.json").exists()
    archive = root / "archive"
    if archive.exists():
        assert "Historical" in (archive / "README.md").read_text()
        setup = (archive / "notebooks/PursuitMaprun.ipynb.txt").read_text()
        assert "rmtree" not in setup and "raise FileExistsError" in setup
    assert "archive export-ignore" in (root / ".gitattributes").read_text()
    assert "SOURCE_COMMIT export-subst" in (root / ".gitattributes").read_text()


def test_method_claims_match_diagnostics():
    import csv

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    reports = root / "reports/2026-12-30/sensitivity"
    with (reports / "intervals.csv").open() as f:
        for r in csv.DictReader(f):
            if r["window"] in ("holdout", "folds_4_5") and r["metric"] in (
                "auc",
                "strategy_return",
            ):
                precision = ".4f" if r["metric"] == "auc" else ".2%"
                assert (
                    f"{float(r['low']):{precision}} to {float(r['high']):{precision}}"
                    in readme
                )
    with (reports / "costs.csv").open() as f:
        bracket = [
            r["bps_per_side"]
            for r in csv.DictReader(f)
            if r["window"] == "folds_1_5" and r["bracket"] == "True"
        ]
    assert " to ".join(bracket) + " basis points" in readme
