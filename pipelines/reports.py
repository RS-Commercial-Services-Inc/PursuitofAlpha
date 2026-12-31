"""Rebuild the reader table from the two original reports, preserving precision."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import re
import subprocess
from datetime import datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path

from modules.backtesting_workflow import BUY, COMMISSION, HOLD, SELL, START_CASH, TARGET
from modules.feature_engineering import FEATURE_COLS
from modules.model_training import LOOKAHEAD

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "reports/2026-12-30"
REFERENCE = ROOT / "reports/2026-12-31"
FIELDS = (
    "window train_start last_fit_feature last_seen train_labels test_start test_end "
    "test_bars test_labels auc constant_auc final_value strategy_return buy_hold_return "
    "excess_return max_drawdown buy_hold_max_drawdown entries rejected zero_volume_fills "
    "buy_hold_zero_volume_fills sha256"
).split()


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summary_bytes(directory: Path) -> bytes:
    """Reject mismatched samples, crossed boundaries and incomplete fold sequences."""
    (hold,) = read_rows(directory / "holdout.csv")
    folds = read_rows(directory / "walk_forward.csv")
    if [r["fold"] for r in folds] != list("12345"):
        raise ValueError("Expected folds 1 to 5 in order")
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for i, row in enumerate([hold, *folds]):
        dates = [
            datetime.fromisoformat(row[k])
            for k in (
                "train_start",
                "last_fit_feature",
                "last_seen",
                "test_start",
                "test_end",
            )
        ]
        if not all(a < b for a, b in zip(dates, dates[1:])):
            raise ValueError("Invalid split or unresolved training labels")
        if row["sha256"] != hold["sha256"] or not re.fullmatch(
            "[a-f0-9]{64}", row["sha256"]
        ):
            raise ValueError("Inconsistent snapshot")
        if i > 1 and folds[i - 2]["test_end"] != row["last_seen"]:
            raise ValueError("Folds must be contiguous and non-overlapping")
        if int(row["test_labels"]) + LOOKAHEAD != int(row["test_bars"]):
            raise ValueError("Test labels must resolve inside the window")
        row["window"] = f"fold_{i}" if i else "holdout"
        row["excess_return"] = str(
            Decimal(row["strategy_return"]) - Decimal(row["buy_hold_return"])
        )
        writer.writerow([row[k] for k in FIELDS])
    return out.getvalue().encode()


def revision():
    """Report the checkout revision or Git's archive substitution, never guess a hash."""
    if (ROOT / ".git").exists():
        try:

            def git(*args):
                return subprocess.check_output(
                    ["git", *args], cwd=ROOT, text=True
                ).strip()

            return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
    file = ROOT / "SOURCE_COMMIT"
    commit = file.read_text().strip() if file.is_file() else ""
    return (commit if re.fullmatch("[a-f0-9]{40}", commit) else None), None


def record_run(
    directory,
    digest,
    model,
    reports=("holdout.csv", "walk_forward.csv", "results.csv"),
    features=FEATURE_COLS,
):
    """Save portable provenance alongside the reports without touching the reference."""
    commit, dirty = revision()
    metadata = {
        "commit": commit,
        "dirty": dirty,
        "snapshot_sha256": digest,
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "versions": {
            p: version(p)
            for p in (
                "backtrader",
                "joblib",
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "ta",
                "yfinance",
            )
        },
        "features": features,
        "model": model.get_params(),
        "split_policy": getattr(model, "split_policy_", "native"),
        "execution": dict(
            lookahead=LOOKAHEAD,
            hold=HOLD,
            capital=START_CASH,
            commission=COMMISSION,
            target=TARGET,
            buy=BUY,
            sell=SELL,
        ),
        "reports": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in reports
        },
    }
    (directory / "run.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )


def check_replay(directory: Path):
    """Match the actual run to every published table, without rounding any values."""
    for subdir in ("", "sensitivity"):
        baseline = REFERENCE / subdir
        local = directory / subdir
        expected = json.loads((baseline / "run.json").read_text())
        observed = json.loads((local / "run.json").read_text())
        for key in (
            "snapshot_sha256",
            "model",
            "execution",
            "features",
            "split_policy",
        ):
            if expected[key] != observed.get(key):
                raise ValueError(f"Replay differs in {key} for {local}")
        for name, digest in expected["reports"].items():
            actual = hashlib.sha256((local / name).read_bytes()).hexdigest()
            if actual != digest or observed["reports"].get(name) != digest:
                raise ValueError(f"Replay differs in {local / name}")
            print(f"Matched {local / name}  {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Compare without writing")
    group.add_argument(
        "--check-replay",
        action="store_true",
        help="Compare a fresh study and sensitivity run with all seven reference CSVs",
    )
    args = parser.parse_args()
    from pipelines.audit import verify_aggregates

    reference = summary_bytes(REFERENCE)
    target = ROOT / "results.csv"
    if args.check or args.check_replay:
        if reference != target.read_bytes():
            raise SystemExit("results.csv differs from the six recorded evaluations")
    else:
        target.write_bytes(reference)
    verify_aggregates(REFERENCE, target)
    if args.check_replay:
        from pipelines.settings import METRICS

        check_replay(METRICS)
    print(
        "results.csv: 6 windows, 22 fields, SHA-256",
        hashlib.sha256(reference).hexdigest(),
    )


if __name__ == "__main__":
    main()
