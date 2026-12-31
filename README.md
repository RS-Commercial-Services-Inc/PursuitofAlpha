# Pursuit of Alpha

Can four price indicators predict the direction of AAPL over the next three hourly bars? This
Python study tests a gradient boosting classifier against a passive investment in the same stock.
It separates a ranking question (ROC AUC) from a trading question (return after commissions).

**The strategy fell short.** It lost 8.13% on the fixed holdout while buy-and-hold gained 11.14%.
It trailed the benchmark in three of five walk-forward windows. These results offer no consistent
evidence of an edge.

**The design also mattered.** Refit and restart once on the same dates and the two fold
returns compound to a 16.53% gain. [Compare the designs](#one-period-two-different-answers)
or [check which results reproduced across machines](#replication-across-machines).

## Check the published evidence or run a new study

Run from the repository root with Python 3.12 and Make. The reference run used CPython 3.12.13.
The CPU pipeline needs no credentials or model downloads.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
make verify
# Optional network run on the current rolling window
make full
```

`make verify` checks the command-line entry points, the separate scaffold generator and the
offline test suite. Run the additional broker smoke test with `python -m pytest -m slow`.
`make full` downloads AAPL once, trains, backtests and refits five times. It stops on missing
input. The synthetic demonstration runs separately with `python synthetic_backtest.py`.

## Results from December 30, 2026

Running `make full` requested January 4, 2025 through December 29, 2026 from Yahoo Finance.
The end date of December 30 was exclusive. Yahoo returned **3,450 hourly bars** from January 6, 2025
at 09:30 through December 29, 2026 at 15:30 New York time. The first 49 bars warm up the
indicators. Each timestamp marks the start of its bar.

![Strategy and benchmark returns and maximum drawdowns for all six windows](reports/2026-12-30/performance.svg)

All test timestamps below are in 2026, New York time. Drawdowns are positive loss magnitudes
from the previous equity peak. Returns cover each window and are not annualized.

| Window | First test bar | Last test bar | ROC AUC | Strategy | Buy & hold | Max DD | Buy & hold DD | Entries |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Holdout | Aug 10 13:30 | Dec 29 15:30 | 0.5587 | -8.13% | 11.14% | 17.10% | 9.11% | 165 |
| Fold 1 | Jan 07 13:30 | Mar 20 11:30 | 0.4695 | 7.07% | -5.04% | 9.33% | 10.96% | 70 |
| Fold 2 | Mar 20 12:30 | May 29 15:30 | 0.5608 | 4.35% | 24.02% | 8.62% | 5.12% | 68 |
| Fold 3 | Jun 01 09:30 | Aug 10 12:30 | 0.5355 | -14.13% | -0.79% | 17.85% | 12.24% | 80 |
| Fold 4 | Aug 10 13:30 | Oct 19 09:30 | 0.5322 | 8.75% | 10.59% | 5.57% | 5.30% | 80 |
| Fold 5 | Oct 19 10:30 | Dec 29 15:30 | 0.5280 | 7.15% | -0.09% | 9.22% | 9.05% | 80 |

Buy-and-hold makes no directional forecasts. A constant score ties every positive-negative pair
and gives **0.5000 AUC** in each of these two-class windows. The highest fold AUC, 0.5608,
coincided with a 19.67 percentage point shortfall against buy-and-hold.

The fixed holdout covers the same dates as folds 4 and 5 combined. It keeps its original model
and account throughout. Fold 5 retrains and starts with fresh cash. Count those dates only once
when interpreting the results. The worst fold lost 14.13%, with a 17.85% drawdown.

[Holdout CSV](reports/2026-12-30/holdout.csv) · [Fold CSV](reports/2026-12-30/walk_forward.csv) ·
[Full console output](reports/2026-12-30/run.txt)

## One period, two different answers

From August 10 at 13:30 to December 29 at 15:30, the answer depends on whether the account
runs continuously. Both designs use the original 5 basis points per side. Brackets show
conditional 95% intervals on the reference machine.

| Design over the same 681 bars | ROC AUC | Strategy return | Buy & hold | Strategy max DD |
|---|---:|---:|---:|---:|
| One fit, one account | 0.5587 [0.5061 to 0.6113] | -8.13% [-29.63% to 18.77%] | 11.14% | 17.10% |
| Folds 4 and 5, refit and restart | 0.5531 [0.4978 to 0.6114] | 16.53% [-10.40% to 53.67%] | 10.49% | 9.22% |

These are **two views of the same dates**. The first 340 forecasts are identical. Fold 4
must finish flat, so its equity diverges during the last three bars. It ends at $108,754.54
against $107,682.16 in the continuous account. During the remaining 341 bars the continuous
account loses 14.68% while the new fold gains 7.15%. The difference combines the boundary,
account reset, position sizing and refit. It does not isolate the value of retraining.

Compounding the two independent fold returns gives a 24.66 percentage point lead over the
fixed design (paired interval 3.60 to 57.66 points). Both strategy intervals include a loss.
The pooled fold AUC uses 675 resolved labels, versus 678 in the continuous window. AUC pools
scores from two models on potentially different scales. The passive account also closes and
reopens at the boundary. Never count the six table rows as independent trials.

**How uncertain are the estimates?** We resampled circular blocks of 21 observed bars, about
three trading sessions, to retain short-range dependence from overlapping labels. For each of
2,000 draws (seed 20261230), the accounts use the same sampled bar returns. AUC uses paired
scores and resolved labels. Each fold is sampled separately. For the difference between designs,
both paths use the same blocks within each of the two date ranges. Intervals are the 2.5th and
97.5th percentiles. They condition on the observed fits and fills. They omit training uncertainty,
alternative block lengths, provider revisions and platform variation.
[Intervals for every window and both accounts](reports/2026-12-30/sensitivity/intervals.csv)

### Does the entry bar matter?

At the original fee, delay both accounts by 0, 1, 2 or 3 observed bars at the beginning of
each window. Training cutoffs and forecasts stay fixed. The offset shortens the test period.

| Delay in bars | Fixed | Passive | Folds 4 and 5 | Passive with reset |
|---:|---:|---:|---:|---:|
| 0 | -8.13% | 11.14% | 16.53% | 10.49% |
| 1 | -7.43% | 10.99% | 16.94% | 10.61% |
| 2 | -6.37% | 10.79% | 19.21% | 10.40% |
| 3 | -6.01% | 11.34% | 20.30% | 10.54% |

[All four starts by fold](reports/2026-12-30/sensitivity/starts.csv)

## What commissions change

The five folds span January 7 to December 29. The last two also form the shorter comparison
above. The strategy made 378 entries across five separate accounts. Each row below reruns
the broker on the same forecasts for both accounts, with whole-share sizing. Chained returns
multiply the five growth factors. The broker starts each fold with fresh capital.

| Basis points per side | Fixed | Passive, fixed dates | All five folds | Passive, five folds |
|---:|---:|---:|---:|---:|
| 0 (gross) | 7.44% | 11.24% | 60.01% | 29.69% |
| 1 | 4.12% | 11.22% | 48.92% | 29.57% |
| 2 | 0.91% | 11.20% | 38.68% | 29.45% |
| 3 | -2.20% | 11.18% | 29.05% | 29.33% |
| **5 (original)** | **-8.13%** | **11.14%** | **11.79%** | **29.09%** |
| 10 | -21.45% | 11.04% | -21.89% | 28.49% |

The observed break-even range against passive investing across all five folds was
**2.97 to 2.98 basis points per side**. The gap went from +0.0464 to -0.0972 percentage
points. Discrete share counts make a precise linear crossing misleading. The fixed holdout
trailed even at zero commission. These are post-study diagnostics. No threshold, cost or model
was selected from the results. [All broker replays](reports/2026-12-30/sensitivity/costs.csv)

## How the split works

Each forecast uses only closes through the current bar. Features are trailing 10- and
30-bar moving averages, a 14-bar RSI from `ta` and a 50-bar rolling z-score using sample standard
deviation. The same columns feed both training and execution. The classifier uses 200 trees,
maximum depth 3 and random seed 42. The settings stayed fixed across all windows.

```text
                          Chronological bars after warm-up
                         0%         50%  60%  70%  80%  90% 100%
Fold 1                   [    fit     ][test]
Fold 2                   [      fit        ][test]
Fold 3                   [         fit          ][test]
Fold 4                   [           fit             ][test]
Fold 5                   [              fit               ][test]
Fixed holdout            [           fit             ][  test   ]
```

- Each fold refits on an expanding prefix. Earlier test bars enter later training sets only
  after their outcomes are observable. The five test windows never share a timestamp.
- Split before creating labels. The target is whether close at t+3 exceeds close at t. The last
  three feature rows on **each** side have no resolved target within that window and leave the
  classification sample. Historical prices carry into trailing indicators across the boundary.
- In the holdout, 2,717 training labels end by the August 10 bar stamped 12:30. Scoring starts
  at 13:30. Of 681 test bars, 678 have observable three-bar outcomes.
- When flat, a probability above 0.60 signals long and below 0.40 signals short. Market orders
  fill at the next open (t+1) and exit three bars later (t+4 open). Skip late entries that
  cannot close inside the window. The forecast uses close-to-close direction, while trading
  uses simulated open-to-open price changes. AUC alone says little about net profit.
- Both accounts start at $100,000 and target 95% of equity in whole shares using the signal
  close. Both pay 0.05% of traded value per side. The passive account buys at the second bar's
  open and sells at the final open. Drawdown uses bar-close account equity including fees.
  No positions carry between folds.

## Data quality and limits

The study uses Yahoo OHLC prices with `auto_adjust=False`. It excludes dividends, cash interest,
borrow costs, spreads, slippage, taxes and market impact. The download rejects reported stock
splits in the sample. The provider can revise historical data. These are historical simulations
for one selected stock, without a point-in-time data guarantee.

Seven of 497 sessions had fewer than seven observations. January 30 and February 2, 2026 had
only two and three respectively. Horizons count observed bars, including overnight gaps.
No missing bars were filled in. Ten bars reported zero volume. Three simulated executions fell
on those bars in folds 1, 3 and 4, including the one also seen in the holdout. They remain
flagged in the CSVs. The simulator assumes fills at quoted opens and does not establish liquidity.

## Replication across machines

The reference SHA-256 is
`d4b7fa5efcad469b0e228f39e35120fa0c61eabc78fef2d5221df54bcf281d09`.
A fresh dated download on macOS arm64 and an offline replay both matched the original holdout
and five-fold CSVs byte for byte. The [run manifest](reports/2026-12-30/run.json) records
the clean replay commit, package versions, parameters and table hashes. The historical
[v1.0.0 release](https://github.com/lionatzion/PursuitofAlpha/releases/tag/v1.0.0) remains unchanged.

Two GitHub-hosted Linux machines fetched the same input and matched the holdout exactly.
**The walk-forward report failed the exact comparison.** Both Linux platforms produced the
[same alternative CSV](reports/2026-12-30/linux-walk-forward.csv). AUC changed in folds
2, 3 and 5. Fold 3 returned -15.51% instead of -14.13%, and fold 5 returned 1.11% instead
of 7.15%. Five-fold growth was 3.80% versus 11.79% on macOS. Both lagged 29.09% passive
growth. In a local Linux arm64 container with networking off, the same saved input produced
identical feature arrays and different fitted tree splits compared with macOS arm64. The
first five trees of each fold had matching split structures. The exact numerical cause
remains unconfirmed. Cost and bootstrap diagnostics above describe the
macOS reference only. A separate request returned 3,431 bars and was excluded because the
fingerprint differed. These comparisons ran at the original study commit `3c75caf`.

[Linux x64 run](https://github.com/lionatzion/PursuitofAlpha/actions/runs/52893572774) ·
[Linux arm64 run](https://github.com/lionatzion/PursuitofAlpha/actions/runs/52894093649/job/163752965349) ·
[Different input](https://github.com/lionatzion/PursuitofAlpha/actions/runs/52893710895/job/163751686182)

### What readers can verify offline

`make check-results` rebuilds [results.csv](results.csv) from both dated reports in memory.
A second calculation uses [pair counts and account extrema](reports/2026-12-30/sensitivity/aggregates.csv).
AUC is (positive-negative wins + half the ties) / all positive-negative pairs. Each return
is ending equity / starting cash minus one. Maximum drawdown is one minus trough / prior peak
for the worst decline. The [dictionary](data_dictionary.csv) defines the 22 reader fields.
`make tables` rewrites only that reader table. CI checks its exact bytes, the independent
arithmetic and the estimator and broker on synthetic data. The seeded synthetic AUC is
0.528260 on macOS and 0.527125 on Linux. Each platform has its own regression value, with
the same 45 trades and $86,707.94 final equity. These checks cannot verify each
underlying forecast or fill without the private input.

The [Yahoo redistribution guidance](https://help.yahoo.com/kb/SLN2352.html) is why the raw
prices and potentially price-revealing account paths stay local. `make sensitivity` saves
probabilities, resolved labels and account values to `metrics/private_per_bar.csv` locally.
The final three observations of each window have blank labels. Keep this file private.

### Running with your own data access

`make full` requests a rolling 725-day window ending before today's New York session.
A dated download depends on Yahoo retaining the whole hourly window, usually about 730 days.
The December request approaches that limit around January 4, 2027. Even before expiry,
check the SHA-256. A different fingerprint means a different sample.

```bash
# Request the dated window only while the provider still serves it.
python -m pipelines.full_pipeline --end 2026-12-30
# Run after a completed full study, using its local snapshot.
make sensitivity
```

For offline replay, set `SNAPSHOT` to an existing CSV saved by the pipeline. Retain its
original file name, which carries the date and hash. No snapshot is included in the download.

```bash
python -m pipelines.full_pipeline --snapshot "$SNAPSHOT"
```

Outputs go to `metrics/`, including `run.json` and a fresh `results.csv`. They leave the
dated reference untouched. Git checkouts record the current revision and whether the tree
is dirty. Git archives expand `SOURCE_COMMIT`. A missing revision is reported as null.

## A separate experiment for new bars

In the fixed holdout, the 10-bar and 30-bar averages exceeded their respective training
maxima on 45.96% and 54.48% of bars. Trees cannot separate new highs along a feature
above its largest split. Applying the AAPL classifier to MSFT produced **zero** positive
classifications in 678 resolved cases (AUC 0.5165). GOOG scored 0.4947. These transfer
diagnostics do not establish why the classifier failed.

The [relative-price variant](pipelines/forward_v2.py) replaces the two level features with
close / trailing average minus one. It normalizes closes by the first observed close for
indicator arithmetic, retains RSI and z-score, and trades at original prices. Tests rescale
the synthetic prices by 0.01, 73 and 1,000 and require identical scores. Both models refit
on the original history through December 29. The code rejects evaluations on earlier dates.

The [December 30 check](reports/forward-v2/forward.csv) had **seven bars, four resolved labels,
one positive and one trade per model**. AUC was 0.6667 for both. The level model lost 1.02%,
the relative variant lost 0.50% and passive investing lost 0.77%. This is a small execution
check on already elapsed bars, far too small for a performance conclusion. The implementation
was [frozen](https://github.com/lionatzion/PursuitofAlpha/commit/62e49104d07a1ee7a56fed6d8cf40bc7c41820c1)
before this evaluation. With the original private snapshot and current Yahoo access, run
`python -m pipelines.forward_v2 --snapshot "$SNAPSHOT" --end 2026-12-31`.

## Starting on Kaggle

Attach the [Kaggle dataset](https://www.kaggle.com/datasets/ryanscarborough/pursuit-of-alpha-ai-trading-framework)
and inspect the six rows without a network request. This notebook cell copies the project
from the read-only input mount to a fresh directory under `/kaggle/working`. It preserves
existing work and selects the project by its files, independent of Kaggle's mount name.

```python
from pathlib import Path
import os, shutil, tempfile
import pandas as pd

roots = [p.parent for p in Path("/kaggle/input").rglob("results.csv")
         if (p.parent / "pipelines/full_pipeline.py").is_file()
         and (p.parent / "CITATION.cff").is_file()]
if len(roots) != 1:
    raise ValueError("Attach exactly one Pursuit of Alpha dataset.")
dest = Path(tempfile.mkdtemp(dir="/kaggle/working")) / "study"
os.chdir(shutil.copytree(roots[0], dest))
print(pd.read_csv("results.csv")[["window", "auc", "strategy_return", "buy_hold_return"]])
```

`BacktestAlpha.ipynb` reads the local evidence. `backtesting_workflow_py.ipynb` runs a
synthetic study with the project dependencies. Open them from the copied root. Training on new
Yahoo data needs internet access and the pinned environment. The dataset is refreshed
manually after a tagged release. The Git export excludes historical material in `archive/`,
along with all untracked files. The source repository retains the labelled archive.

## Commands and citation

| Command | Purpose |
|---|---|
| `make train` | Save the model, snapshot identity and cutoff to `models/gradient_boost_model.joblib`. |
| `make backtest` | Evaluate its saved holdout. |
| `make walk-forward` | Refit all five folds on that snapshot. |
| `make evaluate` | Save classification diagnostics. Add other symbols with `python -m pipelines.evaluate_model --also MSFT GOOG`. |
| `make scaffold SCAFFOLD_ROOT=/path/to/empty-directory` | Generate a separate example project with placeholder pipelines. |

`python main.py` runs the full study. Load only trusted local models. The measured pipeline
uses no sentiment signals, reinforcement learning, autonomous agents or live orders.

Use [CITATION.cff](CITATION.cff) for the software. Cite the release, study dates, input
fingerprint and platform with any result. The [Apache License 2.0](LICENSE) covers the
software. This is a research and teaching project.
