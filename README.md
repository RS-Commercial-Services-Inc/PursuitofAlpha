# Pursuit of Alpha

Can four price indicators predict the direction of AAPL over the next three hourly bars? This
Python study tests a gradient boosting classifier against a passive investment in the same stock.
It separates a ranking question (ROC AUC) from a trading question (return after commissions).

**The strategy trailed buy-and-hold in four of five windows.** At the original commission
of 5 basis points per side, the five returns compound to **-4.81%** against **+29.09%** for
buy-and-hold. The fixed holdout gained **3.33%** against **11.14%**. This study offers
no consistent evidence of a trading edge.

[Version 1.2.0](#replication-across-machines) resolves a difference between macOS and Linux.
Identical training partitions can lead to different forecasts on new bars. The correction
changes some forecasts, preserves the original trading rules and keeps the
[v1.1.0 results](reports/2026-12-30/) available for comparison.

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

## Results from the December 31, 2026 replay

Run `make replay SNAPSHOT="$SNAPSHOT"` on the frozen December 30 input. The original
`make full` request covered January 4, 2025 through December 29, 2026 from Yahoo Finance.
The end date of December 30 was exclusive. Yahoo returned **3,450 hourly bars** from January 6, 2025
at 09:30 through December 29, 2026 at 15:30 New York time. The first 49 bars warm up the
indicators. Each timestamp marks the start of its bar.

![Strategy and benchmark returns and maximum drawdowns for all six windows](reports/2026-12-31/performance.svg)

All test timestamps below are in 2026, New York time. Drawdowns are positive loss magnitudes
from the previous equity peak. Returns cover each window and are not annualized.

| Window | First test bar | Last test bar | ROC AUC | Strategy | Buy & hold | Max DD | Buy & hold DD | Entries |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Holdout | Aug 10 13:30 | Dec 29 15:30 | 0.5557 | 3.33% | 11.14% | 7.75% | 9.11% | 166 |
| Fold 1 | Jan 07 13:30 | Mar 20 11:30 | 0.4622 | 4.71% | -5.04% | 9.33% | 10.96% | 70 |
| Fold 2 | Mar 20 12:30 | May 29 15:30 | 0.5625 | 4.35% | 24.02% | 8.62% | 5.12% | 68 |
| Fold 3 | Jun 01 09:30 | Aug 10 12:30 | 0.5293 | -11.34% | -0.79% | 20.43% | 12.24% | 80 |
| Fold 4 | Aug 10 13:30 | Oct 19 09:30 | 0.5295 | 7.23% | 10.59% | 5.88% | 5.30% | 81 |
| Fold 5 | Oct 19 10:30 | Dec 29 15:30 | 0.5307 | -8.37% | -0.09% | 10.95% | 9.05% | 81 |

Buy-and-hold makes no directional forecasts. A constant score ties every positive-negative pair
and gives **0.5000 AUC** in each of these two-class windows. The highest fold AUC, 0.5625,
coincided with a 19.67 percentage point shortfall against buy-and-hold.

The five folds cover 1,701 distinct bars. Their pooled AUC is 0.5256 and their chained
strategy drawdown is 23.87%. Fold 3 alone lost 11.34% with a drawdown of 20.43%.
The fixed holdout overlaps the last two folds. Count those dates only once.

[Holdout CSV](reports/2026-12-31/holdout.csv) · [Fold CSV](reports/2026-12-31/walk_forward.csv) ·
[Full console output](reports/2026-12-31/run.txt)

## One period, two different answers

From August 10 at 13:30 to December 29 at 15:30, the two designs produce opposite signs.
Both use the original 5 basis points per side. Brackets show conditional 95% intervals.

| Design over the same 681 bars | ROC AUC | Strategy return | Buy & hold | Strategy max DD |
|---|---:|---:|---:|---:|
| One fit, one account | 0.5557 [0.5036 to 0.6086] | 3.33% [-16.87% to 29.01%] | 11.14% | 7.75% |
| Folds 4 and 5, refit and restart | 0.5528 [0.4975 to 0.6109] | -1.75% [-20.86% to 23.09%] | 10.49% | 12.71% |

The first 340 forecasts agree. Fold 4 must finish flat. Fold 5 retrains and starts with
fresh cash. The refit design trails by 5.07 percentage points (paired interval -18.51 to
7.56 points). The difference combines position sizing, closing and reopening the accounts,
and refitting. Both return intervals include a loss. The pooled AUC spans two models and
675 resolved labels, compared with 678 for the continuous window.

**How uncertain are the estimates?** We resampled circular blocks of 21 observed bars, about
three trading sessions, to retain short-range dependence from overlapping labels. For each of
2,000 draws (seed 20261230), the accounts use the same sampled bar returns. AUC uses paired
scores and resolved labels. Each fold is sampled separately. For the difference between designs,
both paths use the same blocks within each of the two date ranges. Intervals are the 2.5th and
97.5th percentiles. They condition on the observed fits and fills. They omit training uncertainty,
alternative block lengths, provider revisions and platform variation.
[Intervals for every window and both accounts](reports/2026-12-31/sensitivity/intervals.csv)

### Does the entry bar matter?

At the original fee, delay both accounts by 0, 1, 2 or 3 observed bars at the beginning of
each window. Training cutoffs and forecasts stay fixed. The offset shortens the test period.

| Delay in bars | Fixed | Passive | Folds 4 and 5 | Passive with reset |
|---:|---:|---:|---:|---:|
| 0 | 3.33% | 11.14% | -1.75% | 10.49% |
| 1 | 4.14% | 10.99% | -0.18% | 10.61% |
| 2 | 5.34% | 10.79% | 7.20% | 10.40% |
| 3 | 5.75% | 11.34% | -0.98% | 10.54% |

[All four starts by fold](reports/2026-12-31/sensitivity/starts.csv)

## What commissions change

The five folds span January 7 to December 29. The last two also form the shorter comparison
above. The strategy made 380 entries across five separate accounts. Each row below reruns
the broker on the same forecasts for both accounts, with whole-share sizing. Chained returns
multiply the five growth factors. The broker starts each fold with fresh capital.

| Basis points per side | Fixed | Passive, fixed dates | All five folds | Passive, five folds |
|---:|---:|---:|---:|---:|
| 0 (gross) | 20.98% | 11.24% | 36.47% | 29.69% |
| 1 | 17.24% | 11.22% | 26.98% | 29.57% |
| 2 | 13.61% | 11.20% | 18.16% | 29.45% |
| 3 | 10.08% | 11.18% | 9.91% | 29.33% |
| **5 (original)** | **3.33%** | **11.14%** | **-4.81%** | **29.09%** |
| 10 | -11.71% | 11.04% | -33.63% | 28.49% |

The observed break-even range against buy-and-hold across the five folds was
**0.71 to 0.72 basis points per side**. The gap moved from +0.0477 to -0.0407 percentage
points. Discrete share counts make a precise linear crossing misleading. Both designs
beat the benchmark at zero commission and trail it at the original fee. These diagnostics
were computed after the study. We kept the original fee, model settings and thresholds.
[All broker replays](reports/2026-12-31/sensitivity/costs.csv)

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
The December 31 [run manifest](reports/2026-12-31/run.json) records the packages, original
parameters and [study commit](https://github.com/lionatzion/PursuitofAlpha/commit/881a6918c98322b1e3fd9be09dd33bf43cdccc30).
The same dated input produced the following returns.

| Implementation | Fixed holdout | Chained five folds | Passive, five folds |
|---|---:|---:|---:|
| v1.1.0, [macOS](reports/2026-12-30/results.csv) | -8.13% | 11.79% | 29.09% |
| v1.1.0, [Linux](reports/2026-12-30/linux-walk-forward.csv) | -8.13% | 3.80% | 29.09% |
| v1.2.0, macOS and Linux | 3.33% | -4.81% | 29.09% |

**Why did the returns change?** In fold 3, tree 82, a split on the 10-bar average
and a split on the 30-bar average separated the same 140 training rows into groups of
35 and 105. Later prices can put those averages on opposite sides of their thresholds.
The earlier implementation left that choice to a platform-dependent numerical tie.

After fitting, [the tie rule](modules/split_ties.py) chooses the first feature in the
existing input order that produces exactly the same two groups at a node. It checks
every training row still reaches its original leaf in every tree. It never sees test
bars or returns. This rule also resolves ties where both platforms happened to agree,
which explains the change in the holdout. No forecast rounding, parameter search or
change to trade execution was involved. See the [diagnosis](reports/2026-12-31/README.md).

**What matched?** Independent downloads on [hosted macOS](https://github.com/lionatzion/PursuitofAlpha/actions/runs/52906753060/job/163795061261)
and [hosted Linux](https://github.com/lionatzion/PursuitofAlpha/actions/runs/52906753060/job/163795059456)
matched the original input and all seven output CSVs byte for byte. A
[previous request](https://github.com/lionatzion/PursuitofAlpha/actions/runs/52906753060/job/163794284724)
returned only 3,431 bars and failed the fingerprint check. Three local replays agreed
on every signal and account value. Individual probabilities differed by at most
2.221 × 10⁻¹⁶. Binary models, machine metadata and raw probabilities can differ.
This is a result for the checked sample and pinned libraries. Other datasets can
produce different training partitions, which the rule deliberately leaves alone.
[Platform comparisons and hashes](reports/2026-12-31/portability.json)

### What readers can verify offline

`make check-results` rebuilds [results.csv](results.csv) from both dated reports in memory.
A second calculation uses [pair counts and account extrema](reports/2026-12-31/sensitivity/aggregates.csv).
AUC is (positive-negative wins + half the ties) / all positive-negative pairs. Each return
is ending equity / starting cash minus one. Maximum drawdown is one minus trough / prior peak
for the worst decline. The [dictionary](data_dictionary.csv) defines the 22 reader fields.
`make tables` rewrites only that reader table. CI checks its exact bytes, the independent
arithmetic and the estimator and broker on synthetic data. On macOS and Linux, CI requires
identical hashes for three CSVs from a public synthetic price series. A second
fixture checks AUC 0.519521, 46 trades and $90,313.81 final equity. Checking every
AAPL forecast and fill still requires the original input.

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
# Verify all seven reports against the published reference.
make check-replay
```

For offline replay, set `SNAPSHOT` to an existing CSV saved by the pipeline. Retain its
original file name, which carries the date and hash. No snapshot is included in the download.

```bash
make replay SNAPSHOT="$SNAPSHOT"
```

Refit any models saved before v1.2.0. The pipeline rejects them to avoid mixing split rules.
Outputs go to `metrics/`, including `run.json` and a fresh `results.csv`. They leave the
dated reference untouched. Git checkouts record the current revision and whether the tree
is dirty. Git archives expand `SOURCE_COMMIT`. A missing revision is reported as null.

## Separate historical experiment

The [v1.1.0 relative-price experiment](reports/forward-v2/forward.csv) compared the
original level features with price relative to its moving averages on December 30.
It covered only seven bars and four resolved labels. Its results predate the tie
correction. They are excluded from the v1.2.0 study. The [experimental code](pipelines/forward_v2.py)
rejects evaluation dates through December 29, 2026.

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
along with all untracked files. The Kaggle import includes the labelled archive. Its Data Card identifies the Git commit.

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
