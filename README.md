# Pursuit of Alpha

Can four price indicators predict the direction of AAPL over the next three hourly bars? This
Python study tests a gradient boosting classifier against a passive investment in the same stock.
It separates a ranking question (ROC AUC) from a trading question (return after commissions).

**The strategy fell short.** It lost 8.13% on the fixed holdout while buy-and-hold gained 11.14%.
It trailed the benchmark in three of five walk-forward windows. These results offer no consistent
evidence of an edge.

## Reproduce the study

Run from the repository root with Python 3.12 and Make. The reference run used CPython 3.12.13.
The CPU pipeline needs no credentials or model downloads.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
make verify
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

## Replay and individual commands

The rolling request ends before today's New York session. A dated request works only while
Yahoo retains the full hourly window. Preserve the printed CSV privately for exact replay.
The CSV file name includes its SHA-256 digest, checked before use.

```bash
# Dated network request, subject to Yahoo retention and revisions
python -m pipelines.full_pipeline --end 2026-12-30

# Offline replay of the saved reference input
python -m pipelines.full_pipeline --snapshot data/snapshots/AAPL-1h-2026-12-30-d4b7fa5efcad469b0e228f39e35120fa0c61eabc78fef2d5221df54bcf281d09.csv
```

The repository records summary metrics and the input fingerprint. Raw prices and trained models
stay local. A fresh download with a different fingerprint is a different sample.

| Command | Purpose |
|---|---|
| `make train` | Download one sample and save the model, snapshot identity and cutoff to `models/gradient_boost_model.joblib`. |
| `make backtest` | Run that model on its saved holdout and write `metrics/holdout.csv`. |
| `make walk-forward` | Refit all five folds on that snapshot and write `metrics/walk_forward.csv`. |
| `make evaluate` | Save holdout classification diagnostics to `metrics/evaluation_metrics.csv`. |
| `make scaffold SCAFFOLD_ROOT=/path/to/empty-directory` | Generate a separate example project with placeholder pipelines. |

`python main.py` is equivalent to `make full`. Use only trusted local model files.
The active implementation lives in `modules/` and `pipelines/`. The optional sentiment helper
uses separate dependencies in `requirements-sentiment.txt` and supplies no features to this
model. The real-time loop is a placeholder. Legacy Colab exports under `notebooks/legacy/`,
exploratory notebooks and the example YAML configuration are outside the measured pipeline.

## Citation

See [CITATION.cff](CITATION.cff). Include the specific Git commit, input fingerprint and study
dates when citing an experiment. This software is for research and education.
