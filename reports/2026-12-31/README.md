# Why identical inputs produced different forecasts

We replayed the [previous release](https://github.com/lionatzion/PursuitofAlpha/releases/tag/v1.1.0)
on macOS arm64 and a Linux arm64 container. Each fold had identical labels and identical
feature values at the float32 precision used by the tree builder. We compared all 200
boosting stages per fold. Tree numbers start at one.

| Fold | First differing gradient | First differing split | Different split rules | Largest forecast gap | Changed signal categories |
|---|---:|---:|---:|---:|---:|
| 1 | 17 | 13 | 12 | 1.12 × 10⁻¹⁶ or less | 0 |
| 2 | 10 | 60 | 8 | 0.00589 | 0 |
| 3 | 11 | 82 | 7 | 0.06487 | 5 |
| 4 | 23 | 106 | 2 | 2.23 × 10⁻¹⁶ or less | 0 |
| 5 | 4 | 36 | 7 | 0.07321 | 10 |

A signal category is long, short or neutral before position and timing checks. The last
column counts bars, including those where the account already held a position.

## Two separate effects

1. At each first gradient difference, evaluating the [binomial loss gradient](https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/_loss/_loss.pyx.tp#L694-L732)
   with the local exponential function reproduced the last-bit discrepancy.
2. Fold 1 already chose a different split at tree 13, before any gradient difference.
   We also supplied both tree builders with the same recorded gradients, features, unit
   weights and random state sequence. Tree 13 in fold 1 and tree 82 in fold 3 still
   differed. The specific compiler operation behind the tie choice remains unresolved.

All 36 differing rules assigned exactly the same training rows to the two children, allowing
for a swap of left and right. This gives the same mathematical split gain. The difference
matters on a new bar when the features disagree.

```text
                            Fold 3, tree 82
                           140 training rows
                     /                         \
           30-bar average                  10-bar average
             35  |  105                      35  |  105
                     \                         /
                      identical training groups
                                  |
               first feature in the original order
                         10-bar average
```

## How version 1.2.0 handles a tie

We [fixed the rule](https://github.com/lionatzion/PursuitofAlpha/commit/881a6918c98322b1e3fd9be09dd33bf43cdccc30)
before running the corrected AAPL comparison. The native classifier fits as before.
For each node, the code looks for an earlier column in the original feature order that
separates the same child memberships, in either orientation. The float32 gap check follows
the pinned [dense splitter](https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/tree/_partitioner.pyx).
The threshold is the midpoint between adjacent groups. Only exact partitions qualify.
Reversing the children keeps each subtree with its original rows. The code verifies
every original training leaf ID and leaves all leaf values intact.

This applies to every eligible tie, including those that both systems resolved the same way.
It changes predictions for some unseen rows. Using a convention that favors either set
of historical returns risks selecting the rule on the test sample. We kept the original
feature order, model parameters, execution, sizing, fees, folds and benchmark.

## Verification boundary

The [comparison](portability.json) covers seven exact CSVs and 2,382 window observations
on the original 3,450-bar input. The 681 holdout bars overlap the five folds. The local
comparisons cover native macOS, Linux arm64 and emulated Linux x86-64. Two hosted
machines independently downloaded the reference input and recomputed the seven hashes.
The [console log](run.txt) contains the full pipeline and sensitivity output.
The [main manifest](run.json) and [sensitivity manifest](sensitivity/run.json) identify
the clean source revision that generated the numbers. They predate the documentation
and verification commit that packages this evidence.

A future sample can produce genuinely different training partitions or probabilities
straddling a decision threshold. This procedure does not normalize those cases. With
the original local snapshot, run `make replay SNAPSHOT="$SNAPSHOT"` from the repository
root. The check fails on a changed input hash, model configuration, trading settings,
feature order, split policy or report bytes. See [the previous reports](../2026-12-30/)
for the unmodified historical results.
