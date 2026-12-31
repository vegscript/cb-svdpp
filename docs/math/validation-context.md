# Building the user context for validation

Before scoring, assemble a double-precision vector for each user.
For user u let x be the assigned user cluster, H the sorted distinct
training items, G the represented item clusters, m their multiplicities,
n the stored history normalizer and b = 1 − α. Compute in this order

    z = b p_u + α pC_x
    z += (n b) Σ_{j in H} y_j
    z += (n α) Σ_{g in G} m_g yC_g.

Partitioning the history by item cluster proves the second sum equals
the sum of one cluster vector per distinct history item. Empty histories
contribute zero. Widen every coordinate before arithmetic, accumulate
each sum in its existing row order and keep the two additions separate.
This requires O(k) temporary doubles for rank k beyond the output.
For rank one retain the NumPy reference because contiguous reductions
may use a different summation tree.

## Measurement contract

Use the 1M and 20M training splits (1103 and 2909) and the real training
histories. Isolate cache construction from fitting. Initialize rank 96
float32 factors with seed 1 and standard deviation 0.018, α = 0.08,
user and item IDs modulo 64 and 128 respectively. No induction or
training. The assignments are a reproducible workload only. Neither
the predictions nor their errors estimate a fitted model's quality.

A preliminary U300 observation on revision `6adbf03` spent 13.70 s
building user contexts, 0.12 s mixing item vectors and 1.19 s scoring
2,000,026 validation rows on 20M. On 1M those stages took 0.54, 0.004
and 0.064 s. Test the first stage against the existing NumPy code with
the [paired timing rule](../scaling-study.md). Include allocation.
Require identical context and raw validation score hashes on each
release, and byte-identical fixture results across precisions,
endpoint weights, long histories and ranks with vector tails. Verify
the training trajectory independently before adopting the change.

## Paired observations

Revision `e74bc04`, U300 CPU 1, two warmup and ten measured pairs per
release. Run `python -m scripts.benchmark_blocks --contexts ml20m` or
substitute `ml1m`. The [pair log](../context-timings.csv) includes
warmups and order. Times below are separate medians in milliseconds.
The ratio is the median of within-pair wall time ratios, with a paired
95% bootstrap interval.

| Release | NumPy wall / CPU | Native wall / CPU | Native / NumPy | Load range | Peak MiB |
|---|---:|---:|---:|---:|---:|
| 1M | 672.91 / 573.02 | 49.45 / 44.12 | 0.0683 [0.0630, 0.0756] | 19.41–19.88 | 288.46 |
| 20M | 15444.42 / 12656.01 | 2079.45 / 1578.70 | 0.1271 [0.1065, 0.1367] | 17.55–20.17 | 1058.19 |

All pairs completed. Within each release every context matched byte for
byte. Context and raw prediction hashes matched the prior implementation
at `6adbf03` for 100,020 and 2,000,026 validation rows respectively.
Both isolated kernels pass the timing rule. Peak RSS covers the whole
process including both implementations. Load was high. These intervals
describe variation within one session and exclude variation across hosts.
The experiment measures neither fitting time nor quality.
