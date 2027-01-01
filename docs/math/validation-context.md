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

## Pair scoring with resident contexts

After both caches are built, score each validation pair in its original
position. For context z, mixed item vector v and biases b, compute

    ((mean + b_u) + b_i) + sum_d z[u,d] v[i,d].

The previous NumPy path gathers two blocks of rows, multiplies in
place, then reduces each row. At rank 96 each 20M validation pass
materializes 2 × 2,000,026 × 96 × 8 bytes of gathered values in total,
about 3.07 GB of writes across many small blocks. This is neither peak
memory nor measured DRAM traffic. A paired implementation can read both
tables directly with constant extra space per score.

For the study ranks keep eight independent sums over dimensions with
the same residue modulo eight. Combine adjacent lanes, then adjacent
pairs, then both halves. For ranks above 128 first split at the largest
multiple of eight at or below half the rank, reduce each segment by
this rule and add the two results. The segments and lanes partition
the coordinates, so each product occurs once. Preserve double precision,
separate products and additions and the order of the bias terms. Limit
this path to positive multiples of eight through 256. Other ranks keep
the reference. This tree is chosen to reproduce the contiguous NumPy
reduction used in this environment. The algebra alone cannot prove
byte equality on every build.

Before adoption compare all supported ranks to the NumPy reference
byte for byte with both bias precisions, repeated pairs, cancellation
and empty inputs. Reject malformed indices and inconsistent shapes.
Verify fitted trajectories, reloads and the grouped 100K seed-1 runs
against revision `c1c8c65`. Repeat the 1M and 20M protocol above with
both caches and paired IDs resident. Include result allocation and
native bounds checks. Exclude clipping, input preparation and hashing.
Require the same raw validation hashes as `6adbf03` and the same
paired timing thresholds for both releases.

### Paired scoring measurements

Run `python -m scripts.benchmark_blocks --scoring ml20m` or substitute
`ml1m`. At `d75553d` on U300 CPU 1, each release had two warmup and
ten measured pairs. See the [complete timings](../scoring-timings.csv).
The table uses the same units and paired intervals as above.

| Release | NumPy wall / CPU | Native wall / CPU | Native / NumPy | Load range | Peak MiB |
|---|---:|---:|---:|---:|---:|
| 1M | 45.46 / 42.58 | 25.94 / 25.53 | 0.5553 [0.5310, 0.6122] | 12.46–12.46 | 290.96 |
| 20M | 1335.84 / 1206.09 | 998.13 / 920.17 | 0.7169 [0.6682, 0.7784] | 12.51–13.16 | 1057.95 |

All runs completed and both timing gates passed. On each release
both kernels reproduced the previous raw score hash on every call.
Peak memory covers the two kernels and the prepared data together.
These measurements exclude cold cache construction and model fitting.
They cannot be added to the earlier paired medians to infer an
end-to-end speedup.

The integrated scorer at `ba3a196` reproduced all 14 SVD++ and 18 CB
validation RMSEs and the [two previous hashes](learning-rate.md) on
100K. Fitted and reloaded models matched the reference for both orders,
including fallback ranks. The full suite passed 316 checks with three
historical artifact checks skipped.

## Parallel cold prediction

At a fixed model state, user u's context reads only immutable factors
and history entries and writes only output row u. Each rating prediction
likewise reads immutable caches and writes one scalar at its original
position. For N rows and P workers use contiguous ranges with boundaries
j floor(N/P) + min(j, N mod P), j = 0,…,P. The first boundary is zero,
the last N and consecutive lengths differ by at most one. These disjoint
ranges cover the whole output. Keep both history reductions and the
dot-product tree entirely within the worker responsible for each row.
Join all workers before exposing a cache or predictions. Scratch space
for context reductions becomes O(Pk). Training updates and RMSE reduction
remain serial. Concurrent mutation of a model or its arrays is unsupported.

Use one worker by default. Compare one and two workers for the full
cold raw prediction call on 1M and 20M, using the rank-96 initialization,
assignments and splits above. Use the same two separate physical cores
on the U300 for both arms, with single-thread numerical libraries.
Only the number of native workers changes. Clear both model caches
before each call and preselect the validation IDs. Include ID checks,
allocation, thread launch and join, all context and item mixing work and
pair scoring. Exclude clipping, hashing, errors and SGD. Report wall
and process CPU times separately. Apply the same timing rule per release.

Require identical contexts, mixed item vectors and raw scores for
every pair, including the hashes recorded before the native changes.
Check repeated and empty inputs, uneven work, invalid IDs on a worker,
float32 and float64 parameters, and both orders during fitted validation.
A timing improvement here concerns prediction only. Do not mix these
measurements into the single-core model comparison.

### Two-core measurements

Revision `bd9ca72`, U300 logical CPUs 2 and 3, different physical
cores with the same reported maximum frequency. Both arms inherited
that CPU set. The scheduler could move a worker between those cores.
Use `taskset -c 2,3 python -m scripts.benchmark_blocks --parallel ml20m`
or substitute `ml1m` on this host. The number of allowed CPUs sets the
parallel arm's worker count. Include the calling thread in that count.

[Paired log](../parallel-timings.csv), two warmup and ten measured
pairs per release. Each time column gives median wall / process CPU
milliseconds. Ratios are within-pair wall time ratios, summarized by
median and paired 95% bootstrap interval. Peak RSS covers both arms.

| Release | One worker | Two workers | Two / one | Load range | Peak MiB |
|---|---:|---:|---:|---:|---:|
| 1M | 153.29 / 135.91 | 143.44 / 131.60 | 0.8997 [0.7594, 1.0574] | 14.89–14.89 | 290.39 |
| 20M | 3323.43 / 3101.03 | 2235.17 / 2764.63 | 0.6581 [0.5733, 0.7448] | 15.85–18.25 | 1057.99 |

All calls completed. Both arms reproduced all three hashes from
`6adbf03` on every call. Only 20M met the speed criterion. The median
of process CPU divided by wall time in the two-worker arm was 0.89 on
1M and 1.32 on 20M. This measures CPU occupancy over the whole call,
including serial stages and scheduling delays. It does not imply
both cores were continuously available. The smaller workload showed
no reliable improvement under shared load.

Set `inference_threads=2` on the recommender when the allocation
permits it. This runtime option controls native context construction
and native pair scoring. It defaults to one, including after loading
a saved predictor. NumPy fallbacks remain unchanged. Allow for other
library and service threads when setting an external resource cap.

For the grouped 100K check, set the runtime option to two on the
seed-1 reference models before fitting with validation. All 14 SVD++
and 18 CB validation RMSEs and the two final prediction hashes matched
the original one-worker trajectories at `ba3a196`. Both SGD orders
also passed the fitted and reload fixtures. The study keeps one worker
for its primary comparisons.

## Reloading saved predictors

A saved SVD++ or CB-SVD++ predictor stores the parameters, cluster
assignments, rating scale, mean and distinct item histories. On reload
the history of each user must be strictly increasing. This invariant
ensures each item contributes at most once to the implicit sum and its
normalizer. Test an equivalent check on the flat array before rebuilding
cluster counts. Keep the existing file format and every other check.

For offsets p with p[0] = 0 and p[U] = H, position j in 1,…,H−1
is inside a history exactly when j is absent from the offsets. Compare
item[j] ≤ item[j−1] at each such position. Mask all row starts, including
repeated offsets for empty users. Two sentinel positions at 0 and H
avoid special cases for empty leading and trailing rows. The resulting
test fails exactly when at least one original row test fails. It uses
H+1 temporary booleans. Release this buffer before building cluster
histories. Check against the original loop on all partitions of short
item strings, plus corrupted archives and round trips at both dtypes.

Use the ten existing 1M rank-96 predictors from the previous comparison,
seeds 11, 23, 37, 53 and 71 for each method. Read only the saved model
and its manifest. Check the original training and validation row
identities. For every predictor require identical configuration, scale,
mean, cluster assignments, parameters, histories, derived counts and
norms, and raw and clipped validation predictions. Require a second
save and reload to preserve predictions. Never read old test residuals.

Benchmark the complete load call on the two seed-11 files. Compare
against the original loader with the same native binary and warmed
filesystem cache, one pinned CPU, two warmup pairs and ten measured
pairs in balanced order. Apply the study's paired speed rule separately
per method. Report file bytes, serialization time to a temporary file,
load time, first prediction with empty model caches and repeated
prediction on the same resident validation IDs. Exclude hashing and
checks from timings. Writes close the archive without a durability
flush. These measurements do not represent cold disk latency.

### Reload results

On the U300, CPU 1, the [unit tests](../../tests/unit/test_cb_math.py)
covered 3,478 combinations of zero to four items from a three-ID
alphabet partitioned into four rows. Each result matched testing the
individual rows against their sorted sets. The archive tests also
rejected an in-row duplicate and a reversal.

At `e800aa5` all ten stored 1M models matched the `89a23c7` loader on
every checked array and all 100,020 validation predictions per model.
The second round trip matched as well. The original snapshots predate
the order and decay configuration fields. Resaving with their defaults
added 168 bytes per archive without changing the model.

The [five-seed measurements](../reload-inference.csv) give the following
medians. Prediction uses raw scores. Both calls include ID validation
and allocate their outputs. The first call builds both factor caches.
Rates are millions of predictions per second.

| Model | Saved bytes | Save ms | First ms | Repeat ms | First rate | Repeat rate |
|---|---:|---:|---:|---:|---:|---:|
| SVD++ | 8,499,354 | 26.23 | 108.15 | 35.51 | 0.925 | 2.817 |
| CB-SVD++ | 8,621,094 | 37.18 | 131.03 | 55.31 | 0.763 | 1.808 |

### Transfer to longer histories

Repeat the load comparison on the existing initial CB snapshot from
the [earlier scaling run](../classic-performance.md) on MovieLens 20M
split 1103. It has trained cluster assignments and zero CB epochs.
Require the recorded dimensions and history visit totals. Compare
parameters, histories and derived arrays byte for byte after every load.
Outside timing, check unclipped and clipped scores for the first history
item of every user and a warm repeat. Use the same binary, single CPU,
pair schedule and acceptance criteria as on 1M. This measures reload
at a larger size without a new fit or access to held-out ratings.

The 20M archive, checked at `34ccc62`, had 16,001,063 distinct
history items across 138,493 users. The two visit totals matched
the original run. All 138,493 paired queries gave byte-identical
predictions. The archive SHA-256 before and after the benchmark was
`c3393ede4e72bc564d0ab7f990cb5aa8405948d7b0e4abdaa0e8cd47256aa59c`.

For the [paired reload measurements](../reload-timings.csv), times
are median wall / CPU milliseconds. Ratios are medians of paired
wall ratios with 95% bootstrap intervals. The OS cache was left
intact between loads. The laptop had substantial concurrent
load. Use the paired observations for the loader comparison only.

| Archive | Bytes | Previous ms | Current ms | Current / previous | Load range |
|---|---:|---:|---:|---:|---:|
| 1M SVD++ | 8,499,186 | 81.81 / 74.72 | 26.74 / 25.66 | 0.3384 [0.2660, 0.3827] | 16.69–16.75 |
| 1M CB | 8,620,926 | 80.33 / 75.15 | 34.80 / 31.48 | 0.4281 [0.3892, 0.4466] | 16.55–17.15 |
| 20M CB initial | 140,283,086 | 1971.15 / 1775.56 | 837.76 / 696.13 | 0.4272 [0.3596, 0.4834] | 17.61–18.84 |

All three checks passed the timing threshold with no failed pairs.
The paired median reductions were 66.2%, 57.2% and 57.3%.
The extra temporary mask on 20M occupied 16,001,064 bytes.
Training and the prediction kernel are unchanged.

To reproduce the comparison, use
`git show 89a23c7:src/recsys_lab/models/cb_svdpp.py` to create
`baseline.py` on a temporary import path. With the same native build
in both arms, set `path` to the archive and run the following in a
pinned process. Verify predictions separately on resident IDs as
above. The archive checks and hashing are outside the timed load.

```python
from dataclasses import fields
from baseline import CBSVDppRecommender as Previous
from recsys_lab.models.cb_svdpp import CBSVDppRecommender as Current
from scripts.benchmark_blocks import paired
from scripts.classic_study import fingerprint

def checksum(_, model):
    arrays = [model.user_clusters, model.item_clusters]
    arrays.extend(getattr(model, k) for k in model._shapes())
    for table in (model.user_histories, model.user_cluster_histories):
        arrays.extend(getattr(table, f.name) for f in fields(table))
    return [fingerprint(a) for a in arrays]

result = paired({"previous": Previous.load, "current": Current.load},
                lambda: (path,), checksum)
assert result["hashes"]["previous"] == result["hashes"]["current"]
```
