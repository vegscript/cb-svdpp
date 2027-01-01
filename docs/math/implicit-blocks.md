# Deferred implicit updates within a user block

This is an experimental evaluation of the [same per-rating update](update_rules.md#5-cb_svdpp).
Fix the order first. A block is a maximal consecutive run of ratings by
one user. Its history and cluster assignments are fixed during the run.
No other user's update can observe the implicit tables before we flush them.

## Recurrence

Treat each implicit table separately. For individual items let the mixing
weight be b = 1 − α and each multiplicity m_j = 1. For clusters use b = α
and m_j equal to the number of distinct history items in cluster j.
Visit only represented rows. Let n be the original inverse square root
history normalizer, η the step size and λ the table's own penalty.
At rating t define

    d = 1 − ηλ
    v_t = η e_t n b q_mix,t
    Y_j(t+1) = d Y_j(t) + m_j v_t.

The error and mixed item vector use the pre-update state. Define
S_t = Σ_j m_j Y_j(t) and M = Σ_j m_j². The contribution to the user
context is n b S_t. Multiplying the row update by m_j and summing gives

    S_(t+1) = d S_t + M v_t.

In particular the cluster multiplier is a sum of squares. A cluster with
three history items contributes nine copies of the shared increment to
the aggregate and receives one shrinkage step per observation.

Initialize D = 1 and B = 0 for each table. After every observation set
D ← d D and B ← d B + v_t. By induction the row after t observations is
D Y_j(0) + m_j B. The base case is the identity. Substitution in the row
update gives exactly the next D and B. Flush these values once at the end.
The aggregate supplies the same pre-update context at each step in real
arithmetic. All other parameters are still updated immediately. Therefore
the entire recurrence agrees for a fixed order, including across shared
rows in successive blocks. No division by a shrinkage factor is needed.

## Cost and limits

For r ratings, h distinct items, g represented groups and rank k, the two
history traversals cost Θ(k(h+g)) once per block. The intermediate steps
cost Θ(kr) and the additional vector storage is Θ(k). In an epoch with one
block per user, h ≤ r and g ≤ h give linear work in the rating count at
fixed rank. Arbitrary interleaving may restore the original worst case.
Grouping rows changes the SGD order and requires its own quality study.

The deferred kernel uses double aggregates and rounds table rows on
flush. It need not agree bitwise with direct per-observation stores.
Before measuring, require each parameter and raw prediction on small
fixed-order fixtures to satisfy |difference| ≤ atol + rtol |reference|.
Use (atol, rtol) = (2e−12, 2e−12) for float64 and (2e−6, 2e−5) for
float32 against direct SGD. Include endpoints, uneven multiplicities,
duplicates, noncontiguous revisits and unequal penalties. These are
fixture tolerances, not bounds on long trajectories. For one matched
MovieLens 100K epoch require finite parameters, maximum absolute raw
validation prediction error below 0.001 and absolute RMSE difference
below 0.00001. Report failures before revising any criterion.

## Fixed-order check

Run `python -m pytest -q tests/unit/test_implicit_blocks.py` and
`python -m scripts.check_blocks` after preparing MovieLens 100K. The
fixture compares all eight arrays and raw scores with direct SGD. For
float64 it also evaluates a separate per-rating gradient from the original
items. It covers shared rows, a cold user and a zero shrinkage factor.

On the Intel U300 native build, use split 1103, seed 1 and the original
rank-96 profiles with float32 tables. Shuffle the training rows with
NumPy seed sequence [1, 2], then stably group by user ID for **both**
kernels. The ordered index SHA-256 was
`95b86289bd513da7a6cc05feaed3a0154f28af2fb51535a7e2dac70c9abc0f68`.
All parameters remained finite. The table gives absolute differences
after one epoch on 80,020 training and 10,000 validation ratings.

| Profile | Largest parameter difference | Largest raw score difference | Clipped RMSE difference |
|---|---:|---:|---:|
| SVD++ | 8.345e−7 | 1.300e−7 | 8.506e−11 |
| CB-SVD++ | 6.557e−7 | 1.447e−7 | 1.754e−10 |

Both checks pass. This isolates rounding for the chosen order. It does
not establish a speedup or measure the effect of replacing random rating
order with user blocks. The default trainer still uses direct SGD.

## Separate order experiment

For the optional user order, draw the same full rating permutation as
direct SGD. Give each user a distinct random priority from a separate
NumPy stream seeded by [model seed, 3, zero-based epoch]. Stably order
the shuffled ratings by this priority. Sorting is applied to a copy,
so it does not change the next rating shuffle. The relative order of
each user's observations is identical between arms. Every observation
appears exactly once. Uniform random priorities make all user orders
equally likely, independently of history length. This restriction
eliminates interleaved orders and can change the learned model.

On 100K split 1103 use the previous profiles unmodified at seeds 1, 3
and 7. Record paired final validation RMSE differences (user minus
rating) and each curve's minimum. Treat a mean final increase above
0.001 or any increase above 0.003 as a failed drop-in replacement for
that profile. Even a pass is a development check only. No selection,
test scoring or change of default. Compare both orders again in the
tuning budget before drawing conclusions on larger releases.

### 100K result

Revision `49aa91a`, Intel U300, one CPU, Python 3.10.22, NumPy 2.2.6.
Run `python -m scripts.classic_study ml100k OUTPUT --split 1103 --seed SEED
--trial JSON` with a distinct directory under `artifacts/benchmarks/`
per run. Use the complete `svd` or `cb` entry in
[the original profiles](../../configs/experiments/classic-confirmation.json)
and add `"sgd_order": "user"` or `"sgd_order": "rating"`. All twelve
runs matched on data and split hashes. Ratings are clipped to the
MovieLens range for validation. Final refers to epoch 14 for SVD++
and 18 for CB-SVD++. Parentheses give the epoch of the minimum.

| Model | Seed | Rating final | User final | Difference | Rating minimum | User minimum |
|---|---:|---:|---:|---:|---:|---:|
| SVD++ | 1 | 0.9100123 | 0.9104670 | +0.0004547 | 0.9082158 (12) | 0.9099608 (11) |
| SVD++ | 3 | 0.9106501 | 0.9099993 | -0.0006508 | 0.9093960 (13) | 0.9089863 (13) |
| SVD++ | 7 | 0.9106807 | 0.9103246 | -0.0003561 | 0.9097441 (13) | 0.9096027 (12) |
| CB-SVD++ | 1 | 0.9089748 | 0.9100550 | +0.0010802 | 0.9081812 (16) | 0.9075847 (15) |
| CB-SVD++ | 3 | 0.9101241 | 0.9092640 | -0.0008600 | 0.9076716 (16) | 0.9077283 (15) |
| CB-SVD++ | 7 | 0.9105444 | 0.9106996 | +0.0001553 | 0.9087969 (15) | 0.9079703 (15) |

Mean final differences were −0.0001841 for SVD++ and +0.0001251 for
CB-SVD++. Both pass the development rule. The sign changes across seeds.
For grouped CB all three minima occurred at epoch 15, before the original
stopping point. This motivates separate stopping decisions in tuning.

Median elapsed times for rating versus user order were 19.55 versus
1.96 seconds for SVD++ and 35.92 versus 4.89 seconds for CB. They include
setup, each validation pass, checkpoint writes and final prediction.
User order ran first in every pair under changing laptop load. These
observations mix a change of optimizer with a change of kernel. They
are not controlled kernel timings.

### Paired kernel timing on the laptop

Run `taskset -c 1 python -m scripts.benchmark_blocks` on a clean native
build with numerical libraries limited to one thread. Revision `aaa20fc`,
same 100K split and sorted order as the fixed-order check above. Each
measurement starts with a fresh copy of the same initial state. Only
the native epoch is timed. User grouping, validation, induction, copying
and checkpointing are excluded. Both kernels process the same ratings
in the same order. Across repeats each kernel gave identical parameter
hashes for each model.

[All observations](../block-timings.csv) include two warmup pairs per
model, followed by ten measured pairs with five starts per kernel in
random order. The ratio is the median of blocked / direct wall time
within pairs. Its 95% percentile interval resamples those ten pairs
30,000 times with seed 619. The wall and CPU columns are separate
medians in milliseconds, direct then blocked.

| Model | Wall (ms) | CPU (ms) | Paired ratio | 95% interval |
|---|---:|---:|---:|---:|
| SVD++ | 1107.53 / 67.22 | 971.70 / 59.40 | 0.0589 | [0.0508, 0.0721] |
| CB-SVD++ | 1683.73 / 73.76 | 1369.89 / 63.38 | 0.0440 | [0.0379, 0.0525] |

Both ratios meet the [timing rule](../scaling-study.md). No pairs
failed. Peak process RSS reached 298.0 MiB across both models.
The one-minute load average ranged from 19.38 to 20.52 on this shared
six-thread laptop. These are local results for a contiguous user order.
They do not estimate total fit time, performance on the workstation or
speed on shuffled individual ratings.

### Stable user grouping

For shuffled rating rows r, let key(r) = priority[user[r]]. Priorities
are a permutation of the integers 0 through U−1. Count training rows
per key, including repeated ratings. An exclusive prefix sum gives the
first position of each key. Scan the shuffled order again and place each
row at its key's next free position. The intervals are disjoint and
cover the entire output. For a given key the write cursor increases in
input order, proving stability. This produces the same permutation as
the original NumPy stable argsort in O(N+U) operations with U cursors
besides the N output indices. The RNG and checkpoint state stay unchanged.

Require bitwise equality to NumPy for all ordered rows, including
subsets, duplicate ratings, missing users and random priorities. Also
require matching fitted parameters and validation predictions. On 1M
and 20M measure only grouping of the shuffled training rows with the
study splits, excluding shuffle and priority generation equally from
both arms. Follow the [paired timing rule](../scaling-study.md). No
test scoring. Reject a speed claim on any dataset that misses the rule.

### Grouping measurements

Run `taskset -c 1 python -m scripts.benchmark_blocks --grouping ml1m`
and repeat with `ml20m`. Revision `710d05b`, Intel U300, model seed 1,
first epoch, splits 1103 and 2909 respectively. Both implementations
received the same shuffled row IDs and dense priorities. The timer
includes output allocation. Every repeat matched the NumPy output hash.
The fixture fits also matched all parameter arrays, raw predictions and
validation curves including replay.

[All observations](../grouping-timings.csv) use the same paired design
as the epoch benchmark. Times below are separate wall medians in ms.
Ratios summarize native divided by NumPy **within** each timed pair.

| Dataset | Training rows | NumPy | Native | Paired ratio | 95% interval | Peak process MiB |
|---|---:|---:|---:|---:|---:|---:|
| 1M | 800,193 | 231.48 | 150.70 | 0.6315 | [0.5163, 0.7249] | 274.80 |
| 20M | 16,001,072 | 5495.00 | 4456.29 | 0.8049 | [0.7136, 0.8644] | 960.19 |

No pairs failed. Both datasets pass the timing rule. Peak RSS covers
both implementations and data preparation. The laptop was under heavy
shared load (one-minute averages 17.56–29.68). The smaller relative gain
on 20M warrants profiling memory access on the workstation. These runs
measure the ordering step only and make no full-fit or parallelism claim.

## Work on the registered primary splits

Both SVD++ and CB-SVD++ traverse the same individual item histories.
For each [registered split](../scaling-study.md#release-and-row-identities)
use `training_split` from `scripts.benchmark_blocks` and construct
`h = build_user_history_index(train).counts`. Let
`r = np.bincount(train.user_ids, minlength=train.n_users)`.
One direct pass visits `r @ h` rows, independently checked by summing
`h[train.user_ids]` in chunks. A grouped pass visits `h.sum()` rows.
Use 64-bit totals. All five training selections had h = r elementwise.
The last two columns give the shares attributable to the ceiling of
1% of users with the largest training counts.

| Release | Direct visits | Grouped visits | Ratio | Longest block | Ratings share | Direct visits share |
|---|---:|---:|---:|---:|---:|---:|
| 100K | 12,933,086 | 80,020 | 161.62 | 580 | 5.52% | 15.49% |
| 1M | 249,211,107 | 800,193 | 311.44 | 1,821 | 6.97% | 21.47% |
| 10M | 3,016,763,587 | 8,000,069 | 377.09 | 5,863 | 10.60% | 39.34% |
| 20M | 6,551,421,214 | 16,001,072 | 409.44 | 7,439 | 11.37% | 42.63% |
| 32M | 13,520,284,171 | 25,604,411 | 528.05 | 26,925 | 12.57% | 50.59% |

On 32M the top 1% account for over half the direct visits. With a
single block per user their share falls to their share of ratings.
The same reasoning bounds cluster visits using g ≤ min(h, C).
For 128 clusters the corresponding 32M upper bounds are 2,833,617,108
and 14,056,424. Actual g depends on training-only induction. On 100K
the seed-1 reference CB assignments gave 4,909,680 and 39,415 visits,
respectively. The dummy SVD++ group gave 80,020 and 943.

Counts refer to one accumulation or write traversal in an epoch.
The unchanged rating steps, grouping, aggregate updates and cache
effects preclude equating a visit ratio with elapsed speedup. The
longest 32M block warrants a direct numerical stability check.

## Building the cluster history

Before an epoch, each user needs one sorted list of represented item
clusters and their multiplicities. Only distinct training items enter
this list. For a history of length h each item contributes to exactly
one bin, so the positive bin counts sum to h. The number of positive
bins is g. Repeated ratings cannot increase either number after
deduplication of the history.

The existing builder allocates arrays separately for every user and
concatenates them at the end. Test a two-pass histogram. Mark each
cluster with the last user seen. The first occurrence for a new user
increments that user's output length once. Prefix sums then partition
the output into disjoint segments of length g. In a second pass count
each user's cluster labels, emit positive counts in increasing label
order and clear the bins for the next user. This takes O(H + UC)
work for U users, C clusters and H total history entries, plus O(C)
temporary space beyond the output. This targets small dense cluster
tables such as C = 1 and C = 128 in the two reference profiles.

Before changing the training path, require identical offsets, labels
and multiplicities against independent counts. Include empty users,
repeated ratings, irregular group sizes and invalid IDs. Compare all
parameters and validation predictions on the same learned assignments
after the change. Measure the previous NumPy implementation and the
candidate on the same prepared histories on 1M and 32M. To isolate
construction, use fixed labels i mod C for C in {1, 128}. These labels
provide no evidence about learned cluster quality. Exclude history
construction and hashing. Apply the [paired timing rule](../scaling-study.md)
to each case. Keep one CPU, two warmup pairs and ten measured pairs.

### Cluster index measurements

At `3c043c7`, the histogram uses one int32 per cluster, first as
a last-user marker and then as a count. Checking the label table adds
O(I) work for I items. When C > I, first map the occupied labels to
consecutive ranks with a sorted unique operation and restore the
original labels on output. This preserves ascending order without a
C-sized allocation for sparse IDs. The remapping uses O(I) temporary
space and O(I log I) time. Neither timing case needs remapping.

On 100K split 1103, train the original two SGD profiles with user
order, seed 1. Comparing `b714b32` and `3c043c7`, both models gave
identical assignments, cluster arrays, eight parameter arrays,
validation curves and final raw validation scores. The [unit checks](../../tests/unit/test_clustering.py)
compare against independently counted sets including empty histories,
multiple ratings of the same item and sparse label spaces.

To reproduce the timing comparison, extract the previous builder
with `git show b714b32:src/recsys_lab/data/histories.py` into
`numpy_history.py` on a temporary import path. In a separate process
per case, pinned to one CPU, run the following for the chosen name
and C. Use the same build and numerical library limits for both arms.

```python
import numpy as np
from numpy_history import build_user_cluster_count_index as old
from recsys_lab.data.histories import build_user_cluster_count_index as new, build_user_history_index
from scripts.benchmark_blocks import paired, training_split
from scripts.classic_study import fingerprint

train = training_split(name)[0].train
h = build_user_history_index(train)
labels = np.arange(train.n_items, dtype=np.int32) % C
kernels = {"numpy": lambda: old(h, labels, n_clusters=C),
           "native": lambda: new(h, labels, n_clusters=C)}
result = paired(kernels, tuple, lambda _, g: [fingerprint(a) for a in (g.indptr, g.cluster_ids, g.counts)])
assert result["hashes"]["numpy"] == result["hashes"]["native"]
```

[All pairs](../cluster-index-timings.csv) include two warmups per case.
Times below are medians in ms on U300 CPU 1. The last column is
process peak RSS including both builders and data preparation.

| Release | C | NumPy wall / CPU | Native wall / CPU | Paired ratio and 95% interval | Load | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| 1M | 1 | 81.56 / 79.28 | 5.03 / 4.89 | 0.0597 [0.0578, 0.0664] | 21.67 | 269.86 |
| 1M | 128 | 91.07 / 89.05 | 9.49 / 9.49 | 0.1042 [0.0996, 0.1056] | 21.67–21.69 | 270.80 |
| 32M | 1 | 2826.38 / 2619.74 | 157.66 / 151.83 | 0.0548 [0.0535, 0.0621] | 21.76–24.65 | 1089.44 |
| 32M | 128 | 3766.93 / 3309.82 | 445.13 / 407.74 | 0.1237 [0.1170, 0.1693] | 23.64–25.04 | 1145.00 |

All 48 pairs completed with byte-identical arrays. Every case met
the timing rule. On 32M with 128 clusters the median paired reduction
was 87.6%. This cost occurs once per index construction. It cannot
be multiplied by the number of epochs.

## Longest observed user block

Use the 32M primary training split and the user with the largest
training count (smallest mapped ID on ties). Keep that user's complete
26,925-rating block in the relative order of the seed-1 epoch-zero
shuffle. Initialize on the block alone, retaining the release ID spaces.
Evaluate only this user's validation rows. The comparison isolates
accumulation error within a long run, with no preceding users or test
predictions. It cannot establish full-epoch stability or rank methods.

Use the reference rank-96 float32 step sizes and penalties, seed 1,
alpha 0 or 0.08. In the CB fixture assign cyclic user and item labels
modulo 64 and 128 respectively. No induction enters this numerical
stress test. Compare the direct and deferred kernels on identical
initial states and order. Require finite parameters, maximum raw
validation score error below 0.001 and absolute clipped validation
RMSE change below 0.00001 as on 100K. Record all parameter maxima
and the order hash. A failure remains a failed check.

Run `python -m scripts.check_blocks --longest` at `36a1028`. For one
traversal the direct kernel visits 26,925² = 724,955,625 implicit
item rows, the grouped kernel 26,925. Both process 26,925 ratings.
The same initial state is copied before training. Each implementation
scores on 3,164 validation rows. The following absolute differences
are rounded up.

| Maximum difference | SVD++ | CB-SVD++ |
|---|---:|---:|
| User bias | 1.50e−8 | 7.46e−9 |
| Item bias | 3.73e−9 | 3.73e−9 |
| User factors | 3.73e−9 | 2.80e−9 |
| Item factors | 2.61e−8 | 1.80e−8 |
| Implicit item factors | 1.12e−6 | 1.09e−6 |
| User cluster factors | 0 | 7.46e−9 |
| Item cluster factors | 0 | 2.24e−8 |
| Implicit cluster factors | 2.50e−7 | 4.53e−7 |
| Raw validation prediction | 6.20e−8 | 6.59e−8 |
| Absolute clipped RMSE change | 1.06e−9 | 5.94e−10 |

Both checks passed. The order SHA-256 was
`d40d7f7f2e1a2922a1c3d9e28960fc18a9af526e488783ad8c65370c864c640c`.
An independent reconstruction used the inverse permutation to sort the
selected training positions by shuffle position. It reproduced that
hash and both row counts. Every training item in this block was distinct.

## Whole-split capacity check

Run one complete grouped training epoch at rank 96 on 32M split 2909,
seed 1. Start with SVD++, then CB with alpha 0.08. For this capacity
probe only, use one biased MF induction epoch at rank 64 and one
k-means initialization per axis. Use the same 64 user and 128 item
clusters as the reference. All other settings come from the original
profiles. Require the registered input and ordered row hashes, finite
training state, one finite validation checkpoint reproduced by the
final prediction, and 25,604,411 individual history visits per pass.
The zero-alpha group must have 200,948 visits. CB group visits must
lie between that number and 14,056,424. Never score test rows.

Use fresh processes on one CPU with at most 4 GB each, zero swap.
Measure model construction (including CB induction), epoch time
(including shuffle and grouping) and total time through validation.
The remainder includes initialization, history construction,
validation and checks inside the timer. Record the assignment and
prediction hashes after timing. This is a feasibility check, separate
from the full reference runs used to determine search allowances.

Both checks passed on the laptop at `35c9c1b` with the same native
binary. The split was resident before the total timer started.
Each validation checkpoint covers 3,200,020 rows.

| Model | Setup s | Epoch s | Other s | Total s | CPU s | Max RSS MiB | Group visits | Validation RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVD++ | <0.001 | 32.56 | 10.83 | 43.39 | 40.16 | 1626.40 | 200,948 | 0.822414059 |
| CB-SVD++ | 86.24 | 30.29 | 10.46 | 126.99 | 119.61 | 2013.45 | 3,875,187 | 0.839244477 |

CB setup accounted for 67.9% of this probe's wall time and reached
the process peak RSS. The fraction depends on the number of induction
steps, restarts and subsequent SGD epochs. These single observations
do not establish a speed or quality ranking.

```sh
python -m scripts.profile_models ml32m svd --curve --overrides '{"epochs":1,"sgd_order":"user"}'
python -m scripts.profile_models ml32m cb --curve --overrides '{"epochs":1,"sgd_order":"user","induction_epochs":1,"restarts":1}'
```

## Which induction outputs enter training?

Let P and Q denote the train-only biased MF embeddings. With fixed
random seeds the label vectors are k-means(P) and k-means(Q). CB
builds the cluster histories from the training pairs and those
labels. The induction model's in-sample predictions, training RMSE,
cluster sizes and matrix of cluster-pair means are absent from this
mapping and from every subsequent SGD step. Removing those summaries
from the study driver therefore leaves the initial state, each update
and every prediction unchanged by induction on the ordered steps.
Keep the full artifact builder for callers that request these outputs.

Before adopting this change, compare both routes with separate fits
at fixed seeds and require byte-identical assignments, parameter
arrays and validation predictions. Include repeated pairs and a
noncontiguous training selection. Check that the labels-only route
never builds training predictions or the cluster-pair table. Repeat
the 32M one-epoch CB check with the same binary and require identical
assignment and prediction hashes, history counts and validation RMSE.
Report peak RSS separately in both processes.

For a timing claim, compare only model construction through assignment
on 100K and 1M split 1103. Use seed 1 and the one-epoch induction
settings above, one CPU and fresh selections without cached columns.
Include both k-means fits, numerical library calls and label checks.
Verify both label arrays in every pair. Use the same two warmups,
ten balanced pairs and paired confidence rule as for history construction.

### Assignment-only replay

At `62a4c38` the [two-seed test](../../tests/unit/test_clustering.py)
compares both constructors on a reordered selection with a repeated
pair and an unseen validation user. It forbids the two diagnostic
passes and checks that all three selected training columns remain
unmaterialized at the end of construction. With 25,604,411 rows,
three four-byte columns alone would occupy 293.02 MiB.

On 100K split 1103 the grouped reference fits matched the earlier
full-artifact results for seed 1. All assignments, cluster histories,
eight parameter arrays, validation curves and raw final validation
scores matched exactly over 14 SVD++ and 18 CB epochs.

The repeated 32M CB probe matched both assignment hashes, both
history counts and the validation RMSE exactly. The SHA-256 of
the 3,200,020 clipped predictions in both processes was
`24b8beab18a7c9000450a9c92f535956dbf0db682556416494fb6564c1ac273b`.
Peak RSS through setup fell from 2013.45 to 1253.68 MiB. The peak
through the final validation check fell to 1704.08 MiB, a reduction
of 309.37 MiB (15.4%). Setup took 66.16 s and the epoch 27.87 s,
with 103.33 s elapsed and 101.65 CPU seconds in total. The single
32M replay does not estimate a speedup.

To reproduce the paired check at `62a4c38`, extract
`35c9c1b:scripts/classic_study.py` and
`35c9c1b:src/recsys_lab/clustering/latent_kmeans.py` with `git show`
as `old_trial.py` and `old_induction.py` on a temporary import path.
In the first file redirect the import of `induce_train_only_clusters`
to `old_induction`. Run each dataset in a fresh pinned process with
the numerical libraries limited to one thread. Use `name` equal to
`"ml100k"` or `"ml1m"`.

```python
import json
from copy import copy
from pathlib import Path
from old_trial import Trial as Reference
from scripts.benchmark_blocks import paired, training_split
from scripts.classic_study import Trial, fingerprint

train = training_split(name)[0].train
params = json.loads(Path("configs/experiments/classic-confirmation.json").read_text())["cb"]
params.update(epochs=1, sgd_order="user", induction_epochs=1, restarts=1)
a, b = Reference(**params), Trial(**params)
kernels = {"full": lambda t: a.model(t, 1), "labels": lambda t: b.model(t, 1)}
result = paired(kernels, lambda: (copy(train),),
                lambda _, m: [fingerprint(m.user_clusters), fingerprint(m.item_clusters)])
assert result["hashes"]["full"] == result["hashes"]["labels"]
```

[All pairs](../induction-timings.csv) finished with identical labels.
Each row below reports ten measured pairs after two warmup pairs,
Intel U300 CPU 1. Times are medians in milliseconds. The ratio is the
median of the paired elapsed time ratios. The interval uses 30,000
paired bootstrap resamples. RSS includes both paths in one process.

| Split 1103 | Full wall / CPU | Labels wall / CPU | Ratio [95% interval] | Load range | Peak MiB |
|---|---:|---:|---:|---:|---:|
| 100K | 135.28 / 134.96 | 107.81 / 107.82 | 0.920 [0.774, 0.984] | 10.65–10.71 | 291.01 |
| 1M | 889.48 / 875.59 | 643.69 / 642.24 | 0.762 [0.704, 0.801] | 9.75–10.79 | 341.09 |

Only 1M passed the prespecified timing threshold, with a 23.8%
paired median reduction in model construction time. On 100K the
median ratio exceeded 0.90. Neither result estimates the improvement
for the original 30-epoch induction with six restarts or for a full fit.

## Cost of the 1M SGD screen

Use the [frozen list](../../configs/experiments/scale-1m-screen.json),
split 1103 and seed 1. This local cost study does not select models.
Group trials by family, SGD order and rank. For CB also distinguish
user and item cluster counts, induction rank, induction epochs and
k-means restarts. These fields determine loop dimensions. Rates,
decay, penalties, nonzero mixing weights and initialization can change
fitted values. Treat their timing impact within a group as unknown.

Take the first trial in each group and set only its epoch count to
three. Use a fresh pinned process for each trajectory. Record process
CPU for model construction (including CB induction), cumulative time
through each validation score, CPU spent inside validation and total
child CPU including startup. Keep the final prediction replay. Require
the registered inputs, the expected history counts, identical label
hashes for identical induction settings and exact final RMSE replay.
Check the instrumentation against untimed fits on small inputs.

Let F be the number of fits in a group and E its total planned epochs.
For observed cumulative CPU times C₁, C₂, C₃ through validation and
total child CPU P, approximate the group charge by

    F (C₁ + P − C₃) + (E − F) (C₃ − C₁) / 2.

This charges the first epoch, initialization and all fixed costs once
per fit. Apply the same decomposition to the cumulative validation
counter to isolate scoring. Subtract construction and scoring from
C₁ to isolate training including initialization. Also evaluate both
later increments separately as sensitivity checks. Recover P exactly
when F=1 and E=3 using the average. Verify the total again by summing
over individual profiles. This extrapolation cannot determine search
feasibility on another host, measure model quality or demonstrate a
speedup from changing SGD order. No test access.

### Measured components and projected totals

On U300 CPU 1 at `44098a8`, the 51 original trials reduced to 19
groups. The [observations](../sgd-cost.csv) give the first index
within each family, the number of fits and epochs it represents,
the three cumulative CPU times and their validation components in
seconds. Child CPU includes launch, loading, splitting, verification,
the final replay and teardown. It is measured in microseconds via
`scripts.screen.child_cpu_us` around a single child.

To reproduce each row, let m be its method and i its first index.
Set `p = asdict(replace(screening_trials(m)[i], epochs=3))` using
`scripts.profile_models.screening_trials` and Python's dataclasses.
Run `python -m scripts.profile_models ml1m METHOD --curve --overrides JSON`
in a clean process with METHOD=m and JSON equal to `json.dumps(p)`.
The names `through1_cpu_s` and `validation1_cpu_s` denote
`curve[0].cpu_s` and `curve[0].validation_cpu_s` respectively.
Validation includes gathering rows, preparing factors, computing
predictions, clipping and computing RMSE. Construction includes
train-only factor estimation and both k-means calls for CB.
Other costs below are the difference P − C₃ per fit.

| Projected CPU s | Construction | Training | Validation | Other | Total | Hours | Later increment range (h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SVD++ | 0.01 | 1185.95 | 36.17 | 39.36 | 1261.47 | 0.350 | 0.336–0.365 |
| CB-SVD++ | 379.27 | 1589.58 | 63.84 | 60.81 | 2093.50 | 0.582 | 0.544–0.619 |

The 19 measured children consumed 81.79 CPU seconds for SVD++ and
277.66 for CB. The service peaked at 583.9 MiB with no swap.
Identical induction settings reproduced both assignment hashes in
every group. Summation over the individual profiles and an independent
calculation on group counts agree to better than 1e−8 seconds.
The range uses the smaller and larger later increment in each group.
It is a sensitivity calculation, not a confidence interval.

The two rating-order profiles account for 7.4% of SVD++ epochs and
5.1% of CB epochs. They account for 96.1% and 94.4% of individual
history visits in one direction, respectively, and an estimated
64.7% and 48.4% of CPU charges including setup. At rank 96, the
two later increments through validation averaged 17.655 s and
0.640 s for SVD++ in rating and user order. For CB they averaged
19.519 s and 0.643 s. Construction for the grouped CB probe alone
took 11.354 s. These single observations do not compare optimizers
at equal accuracy. Unlike the [Gibbs scenario](streaming-bayes.md#observations-by-rank),
these totals include process startup and scoring. Neither scenario
sets the actual release budget.

## 1M validation replay for grouped order

Check the three-epoch cost projection against a longer trajectory
without changing the screening list. Use MovieLens 1M split 1103,
seed 1, the [original profiles](../../configs/experiments/classic-confirmation.json)
and 18 epochs each. Only change the SGD order to user blocks. Score
validation after every epoch. Compare against the two archived
[refinement runs](../classic-development.md#refinement-budget)
at `f521fbc`, with the same settings and shuffled individual ratings.
Require matching data, ordered training and validation rows and
hyperparameters. Require exact agreement of the first three errors
of each arm with its short probe. For grouped runs also require
identical assignment hashes between the short and long fits.

Report user minus rating RMSE at the original stops (14 for SVD++,
18 for CB), both at 18, and each first minimum through 18. An
increase above 0.003 at the original stop fails the previous
single-seed guard. A smaller increase cannot establish the three-seed
criterion. These are exploratory checks of an optimizer on reused
validation rows. The historical comparison spans revisions and has
no timing interpretation. Do not select a profile or open test data.

For each grouped trajectory predict the CPU charge of 18 epochs
from the short probe alone, including setup and launch. Compute
(predicted − observed) / observed. Flag an absolute discrepancy
above 20% as a poor planning estimate for that case. Two fixed
profiles cannot validate extrapolation across all ranks or hosts.

### 1M replay results

At `b94bcca`, run `python -m scripts.profile_models ml1m METHOD --curve
--overrides '{"epochs":18,"sgd_order":"user"}'` with METHOD first
`svd`, then `cb`, in separate processes pinned to U300 CPU 1.
The archived rating-order curves and the new grouped curves matched
their own three-epoch probes at all 12 available points. Both
assignment hashes agreed for each method. The [full traces](../sgd-order-1m.csv)
include cumulative validation CPU and cumulative CPU through each
grouped checkpoint. Total child CPU is repeated per fit.

| Method | Epoch | Rating RMSE | User RMSE | User − rating |
|---|---:|---:|---:|---:|
| SVD++ | 14 | 0.837807 | 0.838548 | +0.000741 |
| SVD++ | 18 | 0.839187 | 0.839851 | +0.000664 |
| CB-SVD++ | 18 | 0.836684 | 0.836969 | +0.000285 |

Both models stayed within the single-seed guard at their original
stops, although both grouped runs had higher errors there. SVD++
reached 0.837807 at epoch 14 in rating order and 0.838266 at epoch
13 in user order. Both CB minima occurred at epoch 18, the last
observation. Its stopping point remains unresolved. Keep the two
orders as separate training choices. This single paired seed cannot
support a quality ranking or a change to the default.

| Grouped run | Predicted CPU s | Measured CPU s | Relative error |
|---|---:|---:|---:|
| SVD++ | 13.792 | 13.691 | +0.74% |
| CB-SVD++ | 24.921 | 27.012 | −7.74% |

Both differences are within the 20% planning threshold. The check
covers only rank 96, one seed and the original induction settings.

## Extending the grouped 1M trajectories

The CB curve ended at its best observed epoch. Double the horizon to
36 for **both** rank-96 user-order profiles above. Hold split 1103,
all other parameters and the shared CB alpha fixed. Require exact
reproduction of the first 18 seed-1 validation errors and both
assignment hashes per method before interpreting the extension.

For each method select the minimum on training seed 1 alone, breaking
ties by cumulative CPU time then step. Flag a minimum at either
endpoint as unresolved. Read that step unchanged on seeds 3 and 7.
Count a gain over stopping at 18 as replicated in direction only if
both signed differences are negative. Report their mean and sample
standard deviation. Compare both models at each selected step and at
18 and 36. Report the gap to each repeat's own minimum for diagnosis
only. Never substitute those minima for the fixed steps.

For the four profiles (each method at 18 and at its selected step),
pair all six differences on seeds 3 and 7. Resample validation users
with replacement 30,000 times (seed 619), retaining all their rows
and sharing the draw across profiles and seeds. Compute rating RMSE
per seed before averaging over seeds. Use percentile endpoints at
0.05/12 and 1 − 0.05/12 for the six Bonferroni-adjusted intervals.
These describe user variation conditional on the fitted models.
The validation users were reused for selection. This is a stopping
diagnostic only, outside the formal search and with the test closed.

### What changed after epoch 18?

**Only SVD++ improved consistently against the 18-epoch reference.**
Its selected stop was earlier. Extending CB to epoch 23 helped on
seed 3 and hurt on seed 7. Both methods reproduced their previous
18 seed-1 errors and assignment hashes exactly. Neither seed-1
minimum was at a boundary.

| Method | Stop from seed 1 | Seed 1 RMSE | Seed 3 at stop | Seed 7 at stop | Repeat mean | Mean CPU s |
|---|---:|---:|---:|---:|---:|---:|
| SVD++ | 13 | 0.838266 | 0.839017 | 0.838713 | 0.838865 | 8.45 |
| CB | 23 | 0.836844 | 0.837380 | 0.837880 | 0.837630 | 27.87 |

CPU times average seeds 3 and 7 on U300 CPU 1, including setup
and validation. At epoch 18 they were 11.66 s and 24.55 s.
Stopping at 13 saved 27.6% for SVD++. Training CB to 23 cost
13.5% more. These are observed costs within the same trajectories.
They exclude process launch and data loading.

| Epoch | SVD++ mean RMSE | CB mean RMSE | CB − SVD++ |
|---|---:|---:|---:|
| 13 | 0.838865 | 0.841250 | +0.002385 |
| 18 | 0.840006 | 0.837429 | −0.002577 |
| 23 | 0.845752 | 0.837630 | −0.008122 |
| 36 | 0.858206 | 0.845192 | −0.013014 |

The ranking at equal epoch counts reversed between 13 and 18.
At 36 both models had deteriorated. In both repeats SVD++ reached
its own minimum at 15 and CB at 20. Relative to those retrospective
minima, fixed stopping added 0.000700 and 0.000421 RMSE for SVD++
and 0.000024 and 0.001303 for CB, in seed order. Those observations
do not qualify epochs 15 or 20 for a new comparison on these rows.

### Paired differences on the two repeat seeds

Negative values favor the first profile. The number after each
method is its epoch. Each draw uses 5,960 users sampled with
replacement from the 100,020 validation ratings grouped by user.

| Contrast | Seed 3 | Seed 7 | Mean | Adjusted interval |
|---|---:|---:|---:|---:|
| CB 23 − SVD++ 13 | −0.001638 | −0.000833 | −0.001235 | [−0.002317, −0.000149] |
| CB 23 − CB 18 | −0.000259 | +0.000661 | +0.000201 | [−0.000715, +0.001110] |
| CB 23 − SVD++ 18 | −0.003009 | −0.001742 | −0.002376 | [−0.003210, −0.001550] |
| SVD++ 13 − CB 18 | +0.001379 | +0.001494 | +0.001436 | [+0.000656, +0.002210] |
| SVD++ 13 − SVD++ 18 | −0.001372 | −0.000910 | −0.001141 | [−0.002224, −0.000043] |
| CB 18 − SVD++ 18 | −0.002751 | −0.002403 | −0.002577 | [−0.003323, −0.001831] |

The paired sample SD against epoch 18 was 0.000327 for SVD++
and 0.000650 for CB. The interval for CB 23 minus SVD++ 13
includes differences smaller in magnitude than the study margin
of 0.001. Spending more on CB also changes the cost comparison.
Leave the screening profiles unchanged.

Four fresh fits reproduced every validation error through the later
checkpoint and both assignment hashes per fit. As a numerical check,
sort rows by user, sum squared residuals in contiguous groups and
index those sums directly with each bootstrap sample. Across all
30,000 draws this reproduced the multiplicity-based calculation of
all six contrasts and interval endpoints to within 1.5 × 10⁻¹⁵.

### Reproduction

Use revision `f71624b` and one CPU. Run each combination in its
own process. The [216 checkpoints](../sgd-stopping-1m.csv) include
cumulative CPU and wall seconds from model construction through
validation, with validation CPU also shown separately.

```sh
set -e
out=artifacts/benchmarks/sgd-stopping-1m
mkdir -p "$out"
for seed in 1 3 7; do
    methods="svd cb"
    if [ "$seed" = 3 ]; then methods="cb svd"; fi
    for method in $methods; do
        python -m scripts.profile_models ml1m "$method" --curve --seed "$seed" \
            --overrides '{"epochs":36,"sgd_order":"user"}' > "$out/$method-$seed.json"
    done
done
```

To reconstruct the intervals from the six reports, fit the two
repeat seeds through the later of the two checkpoints. Capture
clipped validation residuals at the end of each requested epoch.

```python
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.benchmark_blocks import training_split
from scripts.classic_study import Trial
from scripts.compare_curves import finalist
from scripts.paired_rmse import rmse_contrasts

out = Path("artifacts/benchmarks/sgd-stopping-1m")
split, _ = training_split("ml1m")
train, valid = split.train, split.validation
errors = {key: [] for key in ("cb_fixed", "svd_fixed", "cb_18", "svd_18")}
with threadpool_limits(limits=1):
    for method in ("svd", "cb"):
        runs = [json.loads((out / f"{method}-{s}.json").read_text()) for s in (1, 3, 7)]
        t = finalist(runs)["step"]
        for run in runs[1:]:
            trial = replace(Trial(**run["trial"]), epochs=max(t, 18))
            model = trial.model(train, run["seed"])

            def capture(step, error):
                assert error == run["curve"][step - 1]["rmse"]
                if step in (t, 18):
                    pred = model._score(valid.user_ids, valid.item_ids, clip=True)
                    if step == t:
                        errors[method + "_fixed"].append(pred - valid.ratings)
                    if step == 18:
                        errors[method + "_18"].append(pred - valid.ratings)

            model.fit(train, validation=valid, on_validation=capture)
    print(rmse_contrasts(valid.user_ids, {k: np.stack(v) for k, v in errors.items()}))
```
