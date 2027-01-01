# Choosing a rating predictor under a compute budget

This prospective study starts at `5a61a62`. The [previous study](classic-results.md)
used one fixed Bayesian comparator. Its test set is closed. New experiments
compare separately tuned SVD++, single-alpha CB-SVD++ and Bayesian matrix
factorization (MF) using only user and item IDs and explicit training ratings.

## What counts as a win?

1. **Quality.** Minimize the mean of per-seed test RMSEs on MovieLens 32M.
   Compare all three pairs. A winner must beat both alternatives by more
   than 0.001 RMSE at the simultaneous confidence level below. Report an
   unresolved comparison if the evidence falls short. Also report MAE,
   signed bias, absolute-error p95, fraction above two stars and seed SD.
2. **Equal cost.** For each method select the best validation checkpoint
   reached by 60, 600, 3,600, 21,600 and 86,400 seconds on the same host
   and CPU allocation. Mark missing checkpoints as unreached. Freeze the
   choices before test scoring. Compare separately at each budget. Measure
   time to first reach the validation RMSE of the frozen, original rank-96
   SVD++ control on that dataset and split, seed 1. Include the validation
   pass in that time. A miss is right-censored at the actual stop time.
3. **Efficiency.** Publish nondominated runs for RMSE, fit wall time and
   peak memory by dataset and hardware. A dominates B if A is no worse on
   all three axes and strictly better on at least one. Give cold and warm
   inference throughput, model bytes, CPU time and search costs separately.

A result describes the explored budget. It cannot certify a global optimum.
Only the first question on the primary split is confirmatory.

## Partitions and freeze

Use the repository's 80/10/10 random split with training coverage. Build
all means, histories, priors estimated from data and clusters on training
rows only. Use validation for every choice, including the stopping epoch.
Never refit on validation. Clip only for scoring, to the dataset's scale.

* Use 100K for correctness and 1M split 1103 for development. Keep the
  previous test rows out of all new tuning and benchmarking on that split.
* Use 10M for transfer checks and 20M for full training. The primary
  benchmark is the fixed [32M release](https://grouplens.org/datasets/movielens/32m/).
  Use split 2909 for the primary comparison. Reserve split 4153 for a
  locked replication with the same profiles and no reselection. Splits
  and MovieLens releases can overlap. Do not pool them as independent data.
* Use seed 1 for screening and seeds 3 and 7 for validating finalists.
  Freeze the release hashes, ordered row hashes, candidate ledger,
  hyperparameters, execution mode, stopping points and code revision in
  Git before scoring held-out rows. Confirm with fresh training seeds
  101, 127, 149, 173 and 197. Pair by seed and row. Report each run.
* A real 100M study requires a permitted source, its own frozen manifest
  and a pilot that fits the hard limits. Report a domain change separately.
  Segmented capacity checks and synthetic workloads cannot decide quality.

### Release and row identities

[The study registry](../configs/experiments/scale-inputs.json) records
the ZIP SHA-256, counts (rows, users, rated items), scale, array dtypes
and SHA-256 digests in user, item, rating order. Each split records the
length and digest of each ordered int64 row vector. These digests bind
the split to the prepared arrays without storing user data in Git.
Run `python -m scripts.study_inputs ml100k ml1m ml10m ml20m ml32m` on the
data host to regenerate the entries. Compare them before accepting
a new preparation. The profile driver verifies the resident arrays
and partitions before model construction and reports `verify_s`
separately. No archive is required at the compute host.

The coverage check has an independent formulation. In permutation
order start with the first ⌊4N/5⌋ positions. Add the first position of
every user and every item. A first occurrence beyond the prefix has
an unseen endpoint, so it must move to training. At every later
occurrence of that endpoint its first row is already in training.
Thus a tail row moves if and only if it is a first occurrence for
either endpoint. Take the union before counting, preserve permutation
order and reserve the first ⌊N/10⌋ remaining rows for validation.
The rest form the test index. The checker uses per-ID minimum positions
and compares every ordered index without computing any test errors.

| Release | Split | Train | Validation | Test indices | Promoted |
|---|---:|---:|---:|---:|---:|
| 100K | 1103 | 80,020 | 10,000 | 9,980 | 20 |
| 1M | 1103 | 800,193 | 100,020 | 99,996 | 26 |
| 10M | 2909 | 8,000,069 | 1,000,005 | 999,980 | 26 |
| 10M | 4153 | 8,000,066 | 1,000,005 | 999,983 | 23 |
| 20M | 2909 | 16,001,072 | 2,000,026 | 1,999,165 | 862 |
| 20M | 4153 | 16,001,077 | 2,000,026 | 1,999,160 | 867 |
| 32M | 2909 | 25,604,411 | 3,200,020 | 3,195,773 | 4,248 |
| 32M | 4153 | 25,604,421 | 3,200,020 | 3,195,763 | 4,258 |

The 32M test sets share 319,555 row indices (10.00% of the primary test
set, rounded). This measures overlap without scoring either set. Report
4153 separately as a check on sensitivity to the partition.

MovieLens data courtesy of GroupLens. See F. Maxwell Harper and Joseph A.
Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).

### Additional release near 100M

No additional release is admitted yet. The [Goodreads source](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html)
reports 104,551,549 ratings and restricts use to academic work.
The [Letterboxd compilation](https://huggingface.co/datasets/titouann/letterboxd-140M-movies-ratings-2026#terms-of-use)
reports 145,446,611 ratings. Its publisher flags restrictions on collection
and redistribution and limits the license to its own contribution.
Neither source was downloaded. Eligibility must be established before
running a study on either. Concatenating overlapping MovieLens releases
would duplicate observations and cannot supply an independent 100M test.

The [2014 Amazon release](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/datasets.html)
reports 142.8 million raw reviews but 82.68 million after removing
duplicate items. Large files require a request. The [2018 release](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/index.html)
offers a ratings-only file for 233.1 million reviews. The release page
did not establish permission for the intended public project. Neither
release was downloaded or used.

The [2023 Amazon release](https://amazon-reviews-2023.github.io/main.html)
also contains explicit ratings. In the [publisher's response on
licensing](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1)
the lab says it cannot grant a dataset license. Its response to a
separate thesis request does not establish permission for this project.
[MovieLens 1B](https://grouplens.org/datasets/movielens/movielens-1b/)
is a synthetic expansion of 20M and would only support a load test.
Neither dataset was downloaded.

[Yambda-5B](https://huggingface.co/datasets/yandex/yambda) lists
89,334,605 likes and 11,579,143 dislikes. The publisher marks the
[release](https://huggingface.co/datasets/yandex/yambda/blob/4dcfdd370180347ac75f6ece07d76cac196e3da4/LICENSE)
Apache 2.0. The [four flat feedback files](https://huggingface.co/datasets/yandex/yambda/tree/4dcfdd370180347ac75f6ece07d76cac196e3da4/flat/5b)
including reversals total 1,114,771,813 bytes at this revision.
The sum of 100,913,748 positive and negative actions counts events.
It cannot establish the number of distinct rated pairs. Listens,
unlikes and undislikes cannot be counted as additional ratings.
The source describes binary music feedback. Any use would require
a separate domain protocol, including how to handle repeated actions,
reversals and ties in five-second timestamp bins. No Yambda data
entered the MovieLens comparison.

[KONECT's Yahoo Music listing](https://konect.unamur.be/networks/yahoo-song/)
describes 256,804,235 ratings on a 0–100 scale. The listing gives a
download and citations. We could not verify terms for the intended
use from that page. No ratings were downloaded.

## Search and controls

Start from the [previous profiles](../configs/experiments/classic-confirmation.json).
Give each family the same single-core search allowance per release. On 1M
use 12 CPU hours per family. For larger sets, first time one fixed profile
per family on training and validation alone. Before tuning, publish a
common budget of eight times the slowest completed reference fit in CPU
seconds, capped at 96 CPU hours per family per release. Charge induction,
validation, restarts and failed trials. If a family cannot complete a fit,
report infeasibility and revisit the budget before opening test.

For 10M, 20M and 32M use the three JSON outputs of the
[reference driver](#reference-fit-driver) without `--curve`. Run
`python -m scripts.select_profiles --allowance svd.json cb.json bayes.json`
before defining the release's search list. Keep the output and all three
source reports together. The allowance for each family in CPU seconds is
min(345600, 8 maxᵢ Tᵢ). Each Tᵢ includes setup, fitting and the first
validation score. It excludes splitting and the second prediction used
to check repeatability. The cap binds from 43,200 CPU seconds for the
slowest reference. Ratios of wall times do not enter this calculation.

The command checks the registered primary split, common revision,
binary and CPU number, seed, original profiles, epoch or sample counts
and recorded costs. The report digest is independent of file order.
Verify host identity, resource isolation and uninterrupted execution
against the job logs separately. Peak RSS alone cannot establish
compliance with the aggregate memory limit.

Freeze the exact trial list and order before each search stage. Screen
ranks 32, 64, 96, 128, 192 and 256 as resources permit. Vary initialization,
step schedule and separate penalties for SGD. For CB also vary induction,
cluster counts, group penalties and one shared positive alpha. For Bayesian
MF vary rank, priors, burn-in and retained draws. Monitor independent chains
on predictive summaries, effective sample size and Monte Carlo error.
Record validation curves and compare the last two training budgets. Extend
a boundary optimum within the allowance or flag it as unresolved. Choose
the lowest mean validation RMSE among candidates completing the same
finalist seeds, breaking ties by lower CPU time then frozen trial order.
No early winner claim from an incomplete search.

For a separate [CB ablation](math/cluster-control.md) hold rank, individual initialization, penalties,
learning rates, shuffle and epoch fixed. Compare learned clusters with
independently permuted user and item assignments preserving cluster sizes,
and with alpha zero. At zero, changing clusters must leave the individual
trajectory unchanged. Report these controls separately from tuned comparisons.

## Uncertainty and runtime

For user u, method m and seed s store the test count n(u) and squared error
sum S(u,m,s). For each paired user bootstrap draw with multiplicities w(u),
compute each seed's RMSE as

    sqrt(sum_u w(u) S(u,m,s) / sum_u w(u) n(u)).

Average differences over seeds after taking square roots. The weighted
sums exactly reproduce repeating all rows of each sampled user. Use 30,000
common draws with seed 619. For three pairwise contrasts use two-sided
Bonferroni percentile endpoints 0.05/6 and 1 − 0.05/6 for nominal 95%
family coverage. Require the upper endpoint of candidate minus competitor
below −0.001 for both competitors. These intervals condition on the fitted
models and shared split. Report seed variability and replication separately.

Use a single core as the primary runtime comparison. Measure multicore
scaling separately. Start from the same prepared arrays. Time splitting,
cluster induction, fit, validation, model reload and inference separately.
The fit budget starts at model construction with the split resident and
includes all method-specific setup. Use two warmup pairs and ten measured
pairs in balanced randomized AB/BA order for kernel claims. Require a
median paired time ratio at most 0.90 and a paired 95% bootstrap upper bound
below 1.00. Report run order, load, failures and peak memory. Interrupted
runs cannot establish uninterrupted wall time.

See the [validation context measurements](math/validation-context.md) for
the cost of assembling user vectors before scoring. The
[Bayesian input and sampler checks](math/streaming-bayes.md#sparse-input-capacity)
separate sparse matrix construction, a single Gibbs sweep and the cost
of retaining complete chains.
The [stored reference checks](math/streaming-bayes.md#stored-reference-capacity-at-full-feature-width)
measure all 64 retained draws at the registered feature dimensions on
synthetic rows and give allocation limits for the real training splits.
The full reference still needs its own peak measurement.

Keep a scalar reference. For exact optimizations compare parameter and
prediction hashes at matched boundaries. For changed arithmetic freeze
tolerances before measurement and check against float64. Changed SGD order
requires fresh quality evidence. Record history visits separately from
cycles, cache misses and bytes. Unavailable hardware counters stay missing.

Run only in agreed exclusive windows. Bound all project processes together
to 20 GB RAM with no swap and at most 20 threads. Keep persistent data on
the laptop and total project storage below 100 GB, including staging and
checkpoints. Validate limits before starting, reserve time to stop and
verify outputs, and end only this study's jobs on any conflict.

## Reference fit driver

Run one fresh process per method from a clean Linux checkout with the
comparison extra installed. The following illustrates a development run
inside an already limited job. Set CPU to one available logical core.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for method in cb svd bayes; do
    taskset -c "$CPU" python -m scripts.profile_models ml100k "$method"
done
```

The driver uses the previous reference settings and seed 1. It reports
JSON on stdout. Compare input and split hashes across methods and check
the binary hash between repeated runs. No test predictions are made.
Setup includes CB induction or Bayesian training matrix construction.
Fit includes setup. Time through validation includes the first prediction
and RMSE. The warm repeat rebuilds the two-column sparse encoding for
Bayesian MF and reuses the native models' user and item caches. Both
calls must return identical predictions. Peak process RSS includes
imports. Hashing and diagnostic work counts follow the timing interval.
This pilot does not measure model reload or tune any profile.
See the [separate reload study](math/validation-context.md#reloading-saved-predictors)
for paired measurements on saved 1M predictors and the initial
20M CB snapshot.

For a user with r training rows, h distinct items and g represented
clusters, one history traversal per rating visits r·h items and r·g
groups per epoch. With one contiguous block per user, it visits h
items and g groups instead. This counts either the accumulation or the
write pass alone. Every rating still triggers an optimizer step. Empty
histories contribute zero. Both the reference driver and validation
curves report these counts after timing. The zero-alpha control still
traverses its dummy group.

For Bayesian MF the two active columns u and U+i yield
only one interaction, the dot product of their factors. Each retained
draw stores one intercept, U+I biases and (U+I)·rank factor values.
The reported count excludes sampler workspace and metadata.

### Instrumentation check on 100K

Revision `0b5c6a6`, Intel U300, CPU 1, Python 3.10.22, one process at
a time, CB then SVD++ then Bayesian MF. Split 1103, model seed 1.
The three processes agreed on all input hashes, both ordered row hashes
(80,020 training and 10,000 validation ratings) and the extension hash.
Two predictions in each process agreed exactly. Each service had a
3,000,000,000-byte memory cap and zero swap. Values are single
observations under shared load, with no tuning on this dataset.

| Reference | Setup (s) | Fit incl. setup (s) | Fit CPU (s) | Cold / warm (ms) | Peak RSS (MiB) | Validation RMSE |
|---|---:|---:|---:|---:|---:|---:|
| CB, 18 epochs | 1.867 | 33.988 | 28.179 | 109.08 / 5.68 | 294.9 | 0.908975 |
| SVD++, 14 epochs | <0.001 | 16.291 | 14.773 | 49.94 / 3.37 | 249.4 | 0.910012 |
| Bayesian MF, 128 draws | 0.003 | 16.351 | 14.617 | 329.55 / 373.23 | 302.4 | 0.915043 |

The two SGD profiles each visited 12,933,086 individual history rows
per loop per epoch. CB additionally visited 4,909,680 cluster rows,
the control 80,020. The Bayesian predictor retained 5,544,064 scalar
parameter values across 64 draws. These counts guide profiling. The
single runs establish neither scaling nor a winner on the primary task.

## Moving prepared inputs

Keep the original release, raw manifest and ID mappings with the data owner.
Use the [32M configuration](../configs/data/movielens_32m.yaml) with the
official `ml-32m.zip` extracted under `data/raw/ml32m/`. Verify the archive
against the publisher's checksum and record its SHA-256 and source in
`data/raw/ml32m/download_manifest.json` before preparation.

```sh
python -m recsys_lab.cli.main prepare-dataset configs/data/movielens_32m.yaml
python -m scripts.portable_ratings data/processed/ml32m/*_manifest.json > artifacts/local/inputs_manifest.json
```

Stage just that generated manifest and the three named NPY files together
in an empty `data/processed/ml32m/` in the temporary checkout. Keep a
trusted manifest hash with the originating run. Verify it on transfer.
The loader resolves the three filenames against the manifest directory,
opens read-only mappings and verifies SHA-256 over each array's data
before splitting. Include this verification in load time. Do not mix
original and portable manifests in a single dataset directory.

For two int32 IDs and a float32 rating the payload is 12 bytes per row.
A local relocation check on 100K, 1M, 10M and 20M compared all three
arrays and the ordered training and validation hashes at split 1103.
All agreed. On 20M the portable input occupied 240,004,373 bytes including
headers and the formatted manifest. This checks transport locally. It
does not measure peak training memory or remote bandwidth.

For 32M the archive and all four CSV checksums matched. Local preparation
on one laptop CPU took 54.06 s with 3,019,072 KiB peak RSS, excluding
splitting. The 384,003,665-byte portable copy reproduced all three arrays
and all six ordered index vectors for 2909 and 4153. Only 84,432 of the
87,585 catalog items have ratings and enter the model.

The [implicit block derivation and checks](math/implicit-blocks.md) isolate
rounding at a matched order before any change in the optimizer.

## Time to validation quality

Add `--curve` to the reference driver for an uninterrupted training
trajectory. Each record gives cumulative wall and process CPU seconds
through scoring, process peak RSS so far, step and clipped validation
RMSE. The clock starts before model construction with the split resident.
The outer totals include the final prediction check. For comparisons
at a deadline use only fully scored records by that time. The last
completed record is not necessarily the best. Training seeds for this
driver are limited to 1, 3 and 7. A curve never evaluates held-out rows.

For SGD each step is an epoch. To evaluate the alternative order append
`--overrides '{"sgd_order":"user"}'` to a curve run. For Bayesian MF the
first checkpoint is the first draw after burn-in. Each subsequent point
averages all retained raw scores so far using the
[streamed estimator](math/streaming-bayes.md). The step counts **all**
iterations including burn-in. To replay a prefix at step t with burn-in
B, use t iterations and t−B retained draws. The additional draw mean and
raw draw RMSE describe the individual draw, separate from the cumulative
predictor. Capture stdout from each process separately and preserve
failures. Only complete JSON records can enter a comparison.

### Reproducing the development comparison

Use one host and the same CPU allocation throughout. The following
assumes a clean checkout, the thread limits above and a fresh output
directory. List the seed-1 SVD++ control first. The comparison checks
the profile, revision, binary, CPU number, input and split identities,
complete step sequences and cumulative resource counters. CPU numbers
alone cannot verify host identity. Keep runs from different machines
separate. Missing models or missed budgets produce null choices.

```sh
out=artifacts/benchmarks/curves-100k
mkdir "$out" || exit 1
for model in svd cb bayes; do
    taskset -c "$CPU" python -m scripts.profile_models ml100k "$model" --curve > "$out/$model.json" || exit 1
done
for model in svd cb; do
    taskset -c "$CPU" python -m scripts.profile_models ml100k "$model" --curve \
        --overrides '{"sgd_order":"user"}' > "$out/$model-user.json" || exit 1
done
python -m scripts.compare_curves "$out/svd.json" "$out/cb.json" "$out/bayes.json" \
    "$out/svd-user.json" "$out/cb-user.json"
```

With a fixed split, validating more checkpoints can favor a method
through selection noise. Use these choices only for development. The
final comparison requires frozen profiles, fresh seeds and held-out rows.

### 100K trajectory check

Revision `74d7d4c`, U300 CPU 1, split 1103, seed 1. All three original
profiles reproduced the previous final prediction hashes. The two
grouped runs reproduced their earlier validation curves exactly. The
target was the original SVD++ final RMSE, 0.9100122724262367. Times
include induction, training and validation. The last column measures
peak process RSS for the **whole** run.

| Profile | First hit (s) | Minimum RMSE | Step | Time at minimum (s) | Peak (MiB) |
|---|---:|---:|---:|---:|---:|
| SVD++, rating | 17.30 | 0.908216 | 12 | 17.30 | 250.17 |
| CB, rating | 35.12 | 0.908181 | 16 | 42.38 | 294.65 |
| Bayesian MF | Miss by end at 20.95 s | 0.915043 | 128 | 20.95 | 262.00 |
| SVD++, user | 2.11 | 0.909961 | 11 | 2.11 | 250.45 |
| CB, user | 5.66 | 0.907585 | 15 | 5.97 | 294.36 |

All five fits finished before 60 seconds. Larger deadlines add no
evidence here. Bayesian MF attained its minimum at the last draw, so
the chain length remains an open search dimension. Of 128 checkpoints,
26 were nondominated on time through validation, RMSE and peak RSS so
far. The frontier includes 12 rating-order SVD++, 11 user-order SVD++
and three user-order CB checkpoints. Differences below a MiB can affect
dominance. The timings are single observations on a busy laptop. These
are checks of the comparison procedure, not a model ranking.

## First 1M screening stage

The [screening list](../configs/experiments/scale-1m-screen.json)
contains only overrides. For each family, index zero is the unmodified
previous reference, including its original stopping point. For subsequent
SGD indices merge the common base into that family's reference, then one
row from the shared list in file order. For CB append the CB rows in
file order, each relative to the same base. For Bayesian MF apply its
base and one row to the reference. Changes are never cumulative.
This specifies 20 SVD++, 31 CB-SVD++ and 15 Bayesian MF trials, all at
split 1103. Both SGD methods use the same common controls after the
reference. Cluster-specific factors have one shared mixing weight.
[Epoch decay](math/learning-rate.md)
is an optimizer choice and never depends on test scores.

Use `python -m scripts.screen METHOD I`
on one pinned CPU in a released window. Start with seed 1 and process
each family's indices in increasing order. The three lists have different
costs. Count the CPU time of every attempt, including process startup,
induction, validation, failed attempts and retries. The first stage
may consume up to 21,600 CPU seconds per family, leaving at least
21,600 of the original 43,200 CPU seconds for refinement and finalists.
Unused time stays with that family. Each invocation starts one
`scripts.profile_models ml1m METHOD --curve --candidate I` process.
Keep the entire `artifacts/benchmarks/scale-1m-screen` directory together
between windows. The three families share a lock and have separate balances.

Before each launch, under the ledger lock, require a clean checkout
and one pinned logical CPU. Check CPU number, Git revision and native
binary digest against the earlier successful fits or the reference
context. Require myFM 0.4.0 for Bayesian fits. The initial screen
also rechecks prior curve files and candidate bounds before opening
an attempt. Verify the physical host and resource limits separately.

A 5,000-row synthetic restart using the driver from `13058be` changed just the Git
revision after candidate zero. The next fit consumed 1,072,176 CPU
microseconds before the audit rejected the mixed ledger. With the
preflight check, the same change left the ledger byte-identical
and wrote no attempt files. Restoring the original revision let
candidate one finish and both charges reconcile.

The Linux driver charges the increase in child user plus system CPU time
in microseconds, including startup and waited-for subprocesses. Ledger
maintenance in the parent is excluded. It sets the trial's hard CPU limit
with `prlimit` to the remaining whole seconds minus one for launch and
accounting. This per-process limit assumes the single training process
above. The enclosing allocation still controls memory, tasks and wall
time. Charge failed runs and retry the same index. If a failure persists,
stop that family and report the incomplete search. If the driver itself
is interrupted, a pending record blocks all starts until the attempt is
reconciled against the ledger and the unit's CPU accounting. Never treat
missing time as zero.

Rank completed trials by minimum validation RMSE, then total CPU
through scoring that checkpoint and finally list position. Keep the
exact step of the chosen minimum. A candidate at a chain length, rank,
epoch or search boundary stays unresolved until extended or explicitly
reported. Before launching refinement, record a new ordered list and
the leftover allowance. Re-evaluate the selected steps with common
seeds 3 and 7. Do not select different steps on those seeds. Retain
full validation traces for diagnostic comparisons. No test access.

Run `python -m scripts.screen report` to check a ledger between
attempts. It recomputes each start limit from earlier charges in
that family. For starting allowance A seconds and total charged
microseconds C, the next whole-second limit is
⌊(1,000,000 A − C) / 1,000,000⌋ − 1. Only a success advances the
index. Full attempts consume the search allowance even when an
earlier checkpoint is selected. The reported remaining search time
includes the reserved second stage.

Each successful ledger record includes the SHA-256 of its full
curve file. The report verifies those digests, the ordered trial
definitions and the shared input, binary, revision and CPU fields.
It returns a ledger digest, charged microseconds, completion status
and the ranked replay profiles per family. Preserve the digest with
the selection record. The digest detects changes relative to that
record. A partial list remains exploratory even if it has a clear
leader. The report reads no rating arrays.

### Refinement within the 1M allowance

Continue the same ledger. Separate the initial records from subsequent
planned fits at the first record with a plan digest. Require at least
the reference curve of each family. Freeze the initial attempt sequence
and its charges before adding a refinement plan. An incomplete first
stage stays marked incomplete and any ranking remains exploratory.
No 1M test access.

For family m let C be all its initial charges, including failures.
After refinement charges D, the next whole-second limit must be
⌊(43,200,000,000 − C − D) / 1,000,000⌋ − 1. Replay earlier start limits
with the original 21,600-second ceiling. Neither a retry nor a new stage
resets a balance. Reuse each completed seed-1 curve exactly once.
Order initial candidates by SVD++, CB-SVD++, Bayesian MF and then by
family index. Append new seed-1 candidates in plan order. Require
the same execution context, unchanged profiles for repeat seeds,
and both seeds 3 and 7 for each finalist.

Check the transition on disposable ledgers with interleaved first-stage
families, failures on each side, changed plans and incomplete repeats.
Compare the selected profiles to a separately assembled curve index
and reconstruct each CPU limit independently. Check that the release
calibration protocol for 10M and larger still works unchanged.

After reviewing the initial report, save its `refinement` object as
`allowance.json` in the same `artifacts/benchmarks/scale-1m-screen`
directory. The digest covers the canonical JSON array of initial
ledger entries. Keep the unmodified ledger files in place. Publish
`plan.json` with only the additional fits in the same format as the
[large-release plan](#charging-the-large-release-search). Use the
original full trial definitions for repeats, including the original
epoch or iteration count. Run `python -m scripts.screen next --root
artifacts/benchmarks/scale-1m-screen` once per attempt. After the first
planned attempt, `python -m scripts.screen report` shows cumulative
charges and successful counts. Selection stays null until the plan
is complete, each family has a finalist with both repeats and no
partial triplet remains. Check `allowance.screen_complete` for each
family before interpreting any development result. Do not issue a
test confirmation from this report.

In two local checks with 5,000 synthetic ratings, the first three
fits arrived in CB, Bayesian MF, SVD++ order. A fourth fit introduced
a new SVD++ profile. Six repeats then completed the original three
triplets. Each run reproduced all ten start limits, the family CPU
sums and the entire selection from a separately assembled curve
index. All three initial lists remained flagged as partial. The
[ledger test](../tests/unit/test_screen.py) also verifies a failure
in each stage, a changed plan, an altered initial charge and an
intermediate stage ending with only seed 3 repeats. Repeating the
separate large-release fixture at `79ec4d5` retained three profiles
and completed 15 fits and 30,000 draws on each synthetic split.

### Stopping a search attempt

On Linux, a signal to the search driver alone can leave its training
child running after the ledger lock is released. Reproduce this with
a short-lived child that reports readiness, waits and writes a marker.
Record whether the marker appears and whether a charge is durable.
Only use private test directories and disposable children.

For SIGTERM, SIGINT and SIGHUP during a fit, stop only that driver's
single training child, wait for its exit and record the interruption
with its measured CPU charge. Retain the partial files. Require no
surviving child, no success digest, no advancement and no pending
marker after a successful ledger flush. A retry of the same candidate
must use a fresh attempt ID and the reduced CPU allowance. Do not
combine partial runs into an uninterrupted validation curve.

If C is the previous charge and c the observed child CPU increment,
the next balance is C+c regardless of exit status. Only a completed
success changes the candidate count. The lock must cover shutdown
and the durable ledger entry before another attempt can start.
A driver killed with SIGKILL cannot run cleanup. Preserve the pending
marker and require reconciliation in this case.

The Linux driver uses a pidfd to signal only its own child. Keep both
in one service with `KillMode=control-group` so a hard loss of the
driver also triggers cleanup of the unit. A missing process handle
leaves the attempt pending. Retry explicitly from the beginning of
that candidate after verifying the ledger.

In a local probe on `2e2e34f`, sending SIGTERM only to the driver
left the child writing its marker and the ledger empty. The updated
[driver tests](../tests/unit/test_screen.py) verified that SIGTERM,
SIGINT and SIGHUP each stopped the child and charged its CPU time. A separate 5,000-rating synthetic run interrupted the first
SVD++ search process and charged 119,340 µs. Its retry kept candidate
zero. Both attempts had a 369 s integer limit because the debit did
not cross a whole-second boundary. The ten charges covered nine
successful fits and one interruption. SVD++ accounted for 8,882,743 µs
including the interruption. Both splits completed 15 confirmation
fits and 30,000 bootstrap draws each. This checks accounting only.

### Checking a finalist's stopping step

For a fixed candidate let t be the first minimum of (validation RMSE,
cumulative CPU time, step) on seed 1. Hold t fixed for seeds 3 and 7.
Score the candidate by the arithmetic mean of those two validation
RMSEs at t. Keep the selection score separate. Report the two-seed
sample SD and the sum of their CPU times through t. The full attempts
still count against the search allowance. Compare only candidates
with both seeds and the same release, split and execution environment.

For a T-iteration Bayesian chain retaining S samples, B = T−S iterations
precede the first retained draw. Replaying a checkpoint t requires t
iterations and t−B retained draws. This preserves the summands from
B+1 through t and their divisor. Merely shortening T while keeping S
fixed would change burn-in. SGD replays use exactly t epochs. The
first and last observed minima are boundary flags, including one-step
curves. Check this procedure on existing 100K validation trajectories
without selecting configurations for another release.

Use `python -m scripts.compare_curves --finalist 1.json 3.json 7.json`
on three complete `--curve` reports for one profile. File order does
not affect selection. The result includes a `replay` object suitable
for `--overrides`. The driver rejects missing or repeated seeds,
incomplete traces and changes of profile, split, binary or revision
within the triplet. Keep the hardware fixed separately.

The [1M grouped SGD check](math/implicit-blocks.md#extending-the-grouped-1m-trajectories)
compares fixed stops with epoch 18 on two repeat seeds.

#### 100K procedure check

Use grouped SVD++ and CB with the original 14- and 18-epoch profiles
at `4ff5615`. All six full validation trajectories matched the archived
runs at `49aa91a`. For Bayesian MF use the three previously recorded
[320-iteration chains](math/streaming-bayes.md#observations-on-movielens-100k)
at `40a546e`. Every row below uses split 1103. The last two columns
summarize only seeds 3 and 7.

| Profile | Fixed step | Seed 1 | Seed 3 | Seed 7 | Mean RMSE | Seed SD |
|---|---:|---:|---:|---:|---:|---:|
| SVD++ | 11 | 0.909961 | 0.910183 | 0.910450 | 0.910317 | 0.000188 |
| CB | 15 | 0.907585 | 0.907728 | 0.907970 | 0.907849 | 0.000171 |
| Bayesian MF | 314 | 0.907984 | 0.908743 | 0.910171 | 0.909457 | 0.001010 |

The same validation rows were observed previously and reused across
seeds. These are checks of the selection procedure, with different
training budgets and only two additional seeds. An interior minimum
does not establish chain stability. The Bayesian diagnostic still
fails. No test metrics, matched compute claim or cross-release
hyperparameter decision follow from this table.

Fresh seed-3 fits at `4ff5615` using each emitted replay profile
reproduced every RMSE in the selected prefix exactly, including all
250 retained Bayesian points after 64 burn-in iterations. The raw
draw mean and draw RMSE also matched at every retained iteration.

### Selecting profiles for a locked replay

Use one ordered list of completed seed-1 trajectories beginning with
the original SVD++ control. Preserve the trial order across retries.
Mark each nominated finalist by attaching both additional curves
(seeds 3 and 7) for exactly the same profile. A missing member of a
triplet invalidates selection. Include every family. Record failed
attempts and CPU charges separately in the search ledger.

**Quality choice.** Within each family minimize the tuple (mean RMSE
on seeds 3 and 7 at the seed-1 stopping step, combined CPU seconds on
those two seeds through that step, original position). **Budget choices.**
At each deadline include only fully scored seed-1 checkpoints. Minimize
(validation RMSE, CPU seconds, original position, step) separately per
family. Record a miss as null. These answer different questions. A
more expensive finalist cannot replace a missing deadline.

Store each distinct replay profile once. For Bayesian MF include burn-in
in the iteration count. Reference these same profiles from all applicable
budgets and both splits. No rule may use split 4153 for selection.
A generated selection is a proposal. Commit it with its input registry,
ordered candidate ledger, code and binary identities, diagnostic results
and unresolved boundaries before any confirmatory scoring.

Exercise this on 100K split 1103 using the original SVD++ control, then
the original grouped SVD++, grouped SVD++ with decay 0.96, grouped CB
and original Bayesian profiles. Nominate all but the control. Recompute
all choices by direct enumeration and require identical candidate indices,
steps, missed deadlines and replay parameters. Reuse earlier validation
curves to check matched profiles. This small panel tests selection only.

Run `python -m scripts.select_profiles index.json`. The index is an
ordered JSON array of arrays of curve filenames relative to its own
directory. Each inner array holds either one screening file or three
finalist files in any seed order. Put the control first. The output
references zero-based candidate and profile positions. The release
and ordered curve digests cover canonical JSON with sorted object
keys, compact separators and groups sorted internally by seed.
The proposal contains no test scores and cannot establish completeness
of the search ledger on its own.

At `9a6143b` all 13 fresh 100K fits passed the input checks. All nine
matched validation traces for grouped SVD++, grouped CB and Bayesian
MF reproduced the earlier values (first 64 retained draws for Bayesian
MF). Direct enumeration agreed on all three quality selections and
all 15 deadline selections, with four unique replays. The grouped
SVD++ decay profile at epoch 14 won among the two SVD++ finalists.
For every deadline the seed-1 SVD++ choice was the rating-order
control at epoch 12. That control was outside the finalist list in
this procedural check. CB used epoch 15 and the Bayesian reference
used all 128 sweeps in both comparisons. The latter is a known short
chain. These results provide no comparison of tuned model quality.

### Stability at the selected Gibbs step

The final chain can include draws outside the replay. Freeze the
[existing stability checks](math/streaming-bayes.md#chain-length-diagnostic)
at each Bayesian finalist's seed-1 minimum, its full length and every
selected Bayesian deadline step. Deduplicate by candidate and step.
Never use these checks to change a selection or replace a missing run.

At iteration t after B discarded draws use only the first K = t − B
retained draws. Compare the three cumulative validation RMSEs at
⌊K/2⌋ and K, averaging the paired changes across seeds 1, 3 and 7.
All K draws contribute to the predictor. For the two scalar diagnostics
only, split each trace into its first and last ⌊K/2⌋ entries. This
omits the middle observation at odd K and keeps equal half lengths.
Compute the diagnostic SD on those same entries. Report stability
only when both traces have R-hat < 1.01, bulk ESS ≥ 400 and MCSE
≤ 0.001 and the absolute mean paired change is ≤ 0.001. Record
unknown stability for fewer than eight draws or missing repeat chains.
A failing or unknown check leaves stability unresolved. These are
descriptive validation results conditional on the selected length.

Check the saved 100K validation triplets with 64, 256 and 1,024
retained draws. Compare the selected and final steps with independent
rank and lag calculations (absolute 1e−12, relative 1e−11). Preserve
every previous choice and check that later draws cannot affect an
earlier step. No new fits or test access enter this comparison.

At `4757f2f`, the [short](#selecting-profiles-for-a-locked-replay),
[medium](math/streaming-bayes.md#observations-on-movielens-100k) and
[long](math/streaming-bayes.md#burn-in-and-length-observations) 100K
validation traces gave the following results. The 64-draw minimum
was also its final step. Δ is the signed average change from ⌊K/2⌋
to K across the three training seeds. R-hat and bulk ESS below are
for individual-draw RMSE. The pass column uses both traces and Δ.

| Burn-in | Step | K | Selection | RMSE on seeds 3 and 7 | Δ | R-hat | Bulk ESS | Pass |
|---:|---:|---:|---|---:|---:|---:|---:|:---:|
| 64 | 128 | 64 | Minimum and last | 0.916187 | −0.005997 | 1.3764 | 6.6 | No |
| 64 | 314 | 250 | Minimum | 0.909457 | −0.003005 | 1.0326 | 47.0 | No |
| 64 | 320 | 256 | Last | 0.909364 | −0.003013 | 1.0301 | 50.8 | No |
| 128 | 676 | 548 | Minimum | 0.907042 | −0.002477 | 1.0246 | 251.5 | No |
| 128 | 1152 | 1024 | Last | 0.905994 | −0.000655 | 1.0021 | 553.6 | Yes |

For the longest run, moving from 548 to 1,024 retained draws increased
seed-1 RMSE by 0.000517 but reduced RMSE on seeds 3 and 7 by 0.000851
and 0.001244 respectively. Cumulative CPU time through the later
checkpoint was 1.70–1.77 times the earlier cost across the three
runs. The final pass cannot establish stability at the selected
minimum. Keep the earlier choice and flag it for review before a
larger search. These nested prefixes share draws and validation rows.

Sorted insertion ranks, an independent inverse normal function and
direct lag products reproduced all 40 diagnostic values within the
specified tolerances. The archived 13-run selection matched the prior
output exactly after removing `gibbs_checks`. The selection and the
per-split reports carry the same primary-validation diagnostics,
including when a reported split is the replication. A separate
5,000-rating synthetic workflow verified this for steps 125 and 128
after the Git freeze, 15 fits on each split and 30,000 draws per
report. Both reports preserved both failed checks.

### Repeating the timing assessment

Freeze the seed-1 choices before test scoring. For each chosen deadline
and method, record the wall time to the **same step** on seeds 3 and 7
if the candidate was a finalist. The timing includes validation on
the same split after every reported step. Count a repeat as on time
exactly when its cumulative time at that step is at most the deadline.
Report both times, including overruns. A screened candidate without
repeat curves has unknown repeatability. A missing seed-1 choice stays
missing. Do not select a different step on repeats or drop a late run.
These two observations describe timing variability. They cannot certify
a probability of meeting the deadline.

For each split report a separate descriptive frontier of all distinct
locked profiles. Its coordinates are mean test RMSE, median elapsed
seconds through prediction and metrics, and maximum process peak RSS
over the five fresh seeds. Median CPU seconds and individual runs are
also reported. Use ordinary componentwise dominance with at least one
strict inequality. This retains tied triples. Confirmation omits
intermediate validation, so these times cannot establish compliance
with validation deadlines. Do not use the test frontier for reselection.

Before using either summary, require unchanged choices on the saved
100K curves and exact timing agreement with direct step lookups.
Exercise equality, a late repeat and absent repeats separately.
Check the frontier against exhaustive pairwise comparisons and
verify the complete reporting path on both synthetic splits.

At `abb60bf` the saved 13 curves from `9a6143b` reproduced every field
of the original selection after excluding the new timing diagnostics.
All 15 deadline choices and three quality choices were unchanged.
The five seed-1 first-hit or censoring times matched direct scans.
The table reports validation seconds to the chosen 60-second step.
All longer deadlines picked those same steps.

| 100K profile | Step | Seed 1 | Seed 3 | Seed 7 | Seed-1 RMSE |
|---|---:|---:|---:|---:|---:|
| Rating-order SVD++ | 12 | 13.855 | — | — | 0.908216 |
| Grouped CB | 15 | 3.465 | 3.226 | 3.209 | 0.907585 |
| Bayesian MF | 128 | 16.771 | 15.883 | 16.505 | 0.915043 |

The two missing SVD++ timings are unknown because the deadline choice
was outside the finalist list. Timings for grouped SVD++ cannot replace
them. The Bayesian profile completed within 60 seconds on every seed
but never reached the 0.910012 seed-1 target on its selection run.
Its observed 16.771 seconds at termination count as a censored time.
These are development checks on the laptop, separate from the earlier
`74d7d4c` run. They establish neither repeatability at a tight deadline
nor a winner on unseen ratings.

The confirmation check used 5,000 synthetic ratings, three profiles
and 30 fresh processes across two splits. Each report used 30,000
paired draws. Independent calculations from the individual files
reproduced the five-seed coordinates and exhaustive pairwise dominance
recovered both reported frontiers. The synthetic runtime and memory
measurements have no bearing on the ranking of the MovieLens models.

### Memory check for paired comparisons

Load one residual vector per method and seed, reduce it to per-user
squared errors, then release it before loading the next. The order of
ratings, user groups, seeds and bootstrap draws must stay fixed. Check
the three pairwise point estimates and interval endpoints against the
resident implementation at `b8470fc` to absolute tolerance 1e-12.
Use the fixed 100K validation replays above with seeds 3 and 7 for the
full 30,000 draws. Separately measure fresh-process peak RSS with 15
deterministic synthetic residual vectors on the 20M validation user
IDs (split 2909, 128 draws). Require a lower peak with the same results.
This second check measures memory only.

The six refits reproduced their validation RMSEs exactly. The resident
and streamed analyses returned identical per-seed differences, means
and interval endpoints in both checks. The user bootstrap on the
10,000 validation rows gave the following diagnostic contrasts.

| First minus second | Mean RMSE difference | Adjusted interval |
|---|---:|---:|
| SVD++ − CB | 0.002467 | [0.000412, 0.004483] |
| SVD++ − Bayesian MF | 0.000860 | [−0.005635, 0.007256] |
| CB − Bayesian MF | −0.001608 | [−0.007875, 0.004443] |

Even the lower endpoint for SVD++ minus CB falls below the 0.001
margin. These intervals condition on two seeds and reused validation
rows. They support no confirmatory decision.

For the capacity check, load the 2,000,026 ordered validation user IDs
as an int32 array in each fresh single-threaded Python process. Generate
one float64 vector per training seed s listed for confirmation and
method index j (SVD++, CB, Bayesian MF in that order, starting at zero)
with `np.random.default_rng(s + 1000*j).normal(size=len(users))`.
Fill three preallocated five-row matrices for the resident reference.
For `scripts.paired_rmse.streamed_contrasts`, generate each vector on
request. Use bootstrap seed 619 for both. Linux peak RSS fell from
345,720 to 109,092 KiB (68.4%). Across M models, S seeds, R ratings
and U observed users, residual storage falls from MSR to R values
alongside the same MSU sums. The reduction concerns analysis only.

### Charging the large-release search

Use one private directory per release. Store the three reference
profiles as `references/{svd,cb,bayes}.json` and the unmodified
`--allowance` output as `allowance.json`. Use the same clean code
revision, native binary and CPU throughout calibration and search.
Publish the ordered list for each stage before running it. Keep
`plan.json` as a JSON array with one object per fit. Each object has
exactly `method`, `seed` and `trial` (the complete trial object as
emitted by the profiler). Begin with the original seed-1 SVD++ control.
Append new stages without changing the order or content of the earlier
ones. A finalist's seeds 3 and 7 must follow its seed-1 fit.

Run `python -m scripts.screen next --root "$root"` once per attempt
within the agreed allocation. The driver locks the ledger and checks
the prior plan prefixes against their recorded lengths and digests.
Each digest covers the allowance and all entries announced before
that attempt. A failed trial consumes CPU and leaves the plan position
unchanged. The next fit is at the zero-based position equal to the
number of successes. The per-family index counts successful fits
in that family, including additional seeds. For each family start from
the common allowance in microseconds rounded down and apply the same
one-second reserve and child CPU accounting as in the 1M screen.

Before confirmation, replay the whole ledger. For each successful
attempt check the curve bytes, measured CPU against the charge, method,
seed, full settings and reference context. Group by method and complete
settings in seed-1 order. Require a completed plan and the usual seed
checks. An incomplete search can be reported separately. It cannot
silently drop an expensive trial or open the test set. Hashes establish
consistency with the recorded evidence. External review of the
published plan, allocation and logs remains necessary.

## Committed confirmation and paired reports

Keep the references, allowance, plan, ledger, logs and curves for each
release together. The confirmation proposal derives the same ordered
groups as the exploratory index directly from successful ledger entries.
The separate index cannot override this order. Review convergence and
open boundaries before accepting the proposal. Keep raw ratings,
per-row residuals and working files out of Git.

After review, serialize `scripts.confirm.proposal(Path(root))` as JSON
at `configs/experiments/scale-<dataset>-confirmation.json`. Commit it
with the reviewed search record on the measured revision, keeping
training code and dependencies unchanged. No confirmation file has
been issued in the preparation checks. Each invocation verifies
the clean checkout, committed proposal against the original evidence,
source ancestry, unchanged code, sampler version, native binary and
CPU affinity. Verify host identity and allocation separately. The
registry check covers the release and the requested row order.

In an allocated window run exactly one profile, seed and split per
process. The arguments below illustrate profile index zero on the
primary split. Use the same profile indices and seeds on both splits.
A new output directory is required for every fit. A failed attempt
may leave an incomplete directory. Preserve that attempt and reconcile
its cost before retrying. Each successful fit stores signed float64
errors (prediction minus rating) in row order and publishes the JSON
record last. Confirmation times include prediction and metrics and
are separate from the seed-1 validation deadlines.

```sh
taskset -c "$CPU" python -m scripts.confirm ml32m "$root" 2909 0 101
# After completing all profiles and all five seeds for this split
python -m scripts.report_confirmation ml32m "$root" 2909
```

Generate each split report on the frozen checkout. A report verifies
the exact profile, seed, split, ordered test indices, residual digest
and five metrics for every run. It draws users once per bootstrap
replicate across all distinct profiles. Taking any subset of the
profile columns leaves the same user multiplicities and denominators,
so a repeated profile can serve several deadlines without refitting
or redrawing. Adjust intervals within each comparison separately.
For a reversed contrast [L,H] becomes [−H,−L]. Only 32M split 2909
has a confirmatory quality decision. A margin exactly equal to 0.001
or a win over just one competitor leaves the decision unresolved.
Budget comparisons, the 20M results and split 4153 are descriptive.

An isolated Git fixture with 203 synthetic ratings and synthetic
selection curves exercised seven distinct replay profiles, five
fresh seeds and both splits. All 70 fits completed. Both reports used
30,000 draws. Separate tests check all three models against direct
prediction, mismatched evidence, altered code, reordered residuals,
missed deadlines, reversed contrasts and the strict margin. This
exercises the procedure without scoring a MovieLens test set.

A second isolated workflow check used 5,000 synthetic ratings,
three reference fits and an artificial extra 45 CPU seconds per
reference to leave room for process startup. The first stage announced
three seed-1 fits, the next added six finalist fits. Replaying all nine
charges produced three distinct profiles. Both splits completed 15
confirmation fits and three pairwise comparisons with 30,000 draws.
These synthetic timings do not set a MovieLens allowance. The
[ledger tests](../tests/unit/test_confirmation.py) separately exercise
an unsuccessful attempt, altered plans, partial searches, undercharging
and exhaustion of the common budget.
