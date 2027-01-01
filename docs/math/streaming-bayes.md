# Posterior predictions with bounded draw storage

The two nonzero features of a rating are its user u and item U+i. For
Gibbs draw t the raw prediction is

    f_t(u,i) = w0_t + w_t[u] + w_t[U+i] + V_t[u] · V_t[U+i].

For T iterations and S retained draws discard the first B = T − S.
On a fixed validation vector initialize A_0 = 0 and add the current
raw prediction to A after each subsequent draw. At prefix k the
predictor is A_k / k. Induction gives A_k = Σ_{t=B+1}^{B+k} f_t.
Linearity of expectation justifies averaging the scores. Averaging each
factor separately would omit posterior covariance. Clip the mean only
when computing rating errors. Clipping individual draws can change it.

The usual predictor stores S sets of 1 + (U+I)(1+rank) doubles.
For validation we ask the sampler to store only its last draw and keep a
running sum for the validation rows. Storage for retained parameters and
the sum is therefore 8[1 + (U+I)(1+rank) + N_valid] bytes, excluding
sampler state, sparse matrices, prediction temporaries and diagnostics.
This is an accounting identity, not a bound on process RSS. A summed
validation vector cannot predict new pairs. Use the retained model or
replay the frozen chain for new targets. No test scoring during tuning.

## Acceptance before use

With myFM 0.4.0, match the training features, grouping, priors, number
of iterations and random seed. Require exactly T ordered callbacks.
Compare every retained prefix on small fixtures with an independent
two-feature calculation from all stored draws and with a separately fit
prefix, including zero burn-in and one retained draw. Require absolute
raw score error at most 1e−12 and absolute clipped RMSE error at most
1e−12. Check a case where early clipping would fail.

On MovieLens 100K split 1103, seed 1, use rank 32, T = 128 and S = 64.
Compare final raw validation scores and clipped RMSE with the original
stored predictor under the same thresholds. Report memory from fresh
processes separately. A one-off observation supports no speed claim.

## Result

At `f7edd6a` the small fixtures passed, including every retained prefix
of four chains. Run `pytest -q tests/unit/test_stream_bayes.py` with
the comparison extra installed. For the 100K check run
`BayesianTrial().fit(model, train, design(train))` with
`model = BayesianTrial().model(1)` and compare
`model.predict(design(validation))` against
`posterior_mean(BayesianTrial(), train, validation, 1)` in
`scripts.stream_bayes`. Use the split above and one process per variant.

All 10,000 raw validation scores were bitwise identical on the U300.
Their float64 SHA-256 was
`74ef28f1978a2efdb45b113644aa22ee44e328266ad2bc5f5e26db4ed045a0cc`.
Clipped RMSE was 0.9150433431603605 in both cases. The full predictor
held 44,352,512 bytes of draw parameters. The streamed version retained
693,008 bytes plus 80,000 bytes for the sum.

| Variant | Peak process RSS (MiB) | Fit through validation (s) |
|---|---:|---:|
| Stored | 302.65 | 20.82 |
| Streamed | 261.51 | 22.54 |

This single pair used one pinned logical CPU under shared load. Peak RSS
was 13.6% lower. Elapsed time was higher. The streamed path targets
memory-constrained validation, with no inference speed claim.

## Chain-length diagnostic

The 100K seed-1 reference reached its minimum at the last draw. Before
changing any search profile, run three independent seed streams (1, 3,
7) at the same rank 32 and default priors, split 1103. Discard 64 draws
and retain 256. Evaluate cumulative clipped validation RMSE after 64,
128 and 256 retained draws. Verify the seed-1 first 64 against the
previous curve. Compare means of the three per-chain RMSEs, sample SD
and paired changes. The longer chain contains the shorter prefixes.
Do not count prefixes as independent replicates or use these results
to select a 100K profile.

Monitor the raw score mean and raw RMSE of each **individual** draw on
the fixed validation rows. Running averages are unsuitable as stationary
traces. For each prefix split every chain into halves. Use the maximum of
rank-normalized and folded rank-normalized split R-hat, bulk effective
sample size (ESS), raw mean ESS and Monte Carlo standard error (MCSE)
of the mean of each scalar trace. These two summaries cannot diagnose
every latent coordinate or certify posterior convergence. Their MCSE
does not measure uncertainty in the RMSE of the averaged predictor.

Call the final prefix stable on these checks only if both summaries
have R-hat below 1.01, bulk ESS at least 400, MCSE at most 0.001 stars
and the absolute mean paired RMSE change from 128 to 256 draws is at
most 0.001. Any failure leaves the boundary open. A diagnostic pass
does not identify the best rank or prior. No test access.

### Estimator and verification

Follow the [Stan diagnostic definitions](https://mc-stan.org/docs/reference-manual/analysis.html)
with the symmetric [Blom plotting positions used by ArviZ](https://github.com/arviz-devs/arviz/blob/v0.22.0/arviz/stats/diagnostics.py#L471-L511).
For M half-chains of length n, W is the mean within-chain sample
variance and V = (1−1/n) W + Var(chain means), using sample variance
for the second term. R-hat is √(V/W). Apply it to normal quantiles
of (rank−3/8)/(Mn+1/4) using pooled average ranks. Repeat on absolute
deviations from the pooled median and report the larger result.

For lag t, center each half-chain on its own mean. Sum products of
centered values t places apart and divide by n. Padding each chain
to 2n before transforming prevents wrap-around for lags below n.
The inverse transform of the squared Fourier magnitudes then gives
these same product sums. Let C(t) be the mean resulting autocovariance.
Set ρ(0) = 1 and ρ(t) = 1 − (W−C(t))/V for t > 0. Pair consecutive
lags starting at zero, discard any unpaired last lag, stop before the
first nonpositive pair and take cumulative minima of the positive
pairs. For their sum P use ESS = Mn / max(1, 2P−1). The cap at Mn
declines any variance reduction from negative autocorrelation. Compute
bulk ESS on normal ranks and mean ESS on the original series. MCSE is
the pooled sample SD divided by the square root of mean ESS. A zero
within-chain variance is an error, never a convergence pass.

The [tests](../../tests/unit/test_chain_diagnostics.py) recompute ranks
by counting, use a separate inverse normal function and enumerate lagged
products directly, including tied values and an odd half-chain length.
They also exercise chain location shifts, unequal scales and mismatched
or repeated runs.

```sh
out=artifacts/benchmarks/chain-100k
mkdir "$out" || exit 1
for seed in 1 3 7; do
    taskset -c "$CPU" python -m scripts.profile_models ml100k bayes --curve --seed "$seed" \
        --overrides '{"iterations":320,"retained":256}' > "$out/$seed.json" || exit 1
done
python -m scripts.chain_diagnostics "$out/1.json" "$out/3.json" "$out/7.json"
```

### Observations on MovieLens 100K

Revision `40a546e`, one pinned U300 CPU, one process at a time.
All 64 original seed-1 validation errors and both predictive traces
matched the corresponding prefix exactly. The three full runs consumed
114.37 CPU seconds in total through final prediction, excluding imports,
data loading and splitting. Peak process RSS was 262.02 MiB.

| Retained | Seed 1 | Seed 3 | Seed 7 | Mean RMSE | Seed SD |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.915043 | 0.915923 | 0.916450 | 0.915806 | 0.000711 |
| 128 | 0.910814 | 0.911956 | 0.913109 | 0.911960 | 0.001147 |
| 256 | 0.908112 | 0.908757 | 0.909971 | 0.908947 | 0.000944 |

| Trace | Retained | R-hat | Bulk ESS | Mean ESS | MCSE |
|---|---:|---:|---:|---:|---:|
| Draw mean | 64 | 1.1061 | 21.8 | 21.1 | 0.001298 |
| Draw mean | 128 | 1.0283 | 105.7 | 106.0 | 0.000574 |
| Draw mean | 256 | 1.0051 | 304.5 | 300.7 | 0.000358 |
| Draw RMSE | 64 | 1.3764 | 6.6 | 6.8 | 0.003972 |
| Draw RMSE | 128 | 1.1690 | 12.3 | 11.5 | 0.002856 |
| Draw RMSE | 256 | 1.0301 | 50.8 | 42.2 | 0.001282 |

**The stability rule fails.** The final doubling improved every seed by
0.00270 to 0.00320 RMSE, averaging 0.00301. Both bulk ESS values remain
below 400. The individual-draw RMSE also misses the R-hat and MCSE
thresholds. Treat the MCSE estimates as provisional while mixing is
poor. The reference was still improving appreciably. Vary burn-in and
chain length separately within the subsequent search allowance.

## Sparse input capacity

The regression design has two ones in each row, at columns u and U+i.
For n ratings with 32-bit column indices and offsets the CSR table needs
16n bytes of double values, 8n of column indices and 4(n+1) of offsets.
Thus a training and validation pair requires 28(n+m)+8 bytes. The
training response passed to the sampler costs another 8n. These payloads
exclude source rows, permutations, cached selections and sampler state.

For a selected split the existing path also caches both selected ID arrays
(8 bytes per row), creates 64-bit offsets before narrowing them and casts
training ratings to double before myFM 0.4.0 does its own double conversion.
Gather the two IDs directly into their final slots, emit int32 offsets
only when representable and let the regressor convert its input once.
Since 0 ≤ u < U and 0 ≤ i < I, the columns are strictly increasing in
each row and disjoint. Check the source indices and bounds before access.
Keep the exact order, including repeated pairs. No changes to the sampler.

Before activation compare on 1M split 1103 and 20M split 2909. Require
byte-identical CSR values, indices, offsets and converted training response
and lower peak RSS through input preparation in separate fresh processes.
Measure the training matrix construction separately using a fresh selection
without cached IDs for each kernel. Apply the study's paired timing rule
for any speed claim. Compare the 100K seed-1 streamed reference to the
recorded raw hash and all 64 retained validation points. Report matrix
preparation separately from Gibbs training and stored draw capacity.

### Paired results and storage implications

On U300 CPU 1, compare `a9a3384` with `b8b06d2` in fresh processes.
Import myFM, instantiate the seed-1 reference regressor, load and
split, then call `design` on validation and training, in that order.
Run the regressor's `_process_y` on the former double-cast response
or the new unconverted response respectively. Read process peak RSS
immediately after conversion, before hashing. The dtype, byte count and
SHA-256 of all seven arrays matched on each release. The training splits
also had identical row hashes. No sampling enters this measurement.

| Release | Training / validation rows | CSR pair + response (bytes) | Old peak MiB | New peak MiB |
|---|---:|---:|---:|---:|
| 1M | 800,193 / 100,020 | 31,607,516 | 308.93 | 296.05 |
| 20M | 16,001,072 / 2,000,026 | 632,039,328 | 1571.61 | 1288.74 |

Run `python -m scripts.benchmark_blocks --design ml20m` or substitute
`ml1m` for the training matrix alone. See the [complete paired
timings](../design-timings.csv). Times are medians in milliseconds
for ten measured pairs after two warmup pairs. Ratios summarize
within-pair wall times with paired 95% bootstrap intervals. The
last column covers both kernels in the same process.

| Release | Original wall / CPU | Direct wall / CPU | Direct / original | Load range | Peak MiB |
|---|---:|---:|---:|---:|---:|
| 1M | 69.20 / 66.53 | 85.92 / 78.55 | 1.1721 [0.9007, 1.3689] | 15.14–15.24 | 289.41 |
| 20M | 2432.40 / 2266.42 | 1968.99 / 1846.37 | 0.7747 [0.6782, 0.9149] | 13.44–15.99 | 1236.45 |

All pairs completed and reproduced the original CSR hashes. The 1M
median was slower and the interval includes parity. Only 20M passed
the speed rule. Keep the direct path for its lower observed peak on
both releases. This one-time cost says little about total fitting time.

For 20M, U+I = 165,237. The following **calculated** decimal GB include
only retained parameter values in the stored column, or one draw and
the running validation sum in the streamed column.

| Rank | Retained | Stored GB | Streamed GB |
|---:|---:|---:|---:|
| 32 | 64 | 2.792 | 0.060 |
| 32 | 512 | 22.335 | 0.060 |
| 96 | 256 | 32.825 | 0.144 |
| 256 | 256 | 86.970 | 0.356 |

The last three stored predictors exceed 20 GB even without any other
allocations. Do not construct them under the project cap. Streaming
avoids this term when the target rows are fixed. It cannot provide a
resident model of the same size for arbitrary future requests.

The streamed 100K replay at `b8b06d2` matched all 64 retained RMSE,
draw-mean and draw-RMSE values from `74d7d4c` exactly and reproduced
the raw score SHA-256 above. The input optimization changed no observed
prediction on this check.

### Sampler capacity check

Run exactly one complete Gibbs sweep with rank 32 and seed 1 using the
streamed path, no burn-in, one retained draw. Use 1M then 20M on the
same splits as above. Use one pinned logical CPU, an isolated process,
no swap and a local cgroup ceiling of 6,000,000,000 bytes or less.
Stop on failure and report missing results. Verify the input, split,
iteration count and finite predictions. Record peak RSS, the cgroup
peak and CPU time, including a full validation pass. Do not rank
models, select settings or extrapolate a fit time from one draw.
This checks initial workspace demand. It cannot certify memory at
larger rank or after long chains.

```sh
taskset -c "$CPU" python -m scripts.profile_models ml20m bayes --curve \
    --overrides '{"iterations":1,"retained":1}'
```

### One-sweep observations

Both runs completed at `bae20b5` on U300 CPU 1, myFM 0.4.0, with
6 GB per service, no swap and a 180-second wall limit. Each returned
one finite validation checkpoint. An independent check read the three
NPY arrays, matched their hashes and counted training coverage by
histogram. Replaying missing-ID promotions in permutation order moved
26 and 862 rows into training respectively. Both ordered training and
validation hashes matched the runs.

| Release | Training / validation rows | CPU s | Wall s | Peak RSS MiB | Service peak |
|---|---:|---:|---:|---:|---:|
| 1M | 800,193 / 100,020 | 4.91 | 5.38 | 400.63 | 268.2 MiB |
| 20M | 16,001,072 / 2,000,026 | 98.76 | 103.32 | 3303.04 | 2.8 GiB |

CPU and wall time start with the split resident and include construction,
sampling and validation. Both peaks cover the entire invocation. The
service peak is the rounded systemd memory charge. Shared mapped pages
can be resident in this process while charged elsewhere. Treat these
two peaks separately. The larger RSS observation is 3.46 decimal GB.
One sweep fits locally. Neither this run nor the retained-draw arithmetic
establishes that a complete high-rank chain fits the project-wide cap.

### Extension to 32M

At `4b7d98a` the one-sweep check on 32M split 2909 used the
same CPU, rank, seed, sampler, 6 GB ceiling and a 360 s wall limit.
Training and validation took 215.86 CPU seconds and 285.22 wall seconds
with the split resident. Peak process RSS was 4,888.94 MiB (5.13 GB).
The service peaked at 4.7 GiB with no swap. One finite validation
point was returned. Recomputing training coverage by histogram and
replaying the 4,248 promotions independently reproduced both ordered
row hashes for 25,604,411 training and 3,200,020 validation rows.
The different native builds and shared laptop load preclude treating
the two release timings as a controlled scaling comparison.

For 32M split 2909, U+I = 285,380. At rank 32 the 256 stored
draws alone occupy 19,287,123,968 bytes. The training CSR passed
to the fit remains live and occupies 28 × 25,604,411 + 4 =
716,923,512 bytes. Together they exceed the 20 GB cap by
4,047,480 bytes before counting responses or sampler workspace.
Avoid a stored fit even at this rank. For 256 draws at ranks
96 and 256 the parameters alone would consume 56.69 and 150.21 GB.

With a fixed validation target, one retained draw and the running
sum instead occupy 100,940,488 bytes at rank 32, 247,055,048 at
rank 96 and 612,341,448 at rank 256. These figures cover only the
two named allocations. They cannot establish a full-fit peak.

## Separating burn-in and averaging length

The 256-draw diagnostic failed. Repeat the 100K diagnostic with the
same three seeds, split, priors and rank, now discarding 128 draws and
retaining 1,024. Check that the raw individual-draw means and RMSEs at
absolute iterations 129 through 320 reproduce the earlier runs exactly.
They exclude the running average and must be invariant to the decision
to drop additional draws from it.

At total iteration 320 compare the old 256-draw predictor with the new
192-draw predictor. They use the same sampler trajectory and sweep count.
At 256 retained draws also compare B=64 with B=128, explicitly charging
the additional 64 sweeps. These paired differences describe these
prefixes only. For B=128 report the 256, 512 and 1,024 retained prefixes
and apply the same stability thresholds to the last doubling. Use
`--overrides '{"iterations":1152,"retained":1024}'` in the previous
command and pass `--prefixes 192 256 512 1024` to the diagnostic.
Keep the 1M search list fixed regardless of this outcome. Use only
training and validation for this local procedural check.

### Burn-in and length observations

At `5da248b` all 192 overlapping draw means and draw RMSEs per seed
matched the earlier chains exactly. The new fits used a total of
385.21 CPU seconds through final validation on U300 CPU 1.
Peak process RSS was 262.74 MiB. The first row below is the original
B=64 reference at `40a546e`. All other rows use B=128.

| Sweeps | Retained | Seed 1 | Seed 3 | Seed 7 | Mean RMSE | Seed SD |
|---:|---:|---:|---:|---:|---:|---:|
| 320 | 256 | 0.908112 | 0.908757 | 0.909971 | 0.908947 | 0.000944 |
| 320 | 192 | 0.909739 | 0.910162 | 0.911539 | 0.910480 | 0.000941 |
| 384 | 256 | 0.908266 | 0.908912 | 0.910329 | 0.909169 | 0.001055 |
| 640 | 512 | 0.905216 | 0.907016 | 0.907251 | 0.906494 | 0.001113 |
| 1152 | 1024 | 0.905531 | 0.906134 | 0.905854 | 0.905840 | 0.000302 |

| Trace | Retained | R-hat | Bulk ESS | Mean ESS | MCSE |
|---|---:|---:|---:|---:|---:|
| Draw mean | 192 | 1.0044 | 283.2 | 275.5 | 0.000378 |
| Draw mean | 256 | 0.9998 | 359.5 | 351.9 | 0.000337 |
| Draw mean | 512 | 1.0148 | 419.0 | 416.6 | 0.000319 |
| Draw mean | 1024 | 1.0025 | 769.5 | 767.0 | 0.000234 |
| Draw RMSE | 192 | 1.0090 | 186.1 | 185.8 | 0.000459 |
| Draw RMSE | 256 | 1.0017 | 251.5 | 250.9 | 0.000395 |
| Draw RMSE | 512 | 1.0216 | 232.8 | 228.0 | 0.000412 |
| Draw RMSE | 1024 | 1.0021 | 553.6 | 554.5 | 0.000269 |

Dropping 64 more draws increased RMSE for all three seeds. The mean
increase was 0.001533 at 320 total sweeps and 0.000222 at 256 retained
draws. At B=128 the last doubling changed the three RMSEs by +0.000315,
−0.000882 and −0.001396, averaging −0.000655. Both traces pass all
three diagnostic thresholds at 1,024 retained draws and the mean
change passes the 0.001 rule. Neither trace passed every threshold
at 512. The 1,024 result describes stability of two scalar summaries
on this split. It establishes neither convergence of every parameter
nor a winner at equal cost.

An independent check used sorted insertion positions for average ranks,
the standard library inverse normal and direct lagged products in place
of FFTs. All 32 reported diagnostic values agreed at relative tolerance
1e−11 and absolute tolerance 1e−12 before rounding.

## Alternative storage for paired features

Consider replacing the training CSR matrix with two myFM 0.4.0
relation blocks. Each maps the ordered training IDs to rows of an
identity matrix of size U or I. Expanding the blocks gives exactly
[e_u, e_i] at every row, including repeated pairs. With user columns
first and unchanged grouping, the predictor and Gaussian likelihood
as functions of the parameters are identical. This argument makes
no claim about floating-point accumulation or random draws inside
the two samplers.

Compare both representations on the eight-row shared-history fixture
at rank 3 and on 100K split 1103 at rank 32, seeds 1, 3 and 7, default
priors. Require identical expanded design arrays. Check every draw
of eight sweeps against the ordinary CSR fit, using the same validation
CSR to score both. Require maximum absolute differences in parameters,
raw scores and clipped prefix RMSE at most 1e−10. Compare each draw's
scores separately with the explicit biased dot product. If this
fails, retain CSR and stop the substitution experiment. If it passes,
repeat the score check over a 128-sweep chain with 64 discarded draws
before considering paired performance measurements. Short-chain
agreement cannot certify equivalence of long trajectories.

At `dacb739` the expanded matrices were byte-identical in both tests.
Over eight sweeps the largest absolute parameter difference was
3.11e−15, the largest raw score difference 5.33e−15 and the largest
clipped prefix RMSE difference 4.45e−16 or less. All explicit dot
product checks passed. Over 128 sweeps on 100K the maxima for the
raw scores were 1.25e−13, 9.86e−14 and 1.12e−13 or less for seeds
1, 3 and 7 respectively. The maximum prefix RMSE difference remained
below 2.23e−16. Both checks passed with finite scores.

### Timing protocol for the two encodings

If the 128-sweep check passes, measure split 1103 on 100K (eight
sweeps) and 1M (one sweep) at rank 32 and seed 1. This is a workload
check. Neither arm estimates a converged model. On one CPU start
from the same selected training rows with no ID caches. Include
model creation, feature construction, training and the last draw's
raw predictions on a resident validation CSR. Keep one draw and
disable callback diagnostics in both arms. Exclude hashing. Require
maximum absolute score difference ≤ 1e−10 in every pair. Use the
study's balanced warmups, ten measured pairs and speed threshold
for each release. The combined peak RSS cannot establish a memory
advantage for either arm. A change to the default training code
would also require long-chain validation and full-size measurements.

### Paired representation results

Run `python -m scripts.benchmark_blocks --relations ml100k` and
substitute `ml1m` for the larger release. At `39d2b21` on U300 CPU 1
all [pairs](../relation-timings.csv) passed the raw score check. The
first two timing columns give separate medians in milliseconds. Ratios
and 95% bootstrap intervals use within-pair wall times.

| Release | CSR wall / CPU | Blocks wall / CPU | Blocks / CSR | Load | Peak MiB | Max score error |
|---|---:|---:|---:|---:|---:|---:|
| 100K | 1021.94 / 942.98 | 1157.81 / 1075.45 | 1.1178 [1.0672, 1.1708] | 20.45–22.59 | 261.30 | 2.66e−15 |
| 1M | 3771.85 / 3310.24 | 2864.53 / 2558.41 | 0.7754 [0.7469, 0.8418] | 20.63–22.38 | 402.73 | 3.55e−15 |

The eight-sweep 100K workload was slower with blocks. The one-sweep
1M workload passed the timing threshold with a median reduction of
22.5%. Both release and sweep count changed, so the two ratios alone
cannot identify a size effect. Measure 100K again with one sweep,
keeping all other settings and checks fixed. Keep CSR as the reference.

The matched one-sweep control at `9c78b58` used
`--relations ml100k --sweeps 1`. Median wall / CPU times in milliseconds
were 199.96 / 171.51 for CSR and 225.34 / 193.84 for blocks. The paired
ratio was 1.1538 [1.1079, 1.2252], maximum raw score error 8.88e−16,
load 22.29–22.99 and peak RSS 261.80 MiB. The direction still differs
between releases at one sweep. Dataset dimensions, sparsity and locality
also differ. The benefit on 1M merits testing on longer fits before
switching representations. No general training speedup follows.

## Two-feature scoring of a Gibbs draw

Each target row has a one at u and a one at U+i. The factorization
machine interaction per coordinate is

    ((x + y)² − x² − y²)/2 = xy

for the two active factors x and y. Hence the [native pair
scorer](validation-context.md) can evaluate the biased dot product
directly. The sampler still receives the identical training CSR.
Changing the sum changes rounding. Each raw prediction and each
prefix mean must agree with myFM to 1e−12 absolute error. Require
the same bound on clipped prefix RMSE. The clipping map is
1-Lipschitz and the reverse triangle inequality bounds the change in
RMSE by the largest score error. Use independent scalar products
on a repeated-pair fixture at every study rank. Test a complete
100K reference chain (split 1103, seed 1) before timing.

Compare one fixed rank-32 draw after the first sweep, seed 1, on
100K and 1M split 1103. Prepare the validation CSR and the two
validation ID vectors once. Time each myFM call against the entire
native call including access to the draw and conversion from column
to row major. Use two warmups and ten balanced pairs as in the
[study protocol](../scaling-study.md). Require finite, repeatable
outputs and the raw error bound on every call. This isolates only
prediction per draw. Keep the existing default during this check.

All six fixture ranks passed. For the 100K reference use a callback
on iterations 65–128, calling both scorers on each draw and updating
separate float64 sums. Compare their means after each addition. The
myFM path reproduced the reference SHA-256 above. Over all 64 draws
the maximum differences were 8.89e−15 or less for raw scores, 7.11e−15
for their running means and 2.23e−16 for clipped RMSE. The final raw
hashes differed, as expected from the changed reduction.

### Paired draw timings

At `5b15188` on U300 CPU 1, use `python -m scripts.benchmark_blocks
--draw ml100k` and repeat with `ml1m`. The [measurements](../draw-timings.csv)
give individual calls, including both warmup pairs. The table shows
medians in milliseconds and the paired wall-time ratio with its 95%
bootstrap interval. RSS covers the whole process including the fit.

| Release | myFM wall / CPU | Native wall / CPU | Native / myFM | Load | Peak MiB | Max raw error |
|---|---:|---:|---:|---:|---:|---:|
| 100K | 4.85 / 4.84 | 0.53 / 0.54 | 0.1038 [0.0918, 0.1161] | 26.53 | 259.49 | 5.33e−15 |
| 1M | 127.35 / 80.51 | 18.34 / 12.89 | 0.1333 [0.1013, 0.1805] | 25.92–26.09 | 395.61 | 8.00e−15 |

Both comparisons passed the timing threshold with no failed pairs.
This is the time to score one draw on resident targets. Sweeps and
other costs still enter every full fit. No speedup for complete fits
or larger releases follows from these ratios.

Before using the pair scorer in streamed validation and confirmation,
compare every raw draw, prefix mean and clipped prefix RMSE to a
separate myFM fit. Use the same error bounds as above on 100K
(128 sweeps, last 64) and 1M (eight sweeps, last four), rank 32,
split 1103 and seed 1. Check other ranks on the repeated-pair
fixture. Retain the stored predictor as an independent reference.

### Integrated replay

In separate processes, fit the stored model, call each retained
sample's `predict_score` on the validation CSR, then refit with
`posterior_mean` and compare at every callback. The stored 100K
mean matched the original hash. The native mean matched the preceding
native callback check bit for bit. The table gives upper bounds on
the observed maxima against the stored path.

| Release | Prefixes | Raw draw | Running mean | Clipped RMSE |
|---|---:|---:|---:|---:|
| 100K | 64 | 8.89e−15 | 7.11e−15 | 2.23e−16 |
| 1M | 4 | 9.77e−15 | 8.89e−15 | 0 |

Both checks passed. Streamed validation and frozen replay now use the
same pair scorer for int32 IDs at the six study ranks. Other inputs
retain the sparse scorer. The training CSR and Gibbs updates are
unchanged. For m target rows, the two ID arrays occupy 8m bytes in
place of 28m+4 for the target CSR. Packing the factors can temporarily
add 8(U+I) × rank bytes per draw. The earlier 32M peak predates this
change. Measure it again before relying on the new path at scale.

Repeating the 32M one-sweep check at `b714b32` matched the sampler,
trial, CPU, extension, input and ordered training and validation hashes
at `4b7d98a`. Both clipped and raw validation RMSE were identical.
The draw mean differed by 8.89e−16 or less. The prediction hashes
differed. Aggregate agreement alone cannot bound individual errors.

The new run took 196.96 CPU seconds and 219.27 wall seconds from the
resident split through validation. Process peak RSS increased from
4,888.94 to 5,051.50 MiB (5.30 GB). The service peaked at 4.8 GiB
without swap under the same 6 GB ceiling. This establishes capacity
for one sweep at rank 32. The two isolated runs under varying shared
load cannot establish an end-to-end speedup or a systematic RSS change.

### Pointwise check and scoring cost on 32M

At split 2909, rank 32, seed 1 and one sweep, reuse the fitted draw
for both scoring paths on every validation row. Require each path to
reproduce its earlier clipped float64 SHA-256 from the separate runs,
in order of scoring method below.

| Scorer | Earlier run | SHA-256 |
|---|---|---|
| myFM | `4b7d98a` | `676c06ca6be66515babbcc1c28b30324cf02c875ed2bf1beb382197fdf8ccf80` |
| Native | `b714b32` | `760534a07752c26fb8d6ce69b739494064121f3754aaa501f1b707ca6a64c8ea` |

Require every raw, clipped and RMSE difference to be at most 1e−12
in absolute value. Check the errors before timing. Then apply the
same paired timing design as on 1M with resident validation inputs.
Time training CSR construction and the fit call separately, once.
The latter includes myFM setup, conversion, one sweep and storage.
Do not interpret it as a steady-state sweep time. Use one pinned
CPU and at most 6 GB without swap. Do not retain predictions on disk.

At `e825d25`, run `python -m scripts.benchmark_blocks --draw ml32m`
on U300 CPU 1. Both clipped hashes above were reproduced. Across
3,200,020 validation pairs the largest absolute difference before and
after clipping was 9.77e−15 or less. Both clipped RMSEs were exactly
0.9442564320810111. The unequal hashes reflect differences within
the numerical tolerance. One draw is insufficient for a quality claim.

Training CSR construction took 2.071 CPU seconds. Fitting with one
sweep took 176.908 CPU seconds. In the [paired measurements](../draw-timings.csv)
median wall / CPU times for prediction in milliseconds were
5041.86 / 4900.57 for myFM and 863.31 / 831.79 for the native scorer.
The paired wall ratio was 0.1754 [0.1478, 0.2021], a median reduction
of 82.5%. All pairs passed. Load ranged from 13.38 to 14.73 and
process peak RSS was 5055.91 MiB. The service used no swap.
These measurements isolate scoring one resident draw. The fit call
dominates this workload even with the original scorer. Its setup and
sampling costs require separate investigation on longer chains.

### Matched eight-sweep check on 1M

Complete the two-by-two comparison of 100K and 1M, one and eight
sweeps, with the missing 1M eight-sweep cell. Keep split 1103, rank
32, seed 1 and default priors. Before timing, retain the first eight
draws from both encodings and compare the intercept, biases, factors
and all raw validation scores at each step. Average the raw scores from
sweep five onward and compare clipped prefix RMSE. Match the last four
CSR scores against the earlier stored-model check on the same release.
Require finite outputs and maximum absolute differences ≤ 1e−10 for
the two encodings, ≤ 1e−12 for the stored CSR replay.

If these checks pass, run the existing
`python -m scripts.benchmark_blocks --relations ml1m --sweeps 8`
on one pinned CPU. Keep the same warmups, ten balanced pairs, final
draw check and timing rule. The timed arms each retain one draw.
The validation matrix is resident in both cases. This tests whether
the earlier timing result survives seven additional sweeps at fixed
size. Neither subtract timings from different sessions to estimate
a per-sweep cost nor use these runs to select a posterior predictor.

The separate correctness check used `BayesianTrial(iterations=8,
retained=8)` and the [benchmark's two fit calls](../../scripts/benchmark_blocks.py)
with `n_kept_samples=8`. Compare each pair of stored draws via
`w0`, `w`, `V` and `predict_score(design(validation), [])`.
For k = 1 to 4, average the raw predictions from iterations 5 to
4+k and clip to [1,5] for RMSE. The maximum absolute differences
were below 8.89e−16 for the intercept, 3.11e−15 for biases, 1.73e−15
for factors, 6.22e−15 for predictions and 1.12e−16 for prefix RMSE.
The last four CSR score vectors matched the earlier stored-model
check exactly. The four-draw validation RMSE was 0.908028031 in both
representations. These short chains check implementation differences.

At `08de8f7` on U300 CPU 1, all [pairs](../relation-timings.csv)
reproduced the final score hashes from that independent fit with a
maximum absolute difference of 6.22e−15 or less between arms. Median
wall / CPU time was 20.348 / 19.402 s for CSR and 13.473 / 12.564 s
for blocks. The median paired wall ratio was 0.6476 with 95% bootstrap
interval [0.6218, 0.6870]. Load ranged from 9.62 to 13.70. Combined
peak RSS was 403.47 MiB. No pairs failed.

The 35.2% paired reduction passes the timing rule. At both tested
lengths the blocks were faster on 1M and slower on 100K. The 1M
advantage persists beyond the first sweep. This comparison still
cannot establish the time or numerical agreement of a complete
reference chain, or performance at 20M and 32M. Keep CSR as the
reference until those checks are available.

### Full-length encoding check on 1M

Use the registered 1M training and validation rows on split 1103.
Compare the same two training designs on seed 1 for the original
128 rank-32 sweeps, with 64 discarded draws and default priors.
This is a numerical development check. Do not select a profile,
score test rows or count either arm toward the workstation search.

First require identical CSR arrays after expanding the two identity
blocks in column order. At every sweep compare intercept, all biases,
all factors and the 100,020 raw validation predictions from the same
validation CSR. Check each arm's raw scores against the native biased
dot product. Reproduce the earlier stored CSR draw scores for steps
5 through 8 to 1e−12. After burn-in compare the two running means of
raw predictions and clipped validation RMSE at every prefix. Retain
only the last draw in each sampler and check its ordinary prediction
against the last callback. Require ordered callbacks, finite results,
and maximum absolute discrepancies ≤ 1e−10 across representations
or ≤ 1e−12 between scorers on one draw. Report maxima with step
numbers. Any failure rules out substitution under this criterion.

Keep one reference trace in local memory. At F = 9,746 features the
128 snapshots of the intercept, biases, factors and raw scores take
8 × 128 × (1 + 33F + 100,020) bytes. Run serially on one pinned CPU
under 3 GB without swap. Do not time these instrumented fits as a
performance comparison. Agreement on this split cannot establish
convergence or equivalence at higher ranks or on larger releases.

Run `python -m scripts.check_relations` from the pinned environment.
At `66876b7` on U300 CPU 1, both designs passed the expansion check.
The 431,758,336-byte trace stayed in memory. Across 128 sweeps the
two chains produced 12,802,560 paired raw scores. Each sampler's
ordinary last-draw prediction matched its final callback exactly.

| Quantity | Maximum absolute difference | Sweep |
|---|---:|---:|
| Intercept | 1.110223e−14 | 98 |
| Biases | 2.967071e−14 | 110 |
| Factors | 1.773581e−13 | 83 |
| Raw validation score | 2.042810e−13 | 113 |
| Running mean after burn-in | 1.190159e−13 | 65 |
| Clipped prefix RMSE | 2.220446e−16 | 114 |
| Native vs sparse scorer, CSR fit | 1.065814e−14 | 22 |
| Native vs sparse scorer, blocks fit | 9.769963e−15 | 15 |

The SHA-256 of the four row-major float64 CSR score vectors at
steps 5–8 matched the earlier stored-model run exactly
(`f4ad1a974bafa7e78649866c077734ad0ce688956d72dfed70ffdffb05eaa3f7`).
Both final clipped validation RMSEs were 0.838671105793301.
The combined service peak was 718.3 MiB without swap.

The largest raw discrepancy grew from about 6.22e−15 in the short
check to 2.04e−13. All checks passed the prespecified tolerances.
This supports testing blocks at larger scale. The earlier 35.2%
reduction applies only to the eight-sweep benchmark. This instrumented
replay makes no full-chain speed claim. CSR remains the reference.

## Stored reference capacity at full feature width

The unmodified reference fit used to set the CPU allowance stores
64 rank-32 draws. A single streamed sweep cannot measure the cost of
retaining these draws or returning the predictor to Python. Isolate
that cost with synthetic ratings at the registered 20M and 32M user
and item counts. Do not load MovieLens ratings. For F = U + I, let
D = 8(1 + 33F) bytes. Over the retained half of the 128 sweeps the
final payload is 64D. During the fit the reference also holds its
training CSR, with 28n + 4 bytes for n rows and int32 indices.
These two terms exclude sampler workspace and temporary copies.

Use the default Bayesian trial and seed 1. For row j from 0 to
max(U,I) − 1, use IDs j mod U and j mod I, with rating 1 + (j mod 5).
This gives every parameter row training support. For 4,096 synthetic
queries, draw user IDs then item IDs uniformly with NumPy seed 619.
Check every callback in order. Accumulate raw scores over draws 65
through 128 and compare their mean with the returned predictor on
those queries. Require finite scores, maximum absolute difference
at most 1e−12 and identical predictions on a second call.

Measure cumulative process peak RSS after burn-in, at the last
callback, after the fit returns and after both prediction calls.
Never access the list of stored samples during the probe. Run each
release in a fresh single-core process under 6 GB with swap disabled.
Start with 20M. Proceed to 32M only if the first check passes and
scaling the entire observed peak by the ratio of draw sizes leaves
at least 300 MB below the process allocation. This is a conservative
admission heuristic, not a memory guarantee. The row counts and
access patterns are synthetic. Neither training time nor accuracy
transfers, and the full reference fit remains unverified.

### Full-width observations

Run `python -m scripts.benchmark_blocks --retention ml20m` and, subject
to the admission check, repeat with `ml32m`. At `6cfee18` the 20M peak
scaled to 5.292 GB, leaving 0.708 GB under the local ceiling. The
following values are cumulative process high-water marks in decimal
GB on U300 CPU 1, myFM 0.4.0. The payload column is calculated.

| Dimensions | Synthetic rows | 64 draws | End of burn-in | Last callback | Fit returned | Predictions complete |
|---|---:|---:|---:|---:|---:|---:|
| 20M | 138,493 | 2.792 | 0.333 | 3.064 | 3.064 | 3.064 |
| 32M | 200,948 | 4.822 | 0.379 | 5.177 | 5.177 | 5.177 |

Both runs completed 128 ordered callbacks with no swap. On each set
of 4,096 queries the maximum absolute difference was zero. Both repeat
predictions were identical. Returning and querying the predictor did
not raise the recorded peak. This observation cannot exclude temporary
allocations below the existing high-water mark. The synthetic training
sets contain less than 1% of the respective real training row counts.

### Storage limits for the real training rows

For the registered primary split, the stored CSR driver keeps the
following arrays live while myFM samples. The int64 training indices
use 8n bytes. The cached float32 training ratings and myFM's float64
response use 4n and 8n bytes. Add 28n + 4 for the caller's CSR. At
rank k the counted allocation for S retained draws is therefore

    A = 48n + 4 + 8S [1 + (k + 1)(U + I)].

The largest S allowed by these terms alone is the floor of
(20,000,000,000 − 48n − 4) divided by the per-draw bytes. The table
gives upper limits on how many draws can fit. It excludes the current
chain state, working memory, validation, interpreter and other project
processes. It cannot certify any of the listed counts as safe.

| Rank | 20M maximum S | 32M maximum S | 20M A at S=64 (GB) | 32M A at S=64 (GB) |
|---:|---:|---:|---:|---:|
| 32 | 440 | 249 | 3.560 | 6.051 |
| 64 | 223 | 126 | 6.267 | 10.726 |
| 96 | 149 | 84 | 8.974 | 15.402 |
| 128 | 112 | 63 | 11.682 | 20.078 |
| 192 | 75 | 42 | 17.096 | 29.429 |
| 256 | 56 | 31 | 22.511 | 38.780 |

On split 1103 of 100K, two rank-32 Gibbs callbacks verified that the
six arrays were live and disjoint. Check the three CSR buffers, row
indices, training ratings and a weak reference to the output of
myFM 0.4.0's `_process_y` using pairwise `np.shares_memory`. Their
combined size was 3,840,964 bytes for 80,020 rows. Direct enumeration
of feasible integer S reproduced every floor above.

At rank 128 on 32M, even these terms alone exceed 20 GB by
77,790,484 bytes for 64 stored draws. Keep the streamed path for
selection and fixed-target confirmation. It avoids keeping the entire
posterior but still needs a measured workspace check. The original
rank-32, 64-draw reference is below this arithmetic cutoff. Only a
full monitored fit can establish its actual peak. Do not add peaks
from separate one-sweep and synthetic runs.

## Work required by the 1M screen

Count every attempt in the frozen seed-1 list once, excluding retries.
For SGD report epochs by row order and individual history visits.
For Gibbs report the number of fits F, sweeps T and retained draws S
by rank. The absolute ceiling on the mean CPU cost per sweep,
including all other charges allocated over those sweeps, is 21,600
seconds divided by the total sweep count. This necessary condition
ignores the per-attempt reserve and cannot authorize a launch.

Measure a local sensitivity check on the verified 1M split 1103. At
each planned rank use seed 1 and default priors for three sweeps,
retaining the last two. Before accepting any cost observation require
the same input, parameter, score and prefix checks as the full-length
encoding check above (1e−10 across encodings and 1e−12 across scorers).
Use one pinned CPU, CSR then blocks, in increasing rank order.

Measure process CPU from the start of the fit until callback one
and from each callback exit to the next entry. This excludes validation
and instrumentation inside the callbacks. For each rank let A be the
first interval and B and C the two later ones. Evaluate the scenario

    sum over ranks of F A + (T − F) (B + C) / 2.

This assumes the same first-interval cost per fit and the same later
cost at all chain lengths and priors for a given rank. Also replace
the average by the smaller and larger observation per rank. These are
sensitivity calculations, neither statistical bounds nor predictions
for the workstation. Setup outside the fit, validation, teardown and
retries remain unpriced. Keep the screen, encoding and budget unchanged.
No test scoring or model selection. No timing superiority claim.

### Observations by rank

On revision `0e2d71d`, use `python -m scripts.check_relations --screen-ranks`
on one pinned CPU. The [intervals](../gibbs-rank-cost.csv) are in
nanoseconds. Each row for an encoding repeats the same workload
counts and numerical comparison. Count the workload only once.

| Rank | F | T | S | CSR A (s) | CSR later (s) | Blocks A (s) | Blocks later (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 10 | 3328 | 2624 | 4.271 | 3.349 | 2.793 | 1.904 |
| 64 | 1 | 320 | 256 | 7.770 | 6.377 | 4.996 | 3.591 |
| 96 | 1 | 320 | 256 | 13.392 | 10.553 | 8.286 | 6.024 |
| 128 | 1 | 320 | 256 | 15.143 | 12.685 | 9.724 | 7.156 |
| 192 | 1 | 320 | 256 | 22.214 | 18.949 | 14.525 | 10.090 |
| 256 | 1 | 320 | 256 | 30.885 | 25.034 | 17.267 | 12.401 |

Across the 18 paired draws on U300 CPU 1, all 1,800,360 raw validation
predictions per encoding agreed within 1.16e−14. Maximum absolute
parameter, retained-mean and scorer differences were 3.34e−15,
8.89e−15 and 2.76e−14 or less. All 12 clipped prefix RMSE differences
were zero. The service used 408.384 CPU seconds, including the checks,
with a reported 537.3 MiB peak and no swap.

The [frozen screen](../../configs/experiments/scale-1m-screen.json)
contains 15 Gibbs fits, 4,928 sweeps and 3,904 retained draws. The
first stage allows 4.383 CPU seconds per sweep on average including
all other costs. Applying the formula to each rank gives 34,721.21
CPU seconds (9.64 h) for CSR and 18,926.72 (5.26 h) for blocks.
Using the smaller or larger later interval gives 9.51–9.78 h and
5.11–5.40 h respectively. Independent totals obtained by expanding
every fit and by aggregating the driver profiles by rank agree.

In the central CSR scenario the first 13 profiles consume 20,638 s.
The next rank-192 fit alone would require another 6,067 s. For blocks
the unpriced work would have 2,673 s left across all 15 fits. Neither
calculation establishes feasibility. The first two later intervals
can differ from long-run costs. The rank-32 one- and eight-sweep
benchmarks above were recorded under different load and include
other work. Check sustained costs on the intended host before
committing the search allocation. Keep CSR as the reference.

For SVD++ the 20 fits include 46 rating-order and 576 grouped epochs,
for 497,720,046 rating updates. For CB the 31 fits include 50 and
928 epochs respectively, for 782,588,754 rating updates plus induction.
Using the [training history counts](implicit-blocks.md) gives
11,924,622,090 and 13,203,134,454 individual history visits for one
traversal direction. The six-hour limit gives 34.73 and 22.09 CPU
seconds per epoch, respectively, averaged over all work. These are
break-even rates. Timing the two orders separately remains necessary.

## Isolated full-row memory check for the two encodings

Run one rank-32 sweep with default priors and seed 1 on each
registered primary training split, first 1M, then 20M and 32M.
Use a fresh worker per encoding. Keep a single draw and score the
complete validation set with the same sparse predictor. Record the
worker's cumulative peak RSS immediately after fitting and again
after prediction. Only then copy the draw and check the native
scorer. Keep the CSR parameter and score vectors in the parent
for comparison, outside the second worker's RSS. Include all
processes in the service memory cap. Do not retain arrays on disk.

Use one pinned CPU, no swap, 6 GB per service. Check the 1M and
20M runs before proceeding. On 32M, CSR has already completed a
single sweep within this limit. For the new block fit require the
20M worker peak times the larger of the training row and feature
count ratios to be below 5.6 GB. This admission heuristic leaves
space for the parent but cannot guarantee the worker peak.

Require the earlier CSR clipped prediction hashes from `bae20b5`
(1M and 20M) and `4b7d98a` (32M). Compare all fitted intercepts,
biases, factors, raw scores and clipped RMSE across encodings to
absolute tolerance 1e−10. For each draw require the native and
sparse scores to agree within 1e−12. No test scoring, speed claim
or change to the reference. These peaks apply to one sweep only.

### Isolated one-sweep observations

Run `python -m scripts.check_relations --capacity ml1m` and substitute
`ml20m` for the larger release. At `b1191dc` on U300 CPU 1, each
worker used myFM 0.4.0 with one retained draw. The [worker
reports](../gibbs-encoding-peaks.csv) give exact peaks in KiB and
hashes after clipping. Decimal GB below are cumulative process
peaks through fitting and through validation prediction.

| Release | CSR fit / validation | Blocks fit / validation | Reduction through validation | Service peak |
|---|---:|---:|---:|---:|
| 1M | 0.413 / 0.413 | 0.386 / 0.387 | 6.4% | 652.6 MiB |
| 20M | 3.276 / 3.276 | 2.586 / 2.586 | 21.0% | 3.1 GiB |

Both services used zero swap. The service includes the parent, worker
and interprocess transfer. It is measured by cgroup accounting and
can exclude file-backed pages charged elsewhere. On 20M the observed
worker difference through prediction was 689,221,632 bytes. The
feature ratio 285,380 / 165,237 exceeded the training row ratio.
Multiplying the 20M block peak by the former gave 4.467 GB, below
the 5.6 GB admission threshold.

| Release | Validation rows | Max parameter error | Max raw score error | Max native scorer error |
|---|---:|---:|---:|---:|
| 1M | 100,020 | 2.06e−15 | 3.56e−15 | 8.00e−15 |
| 20M | 2,000,026 | 1.48e−14 | 2.05e−14 | 9.77e−15 |

Error bounds are rounded upward. Both CSR score hashes matched
the prior runs exactly. Each pair of encodings had different clipped
score hashes but identical validation RMSE. These single observations
measure the first sweep. They cannot establish a full-chain memory
bound or justify changing the reference encoding.

### Interrupted 32M comparison

At `ea16abc` the 32M CSR worker completed on the same laptop with
a peak of 4,965,584 KiB (5.085 GB) at both checkpoints. Its clipped
prediction hash and validation RMSE (0.9442564320810111) matched
`4b7d98a` exactly. The native scorer differed by at most 9.77e−15
over 3,200,020 validation rows.

During the block fit, host available memory fell to 4,726,220 KiB,
below the local reserve of 5,100,000 KiB. The guard terminated the
service after 587.386 s elapsed and 488.595 CPU seconds, with zero
swap used by the service. Only the completed CSR worker appears in
the CSV. No block peak, paired reduction or parameter comparison is
available from this attempt. Repeat both workers together to compare
the in-memory draws.
