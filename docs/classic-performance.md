# CPU and memory measurements

## Equivalence requirements

* For one training rating, every individual implicit row sees the same
  data derivative. Compute `step = ((error * norm) * (1 - alpha)) * q_mix`
  once in double precision. Each row still applies its own penalty and
  rounds exactly once on write. The cluster update keeps its multiplicity.
* The local AVX2 build processes four independent coordinates in double
  precision and rounds to float after each history entry. The scalar tail
  handles any rank. The history order, dot-product reduction and order of
  SGD updates stay fixed. Fast math and floating-point contraction are off.
* For nonnegative int32 IDs, sorting `(user << 32) | item` as uint64
  yields the lexicographic order because all item bits are below the
  least significant user bit. Equal adjacent keys represent duplicates.
  Lower bounds of each user's first possible key give the CSR offsets.
* Training coverage only grows. A row covered by the initial prefix can
  never require promotion. Rechecking the remaining candidates in their
  original order gives the same split by induction.
* Inference gathers rows in blocks. Each dot product uses the same dtype
  and summation order. Predictions still require one float64 per output,
  while each temporary factor block uses at most 1 MiB for ordinary ranks.

## Measurement protocol

Compare the portable release at `411159a` with the local optimized build
on a single U300 performance core (logical CPU 0). Use Python 3.10.22,
GCC 15.2, one OpenMP and BLAS thread, the powersave governor and AC power.
The machine is shared. These observations measure local behavior under
load. Timings do not generalize to other CPUs or a dedicated host.

Run [the same driver](../scripts/benchmark_classic.py) with each checkout's
interpreter. Use seed 1, split 1103 and the frozen rank-96 CB settings with
one target epoch. Include loading prepared arrays, coverage split, 30
induction epochs, K-means, histories, one complete shuffled training pass,
training and validation inference and validation RMSE. Exclude interpreter
startup, imports, result hashing, persistence and data download/preparation.
Do not score the test set. Report peak process RSS including imports.
Keep two warmup pairs separate, then run ten measured pairs per dataset
in fresh processes. Shuffle five AB and five BA orders with Python
`random.Random(619)`. An interrupted observation must be rerun in full.

Require equal SHA-256 digests of the split rows, assignments, history,
all eight parameter arrays and both prediction arrays for every pair.
Separately compare the selected 18-epoch validation score to the original.
Report the median paired ratio (optimized / prior) and a percentile
interval from 10,000 paired resamples, seed 619. A general speed claim
requires a median ratio at most 0.90 and an upper endpoint below 1.00.

## Results on the U300

The [48 observations](classic-timings.csv) include two warmup pairs per
dataset. The table excludes warmups. Each time or memory column is the
median of ten observations. Ratios are medians of the ten within-pair
ratios, so they can differ from the quotient of the marginal medians.
The intervals describe repeat variability on this machine.

| Dataset | Measurement | Prior | Optimized | Ratio | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| 100K | End to end, s | 8.40 | 4.49 | 0.544 | 0.458 to 0.683 |
| 100K | Target epoch, s | 4.35 | 2.08 | 0.442 | 0.342 to 0.530 |
| 100K | Inference, s | 0.586 | 0.112 | 0.200 | 0.184 to 0.248 |
| 100K | Peak RSS, MiB | 433.5 | 293.8 | 0.678 | 0.677 to 0.679 |
| 1M | End to end, s | 98.76 | 55.93 | 0.511 | 0.432 to 0.642 |
| 1M | Target epoch, s | 68.14 | 35.40 | 0.451 | 0.420 to 0.544 |
| 1M | Inference, s | 7.223 | 1.163 | 0.156 | 0.125 to 0.256 |
| 1M | Peak RSS, MiB | 2075.4 | 343.1 | 0.165 | 0.165 to 0.165 |

The optimized revision was `55af582`. Both datasets met the time and
memory thresholds. At 1M the median training throughput rose from about
11,744 to 22,606 ratings/s. Cluster induction showed no clear improvement
(1M ratio 0.912, interval 0.675 to 1.104). In the 1M pass, 800,193
ratings triggered 249,211,107 individual history visits and 56,540,049
distinct cluster visits in each of the accumulation and update loops.
The dominant work still scales as the rank times the sum over users of
rating count times history length.

Within each dataset, every digest matched, including warmups. The
full 18-epoch 1M validation replay returned 0.8366840478210642 exactly.
Its wall time was 687.86 s in one observation. The paired speed estimates
apply to the one-epoch workload only. Two baseline attempts (one warmup)
and one full validation replay were interrupted and repeated from scratch.
There was no increase in CPU 0's thermal throttle count in the measured
pairs. Other processes were active and the system reported some swap
writes. The CSV records peak temperature in degrees Celsius, median
frequency in kHz and system-wide swap-out bytes per observation.

On a separate efficiency core, an exploratory compiler-only native build
increased CPU time in a short probe. Explicit four-coordinate updates
avoided most of this regression. The performance-core measurements above
should not be extrapolated to arbitrary core placement.

## Local build

Use a fresh build directory per checkout. Install the prior revision
normally. In the optimized checkout run the following, then repeat the
driver with the prior interpreter to compare versions on the same inputs.
The native binary targets the build machine. Keep the portable default
for distribution. Set `CB_NATIVE=OFF` explicitly when reusing a native
CMake build directory for a portable build.

```sh
CMAKE_ARGS=-DCB_NATIVE=ON uv sync --locked --extra dev --reinstall-package recsys-paper-lab
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 0 nice -n 8 .venv/bin/python scripts/benchmark_classic.py ml1m
```
