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
