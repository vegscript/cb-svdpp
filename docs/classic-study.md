# Classical CB-SVD++ study

## Protocol fixed before confirmation

The primary task is interpolation on MovieLens 1M. MovieLens 100K is a
development set. Use the same processed arrays for all methods, the
repository's 80/10/10 random split with training coverage, and split seed
1103. A preliminary replay of prior settings uses split and model seed 1.
The coverage rule uses IDs only. Neither historical test scores nor a
different split constitute a paired baseline. These films and users have
appeared in earlier work, so this is an internal replication.

Compare four predictors on identical rows.

* Refit the 64-dimensional CB-SVD++ profile from revision 495d857 with
  alpha 0.2, 20 epochs, learning rate 0.01 and coupled random streams.
  For replication seeds, vary both induction and model initialization.
* Select classical CB-SVD++ with a single strictly positive alpha.
* Tune SVD++ separately with the same number of candidate runs and epoch
  limits. Use the exact alpha-zero restriction with independent shuffles.
  The independent SVD++ implementation checks this limit in unit tests.
* Fit [myFM](https://myfm.readthedocs.io/en/stable/) 0.4.0 with one-hot
  user and movie IDs, separate prior groups and rank 32. Average the last
  64 of 128 Gibbs draws. This is a fixed external reference. With two
  nonzero features the sole pairwise interaction is the user-item dot
  product. There are no demographic, timestamp or content features.

Fit the mean, biases, factors, implicit histories and assignments on train
only. A rating contributes to its own training history. Never refit on
validation. Score clipped predictions on the original rating scale. Choose
the lowest validation RMSE across candidates and epochs, breaking exact
ties by earlier epoch then candidate order. Select separately for each
method. Freeze the profiles in Git before opening test. Keep split seed
2909 unused for future work.

Use fresh seeds 11, 23, 37, 53 and 71 for confirmation. Report RMSE and
MAE per seed and average over seeds. The primary contrast is tuned CB
minus tuned SVD++. Also report contrasts to the historical configuration
and external baseline. Resample test users with replacement 10,000 times
(seed 619), retaining all their ratings and using the same draws across
methods and seeds. In each draw compute each seed's RMSE before averaging
the paired differences. Report the 2.5% and 97.5% quantiles. The interval
conditions on this split and these fitted models. Report seed variation
separately. A meaningful primary gain requires the upper endpoint below
-0.001. Secondary comparisons are descriptive.

## Execution

Use the locked environment with the optional comparison extra. Set OMP,
OpenBLAS and MKL threads to one. The study command takes a processed
dataset and a fresh output directory under artifacts. It defaults to
validation. Confirmation additionally saves paired errors and verifies
the predictor snapshot. Neither belongs in version control.

```sh
uv sync --locked --extra dev --extra comparison
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/classic_study.py ml1m artifacts/benchmarks/replay --split 1 --trial '{"legacy":true}'
python scripts/classic_study.py ml100k artifacts/benchmarks/control --trial '{"alpha":0}'
```

Record timings for resource planning only. Shared laptop load and the extra
validation passes preclude treating these as speed comparisons. The
release build uses the compiler's regular Release settings with floating
point reassociation and contraction disabled. The binding generator would
otherwise override Release with size optimization.

## Recovery

Re-run an interrupted command unchanged from the same clean checkout.
After each complete SGD epoch the runner atomically replaces a private
checkpoint. It verifies the trial manifest, configuration, NumPy version,
input arrays, row selections, assignments and histories before loading
the eight parameter blocks. Initialization and the completed shuffles
are replayed in order. This reconstructs the exact next permutation
without saving one extra row index per interaction. The runner keeps
completed epoch times across attempts. Wall time in the final result
covers the last invocation only. Exclude resumed trials from timing
comparisons. A completed result is never overwritten.
