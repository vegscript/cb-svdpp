# Epoch-dependent learning rates

For zero-based epoch e use η_e = η₀ δ^e, with 0 < δ ≤ 1 and δ = 1 by
default. This replaces only the scalar step size in the existing update,
including regularization. Both the individual and grouped updates use
the same η_e. Alpha stays fixed. The objective and its gradient are
unchanged. For a table penalty λ the shrinkage within epoch e becomes
1 − η_e λ. All rows in one user block belong to one epoch, so the
[affine recurrence](implicit-blocks.md) applies unchanged.

Compute the rate from the absolute epoch index. Replaying a checkpoint
after E completed epochs resumes at η_E. No mutable rate accumulator
is saved and no later validation point affects an earlier step. Reject
nonfinite or zero computed rates. At δ = 1 the product is the original
rate exactly. For δ < 1 the sum of step sizes over infinitely many
epochs is finite. Do not infer asymptotic convergence from decay.

For δ = 0.85 compare five epochs of each order with the separate
per-rating gradient implementation applying decay by repeated
multiplication. Require float64 absolute and relative tolerances of
2e−12 on every parameter and validation RMSE. Require an interrupted
run to reproduce the uninterrupted run exactly and reject a checkpoint
from another schedule. Verify the default against the previous 100K
grouped SVD++ and CB-SVD++ prediction hashes and full validation curves.

## Verification

At `c1c8c65` the five-epoch gradient comparisons and both interrupted
replays passed for δ = 0.85. With δ = 1, rerunning the grouped 100K
profiles at split 1103 and seed 1 reproduced every validation point
from `74d7d4c` and both final prediction hashes. The input and ordered
training and validation row hashes also matched.

| Model | Epochs | Final validation RMSE | Prediction SHA-256 |
|---|---:|---:|---|
| SVD++ | 14 | 0.9104669931719902 | `243525167c6a44182638bdce19527583033066526f482b25f6c180ac2dea29c7` |
| CB-SVD++ | 18 | 0.9100550077142973 | `46c6e0573467bc693a2a96008a612bb15a26d9c7dd1b4a42ea1131887a22afac` |

This checks compatibility across the grouping, context and schedule
changes. It does not estimate the effect of decay on accuracy.

## Extending a boundary minimum on 100K

In the [selection check](../scaling-study.md#selecting-profiles-for-a-locked-replay)
the grouped SVD++ minimum with δ=0.96 was at the final epoch 14.
Double the original 14 and 18 epoch limits to 28 for grouped SVD++
and 36 for grouped CB, respectively. Within each family compare
δ=1 and δ=0.96 with the same initial rate, rank, split, shuffle,
induction and penalties. Keep CB at α=0.08. All other parameters
come from the original profile. Use 100K split 1103, seeds 1, 3 and
7. Verify every available matching prefix against the shorter runs.

Select each schedule's minimum on seed 1 and compare it on seeds 3 and
7. Also report paired differences at both selected epochs, holding
the number of passes fixed. These identify whether the direction is
sensitive to the stopping rule. Keep any boundary result unresolved.
This is a local optimizer check with previously inspected validation
data. Do not change the frozen 1M list or access any test scores.
