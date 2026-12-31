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
