# Does sharing cluster factors help on MovieLens 1M?

On 99,996 held-out ratings from 5,943 users, tuned CB-SVD++ reduced
RMSE by **0.001837** against separately tuned SVD++. All five paired
differences favored CB-SVD++. The upper bound of the paired 95% interval
was below the prespecified -0.001 threshold. Against Bayesian matrix
factorization the interval includes zero, and Bayesian MF has lower MAE.

## Test results

Each entry is the mean over five seeds. SD is the sample standard
deviation across seeds. The contrast is CB-SVD++ minus the named model.
Negative values favor CB-SVD++. Only the SVD++ contrast was primary.

| Model | RMSE | SD | MAE | SD | RMSE difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CB-SVD++ | 0.841500 | 0.000095 | 0.658328 | 0.000739 | - | - |
| SVD++ | 0.843337 | 0.000646 | 0.659950 | 0.000745 | -0.001837 | [-0.002213, -0.001460] |
| Historical CB-SVD++ | 0.855163 | 0.000470 | 0.670885 | 0.000507 | -0.013663 | [-0.014772, -0.012541] |
| Bayesian MF | 0.841667 | 0.000387 | 0.656356 | 0.000296 | -0.000167 | [-0.001407, +0.001104] |

### Individual runs

Each cell gives RMSE / MAE on the same ratings. The historical profile
was retrained for each seed on this split. Its earlier validation
result belongs to a different split.

| Seed | CB-SVD++ | SVD++ | Historical CB-SVD++ | Bayesian MF |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 0.841589 / 0.659314 | 0.842843 / 0.659365 | 0.855607 / 0.671266 | 0.841604 / 0.656077 |
| 23 | 0.841404 / 0.657520 | 0.843363 / 0.660449 | 0.854964 / 0.670772 | 0.841841 / 0.656591 |
| 37 | 0.841613 / 0.658681 | 0.843753 / 0.660744 | 0.855275 / 0.671316 | 0.841025 / 0.655992 |
| 53 | 0.841457 / 0.658448 | 0.842573 / 0.658984 | 0.854451 / 0.670066 | 0.842013 / 0.656540 |
| 71 | 0.841435 / 0.657678 | 0.844154 / 0.660207 | 0.855520 / 0.671004 | 0.841851 / 0.656581 |

## What the comparison measures

The selected models share rank 96, initialization, learning rate and
individual penalties. CB-SVD++ uses alpha 0.08 and 18 epochs. SVD++
uses alpha zero and 14 epochs. Each had the same search budget. The
contrast includes the choice of stopping time. It does not isolate a
causal effect of cluster membership. The historical comparison also
includes changes in rank, regularization and initialization.

The interval uses 10,000 paired user bootstrap draws. An independent
implementation sorted ratings by user, summed squared errors per user
and gathered sampled user totals directly. It reproduced every interval
endpoint within 1e-13 of the frequency-weighted implementation. Every
run matched its frozen profile, revision, row indices and input hashes.
All 15 native snapshots reproduced the saved errors exactly after reload.
The other five runs used myFM.

Inference is conditional on these users, this random split and the
fitted predictors. The five seeds replicate stochastic training on a
shared test set. They do not give five independent test populations.
This measures interpolation for known users and items. Temporal
forecasting, cold start and ranking require separate protocols.

## Reproduction

Use revision `7d30fc1` for all 20 runs. The configurations and seeds were
[frozen in that revision](../configs/experiments/classic-confirmation.json)
before any confirmation scores were computed. See the [study protocol](classic-study.md),
[validation results and commands](classic-development.md) and
[paired estimator](../scripts/paired_rmse.py). The regenerated error arrays,
snapshots and MovieLens ratings stay local. Interrupted SGD runs resumed at
complete epochs. The study makes no speed claim from these runs.
