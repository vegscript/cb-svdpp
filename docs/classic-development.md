# Development results for classical CB-SVD++

## Historical check

Revision `96e1a50`, Python 3.10.22, NumPy 2.2.6, Intel Processor U300.
Use the [study protocol](classic-study.md) and its replay command.
MovieLens 1M split seed 1 gives 800,193 training and 100,020 validation
ratings. The model seed is 1. The error after 20 epochs agrees with
[the earlier measurement](https://github.com/vegscript/cb-svdpp/blob/495d857/docs/evidence/performance/ml1m_final_bakeoff_v1.md)
to every reported digit.

| Validation metric | Earlier implementation | C++23 |
| --- | ---: | ---: |
| RMSE | 0.853703596758597 | 0.853703596758597 |
| MAE | 0.6695381079447467 | 0.6695381079447467 |

The final epoch still improved RMSE by 0.001005. This check establishes
agreement on one profile. A gain from tuning needs a separate comparison.
The replay resumed after epoch 13. Its completed epochs took 976.85 s in
total under shared load, excluding validation and discarded work. The
first attempt before checkpoint support ended without a score. A separate
100K pilot with the size-optimized build stopped under memory pressure.
Neither interruption contributes a timing or an accuracy result.

## MovieLens 100K screening

Run `scripts/classic_study.py ml100k artifacts/benchmarks/<name> --trial '<json>'`
once per row of [the search grid](../configs/experiments/classic-screen.json).
Use the zero-based row index below. Override epochs with 12, then repeat
with alpha set to zero for the matched SVD++ run. Use split seed 1103
and model seed 1. Finite budgets permit a comparison of these profiles,
not a claim of global optimality.

The table reports each run's best validation RMSE and the first epoch
that attained it. A dash means the candidate did not receive a longer
run. The second stage repeats the same settings for 36 epochs. It includes
slower learners and the matched control for the leading CB configuration.

| ID | CB, 12 epochs | SVD++, 12 epochs | CB, 36 epochs | SVD++, 36 epochs |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.933867 (12) | 0.933950 (12) | 0.924322 (20) | 0.933950 (12) |
| 1 | 0.941726 (12) | 0.934473 (12) | - | - |
| 2 | 0.926013 (12) | 0.916915 (12) | - | - |
| 3 | 0.917649 (12) | 0.915609 (12) | 0.915943 (15) | 0.915609 (12) |
| 4 | 0.913923 (12) | 0.913672 (12) | 0.911023 (15) | - |
| 5 | 0.921506 (12) | 0.909836 (12) | - | 0.909836 (12) |
| 6 | 0.909095 (12) | 0.910732 (9) | 0.909095 (12) | 0.910732 (9) |
| 7 | 0.928028 (12) | 0.926610 (12) | - | - |

The first twelve validation scores matched exactly for every extended
run. This is a check on deterministic replay across training budgets.
Selecting the best epoch by its validation score makes these estimates
optimistic. No test ratings entered selection.

## Transfer to MovieLens 1M

Use split seed 1103 and initialization seed 1. Run each of the following
settings for 20 epochs per method, always recording every validation
score. The SVD++ control fixes alpha at zero. Keep the remaining
hyperparameters matched within each pair.

1. ID 6, the strongest CB profile on the smaller dataset.
2. ID 5, the strongest SVD++ profile on the smaller dataset.
3. ID 4, with a lower step size and an intermediate rank.

Check the full curves for late minima. Follow up on unresolved boundary
optima with the same epoch budget per method. Choose any refinement on
validation alone. The comparison with a tuned baseline follows the
concern raised by [Rendle et al. (2019)](https://arxiv.org/abs/1905.01395)
that weak baseline settings can distort empirical rankings.

The dataset source is [GroupLens](https://grouplens.org/datasets/movielens/).
See F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and
Context*, ACM TiiS 5(4), 2015, [doi:10.1145/2827872](https://doi.org/10.1145/2827872).

### Transfer results

The following runs used revision `f9357c2`. Values are validation RMSE
with the selected epoch in parentheses. Delta is CB minus SVD++ after
choosing the epoch separately within each profile.

| ID | Rank | CB-SVD++ | SVD++ | Delta |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 64 | 0.839325 (14) | 0.842002 (10) | -0.002677 |
| 5 | 32 | 0.853051 (19) | 0.846449 (14) | +0.006602 |
| 4 | 48 | 0.843899 (14) | 0.848413 (9) | -0.004514 |

The direction depends on the profile. Rank, step size, penalties and
cluster construction all vary between rows. These three observations
cannot establish that increasing rank caused the improvement.

### Refinement budget

Both methods favored the largest tested rank. With 20 epochs per profile
taking approximately 8 to 16 minutes of completed training on the U300,
allocate 36 additional epochs per method before freezing the study.
Keep the split, seed and ID 6 induction settings. Evaluate these two
settings for 18 epochs each, with alpha zero for SVD++.

1. Change only the target rank from 64 to 96.
2. At rank 96, use initialization SD 0.018, learning rate 0.012, individual
   factor penalty 0.04, bias penalty 0.015, implicit penalty 0.0005,
   group penalty 0.001 and alpha 0.08.

The second trial jointly tests smaller initial values, slower learning
and weaker implicit regularization. It cannot isolate any one change.
The best validation score across the five 1M profiles determines the
frozen configuration for each method. Record any remaining boundary
optimum explicitly. No test score participates in this decision.

### Selection frozen before confirmation

Revision `f521fbc`, split 1103, model seed 1. Both methods used 96
validation epochs in total across five 1M profiles, with a separate
training trajectory for each profile. The historical replay is excluded.

| Refinement | CB-SVD++ | SVD++ |
| --- | ---: | ---: |
| Rank 96 only | 0.837722 (14) | 0.840360 (10) |
| Rank 96 with revised training settings | 0.836684 (18) | 0.837807 (14) |

The [frozen profiles](../configs/experiments/classic-confirmation.json)
select the revised settings for both methods. Validation delta is
-0.001123. The CB minimum occurs at the epoch limit, with a final decrease
of 0.000608. The rank also reaches the largest value tested. These are
budget-limited selections. Convergence and a globally optimal rank remain
unproven. No further adjustments use the confirmation split.

For each seed in 11, 23, 37, 53 and 71 and each entry in the frozen file,
run the following command using the entry's JSON value for TRIAL. For the
bayes entry replace the trial option and value with `--bayes`. Use one
clean revision throughout. Store outputs in separate method/seed folders.

```sh
python scripts/classic_study.py ml1m artifacts/benchmarks/confirmation/$method/$seed \
    --seed "$seed" --confirm --trial "$TRIAL"
python scripts/paired_rmse.py artifacts/benchmarks/confirmation/{cb,svd}
```
