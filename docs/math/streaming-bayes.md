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
