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
