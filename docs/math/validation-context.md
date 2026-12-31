# Building the user context for validation

Before scoring, assemble a double-precision vector for each user.
For user u let x be the assigned user cluster, H the sorted distinct
training items, G the represented item clusters, m their multiplicities,
n the stored history normalizer and b = 1 − α. Compute in this order

    z = b p_u + α pC_x
    z += (n b) Σ_{j in H} y_j
    z += (n α) Σ_{g in G} m_g yC_g.

Partitioning the history by item cluster proves the second sum equals
the sum of one cluster vector per distinct history item. Empty histories
contribute zero. Widen every coordinate before arithmetic, accumulate
each sum in its existing row order and keep the two additions separate.
This requires O(k) temporary doubles for rank k beyond the output.
For rank one retain the NumPy reference because contiguous reductions
may use a different summation tree.

## Measurement contract

Use the 1M and 20M training splits (1103 and 2909) and the real training
histories. Isolate cache construction from fitting. Initialize rank 96
float32 factors with seed 1 and standard deviation 0.018, α = 0.08,
user and item IDs modulo 64 and 128 respectively. No induction or
training. The assignments are a reproducible workload only. Neither
the predictions nor their errors estimate a fitted model's quality.

A preliminary U300 observation on revision `6adbf03` spent 13.70 s
building user contexts, 0.12 s mixing item vectors and 1.19 s scoring
2,000,026 validation rows on 20M. On 1M those stages took 0.54, 0.004
and 0.064 s. Test the first stage against the existing NumPy code with
the [paired timing rule](../scaling-study.md). Include allocation.
Require identical context and raw validation score hashes on each
release, and byte-identical fixture results across precisions,
endpoint weights, long histories and ranks with vector tails. Verify
the training trajectory independently before adopting the change.
