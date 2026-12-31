# Deferred implicit updates within a user block

This is an experimental evaluation of the [same per-rating update](update_rules.md#5-cb_svdpp).
Fix the order first. A block is a maximal consecutive run of ratings by
one user. Its history and cluster assignments are fixed during the run.
No other user's update can observe the implicit tables before we flush them.

## Recurrence

Treat each implicit table separately. For individual items let the mixing
weight be b = 1 − α and each multiplicity m_j = 1. For clusters use b = α
and m_j equal to the number of distinct history items in cluster j.
Visit only represented rows. Let n be the original inverse square root
history normalizer, η the step size and λ the table's own penalty.
At rating t define

    d = 1 − ηλ
    v_t = η e_t n b q_mix,t
    Y_j(t+1) = d Y_j(t) + m_j v_t.

The error and mixed item vector use the pre-update state. Define
S_t = Σ_j m_j Y_j(t) and M = Σ_j m_j². The contribution to the user
context is n b S_t. Multiplying the row update by m_j and summing gives

    S_(t+1) = d S_t + M v_t.

In particular the cluster multiplier is a sum of squares. A cluster with
three history items contributes nine copies of the shared increment to
the aggregate and receives one shrinkage step per observation.

Initialize D = 1 and B = 0 for each table. After every observation set
D ← d D and B ← d B + v_t. By induction the row after t observations is
D Y_j(0) + m_j B. The base case is the identity. Substitution in the row
update gives exactly the next D and B. Flush these values once at the end.
The aggregate supplies the same pre-update context at each step in real
arithmetic. All other parameters are still updated immediately. Therefore
the entire recurrence agrees for a fixed order, including across shared
rows in successive blocks. No division by a shrinkage factor is needed.

## Cost and limits

For r ratings, h distinct items, g represented groups and rank k, the two
history traversals cost Θ(k(h+g)) once per block. The intermediate steps
cost Θ(kr) and the additional vector storage is Θ(k). In an epoch with one
block per user, h ≤ r and g ≤ h give linear work in the rating count at
fixed rank. Arbitrary interleaving may restore the original worst case.
Grouping rows changes the SGD order and requires its own quality study.

The deferred kernel uses double aggregates and rounds table rows on
flush. It need not agree bitwise with direct per-observation stores.
Before measuring, require each parameter and raw prediction on small
fixed-order fixtures to satisfy |difference| ≤ atol + rtol |reference|.
Use (atol, rtol) = (2e−12, 2e−12) for float64 and (2e−6, 2e−5) for
float32 against direct SGD. Include endpoints, uneven multiplicities,
duplicates, noncontiguous revisits and unequal penalties. These are
fixture tolerances, not bounds on long trajectories. For one matched
MovieLens 100K epoch require finite parameters, maximum absolute raw
validation prediction error below 0.001 and absolute RMSE difference
below 0.00001. Report failures before revising any criterion.
