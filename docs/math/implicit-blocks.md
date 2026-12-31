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

## Fixed-order check

Run `python -m pytest -q tests/unit/test_implicit_blocks.py` and
`python -m scripts.check_blocks` after preparing MovieLens 100K. The
fixture compares all eight arrays and raw scores with direct SGD. For
float64 it also evaluates a separate per-rating gradient from the original
items. It covers shared rows, a cold user and a zero shrinkage factor.

On the Intel U300 native build, use split 1103, seed 1 and the original
rank-96 profiles with float32 tables. Shuffle the training rows with
NumPy seed sequence [1, 2], then stably group by user ID for **both**
kernels. The ordered index SHA-256 was
`95b86289bd513da7a6cc05feaed3a0154f28af2fb51535a7e2dac70c9abc0f68`.
All parameters remained finite. The table gives absolute differences
after one epoch on 80,020 training and 10,000 validation ratings.

| Profile | Largest parameter difference | Largest raw score difference | Clipped RMSE difference |
|---|---:|---:|---:|
| SVD++ | 8.345e−7 | 1.300e−7 | 8.506e−11 |
| CB-SVD++ | 6.557e−7 | 1.447e−7 | 1.754e−10 |

Both checks pass. This isolates rounding for the chosen order. It does
not establish a speedup or measure the effect of replacing random rating
order with user blocks. The default trainer still uses direct SGD.

## Separate order experiment

For the optional user order, draw the same full rating permutation as
direct SGD. Give each user a distinct random priority from a separate
NumPy stream seeded by [model seed, 3, zero-based epoch]. Stably order
the shuffled ratings by this priority. Sorting is applied to a copy,
so it does not change the next rating shuffle. The relative order of
each user's observations is identical between arms. Every observation
appears exactly once. Uniform random priorities make all user orders
equally likely, independently of history length. This restriction
eliminates interleaved orders and can change the learned model.

On 100K split 1103 use the previous profiles unmodified at seeds 1, 3
and 7. Record paired final validation RMSE differences (user minus
rating) and each curve's minimum. Treat a mean final increase above
0.001 or any increase above 0.003 as a failed drop-in replacement for
that profile. Even a pass is a development check only. No selection,
test scoring or change of default. Compare both orders again in the
tuning budget before drawing conclusions on larger releases.
