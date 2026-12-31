# Does the learned assignment help?

The [scaling study](../scaling-study.md) separates the effect of learned
assignments from that of adding group parameters and reducing the
individual factor weight. This is a fixed-optimizer comparison. It
does not choose the best hyperparameters for any of the three methods.

## Matched controls

For each training seed induce the user and item assignments once, on
training rows alone. Use the same model seed in every fit. The separate
initializer streams for group factors and the independent shuffle stream
keep the individual starting values and rating order fixed. Keep all
penalties, rank, learning rates, stopping epoch and order unchanged.

1. Fit with the learned assignment at the chosen positive α.
2. Independently permute the user and item assignment arrays with
   NumPy generators seeded by [seed, 4, repetition, side] for repetitions
   0, 1, 2 and sides 0, 1. Refit at that same α each time. Permuting
   positions preserves the entire vector of label counts because the
   permutation is bijective. It breaks the link between identities and
   learned assignments. It does not preserve total ratings per cluster.
3. Set α to zero. Repeat with the learned assignment, the first permuted
   assignment and the one-group SVD++ control. Require identical hashes
   of both biases and all three individual factor tables at **every**
   epoch, matching validation curves and final raw predictions.

At α = 0 the user vector is p plus the normalized sum of individual
history factors, and the item vector is q. All terms carrying cluster
coordinates vanish. For equal individual states the residuals therefore
agree. The next bias and individual factor updates depend on the same
state, rating and residual, with identical penalties. Induction over
the common order establishes equality. Group parameters may still
shrink. They cannot feed back into those updates. For grouped SGD the
same argument applies to the individual affine recurrence in each block.

## Development check

Use MovieLens 100K split 1103, training seeds 1, 3 and 7. Use the frozen
CB reference with user order, rank 96, α = 0.08 and all 18 epochs. Verify
the seed-1 learned trajectory against `ba3a196`. Report final clipped
validation RMSE of each fit. Within each seed subtract the mean of the
three permuted RMSEs from learned RMSE, then separately subtract zero-α
RMSE from learned RMSE. Average each difference across the three seeds
and report its sample SD. Negative favors learned assignments. Never
average predictions across permutations or select an epoch here.

This small check is exploratory. The permutations share a split and an
initialization within seed. They are neither independent model seeds nor
a test of significance. The zero contrast also changes the individual
factor weight and group participation. Only the permutation contrast
holds both fixed. No hyperparameter selection or held-out scoring.

Run from a clean checkout within the study's single-core allocation.

```sh
out=artifacts/benchmarks/ablation-100k
mkdir "$out" || exit 1
for seed in 1 3 7; do
    taskset -c "$CPU" python -m scripts.profile_models ml100k cb --ablation \
        --overrides '{"sgd_order":"user"}' --seed "$seed" > "$out/$seed.json" || exit 1
done
```

The driver stops on any zero-weight discrepancy. The learned assignment
is computed once per seed and reused. These runs cannot support timing
comparisons between methods.

## MovieLens 100K observations

Revision `9de5f30`, U300 CPU 1, three seeds, 21 fits. Each of the
three zero-weight assignments produced identical individual state
hashes at every one of the 18 checkpoints within each seed. The zero
curves and raw prediction hashes also agreed. The seed-1 learned
curve reproduced all 18 earlier validation RMSEs. The [full
curves](../cluster-control-100k.csv) give all nine permutations.

| Seed | Learned | Permuted mean | Zero | Learned − permuted | Learned − zero |
|---|---:|---:|---:|---:|---:|
| 1 | 0.910055 | 0.910638 | 0.918714 | −0.000583 | −0.008659 |
| 3 | 0.909264 | 0.910294 | 0.917194 | −0.001030 | −0.007930 |
| 7 | 0.910700 | 0.911220 | 0.918362 | −0.000521 | −0.007662 |
| Mean | 0.910006 | 0.910717 | 0.918090 | −0.000711 | −0.008084 |
| Seed SD | 0.000719 | 0.000468 | 0.000796 | 0.000278 | 0.000516 |

At the prespecified endpoint, learned clusters beat all nine individual
permutations. The mean advantage over shuffled assignments was smaller
than 0.001 RMSE. Most of the observed gap to zero remained even with
shuffled labels. Assigning the whole gap to the information in the
learned labels would therefore be misleading.

The complete curves show why the endpoint matters. Mean zero-weight
RMSE was lower than learned RMSE at epochs 1–12, then higher at epochs
13–18. At epoch 12 the two means were 0.909546 and 0.910583 respectively.
By epoch 18 the zero-weight mean had deteriorated by 0.008544. The
crossover is a descriptive observation after inspecting the curves.
No stopping rule was selected. A tuned comparison must still choose
each method's step separately and evaluate it on independent runs.
