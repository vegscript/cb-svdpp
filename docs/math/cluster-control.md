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

## Separating shared updates from the starting values

The permutation control changes both the initial group vectors seen
by each ID and which IDs subsequently update the same parameters.
Separate these effects in a validation-only diagnostic. Keep one
common α and the original SGD recurrence. Use the same learned
assignments and three permutations, split, seeds, rank, penalties,
initial draws and 18 grouped epochs as above. Report epoch 18 as
the endpoint and epoch 12 as a secondary check motivated by the
observed crossover. Neither checkpoint is selected for deployment.

For an assignment, start all four runs from the same model. Keep
each group table shared (1) or copy its initial rows to separate
IDs (0). The first index denotes user factors. The second denotes
the item and implicit item factors together. In the latter control
every distinct history item has multiplicity one, including when
the same rating pair appears more than once. No new factors are
sampled. Each copy is updated by the usual equation. These controls
are excluded from model selection.

For initial table C and label map g, copy C[g(j)] to row j.
The explicit vectors seen by each user and item are unchanged.
For a history H the sum of those copies is

    Σ_{j∈H} C[g(j)] = Σ_c |{j∈H : g(j)=c}| C[c].

Thus all four initial predictions coincide in real arithmetic. By
the chain rule the data derivative of a tied row at this point is
the sum of the derivatives of the corresponding copies. With m items
from a group, a shared gradient contribution m v changes the history
sum by m² v. Separate copies contribute m v in total. Shrinkage is
applied once per touched row in either representation. Comparing
the trajectories therefore measures the combined effect of tying,
including exposure to regularization and the change in parameter
count. It does not isolate a causal effect of semantic similarity.

Let Rᵢⱼ denote clipped validation RMSE. Average each marginal change
over the two orders of enabling sharing. Define

    U = ((R₁₀ − R₀₀) + (R₁₁ − R₀₁)) / 2
    I = ((R₀₁ − R₀₀) + (R₁₁ − R₁₀)) / 2
    J = R₁₁ − R₁₀ − R₀₁ + R₀₀.

Expansion gives U + I = R₁₁ − R₀₀. J measures how much either
marginal changes when the other side is shared. Each term U and I
already includes half this interaction. For any statistic X let
ΔX be learned minus the mean over the three permutations within a
seed. Then ΔR₁₁ = ΔR₀₀ + ΔU + ΔI. When neither side shares rows,
only the assignment-dependent initialization remains. Average
contrasts across the three seeds and report sample SD. A negative
difference favors the first arm.

Require finite values, initial raw score differences at most 1e−12,
and exact reproduction of all 216 previously recorded positive-α
RMSEs for the fully shared arm. Use an independent per-rating gradient
on a repeated-pair fixture and check both the initial identity and the
first update for each arm at float64 tolerance 2e−12. Require each
contrast decomposition to close within 1e−14. No significance claims.

Run `python -m scripts.check_sharing` on a clean native build, with
the same library limits and single pinned CPU. The script emits CSV
for every epoch, checks the shared trajectory against the earlier
measurements and uses an independent stable sort for the user order.
The [unit tests](../../tests/unit/test_cluster_control.py) use a
separate derivative calculation, including three distinct history
items assigned to one cluster and a repeated user–item pair.

### Sharing results on 100K

At `f4d3afb`, all 48 trajectories passed the initial check. All
216 shared validation scores matched the original curves exactly.
The [two checkpoints](../cluster-sharing-100k.csv) give every cell
by assignment and seed. The 216 decompositions also agreed with
the separate calculation (main effect relative to R₀₀ plus half
the interaction) within 1e−14.

| Epoch | Assignment | R₀₀ | R₀₁ | R₁₀ | R₁₁ | R₁₁ − R₀₀ |
|---|---|---:|---:|---:|---:|---:|
| 12 | Learned | 0.911489 | 0.910817 | 0.911238 | 0.910583 | −0.000906 |
| 12 | Permuted | 0.911521 | 0.911563 | 0.911554 | 0.911596 | +0.000074 |
| 18 | Learned | 0.910558 | 0.910055 | 0.910484 | 0.910006 | −0.000552 |
| 18 | Permuted | 0.910593 | 0.910654 | 0.910656 | 0.910717 | +0.000125 |

The first three rows below add to the fourth before rounding. Each
column uses the three within-seed contrasts. SD measures variation
across training seeds, conditional on this split.

| Learned minus permuted | Epoch 12 mean | SD | Epoch 18 mean | SD |
|---|---:|---:|---:|---:|
| Assignment-dependent start ΔR₀₀ | −0.000032 | 0.000053 | −0.000034 | 0.000158 |
| User sharing ΔU | −0.000275 | 0.000006 | −0.000125 | 0.000115 |
| Item and implicit sharing ΔI | −0.000706 | 0.000179 | −0.000552 | 0.000297 |
| Total ΔR₁₁ | −0.001013 | 0.000214 | −0.000711 | 0.000278 |
| Interaction ΔJ, already allocated | +0.000017 | 0.000003 | +0.000024 | 0.000005 |

At epoch 18, item and implicit sharing account for 77.6% of the
**mean learned-versus-permuted gap** under this allocation. The
corresponding fraction is 69.7% at epoch 12. Both ΔI and ΔU favor
the learned labels for every seed at both checkpoints. At epoch 18
the absolute effect U within learned assignments changes sign across
seeds. The relative advantage over random assignments can reflect
damage from random sharing as well as a gain from learned sharing.

The denominator is the 0.000711 RMSE gap to permutation at epoch 18,
not the much larger gap to zero α. Explicit and implicit item rows
were switched together. This experiment cannot distinguish their
individual effects, infer an optimal weight or establish transfer
to a larger release. All fits used the single original α = 0.08.

## Separating explicit item factors and implicit feedback

Retain the preceding 100K protocol, three seeds, four assignments per
seed and checkpoints at epochs 12 and 18. Keep α = 0.08 throughout.
Use a third binary switch. R(u,q,y) denotes validation RMSE for user
factors P, explicit item factors Q and implicit history factors Y,
in that order. A zero gives each entity its own copy of the group's
initial row. A one shares updates. Q uses the target item's row,
while Y uses the rows of all distinct items in the user's history.
Either table can therefore be copied independently in the diagnostic.
The two tables have equal allocated height in the native kernel.
When their numbers of active rows differ, fill the unused tail of the
smaller table with zeros. No ID or history may reference that tail.
Do not export these diagnostic states as fitted models.

For u = 0,1 define the explicit contribution

    Q(u) = [(R(u,1,0) − R(u,0,0)) + (R(u,1,1) − R(u,0,1))] / 2.

Exchange the last two indices to obtain Y(u). Average over u to get
Q and Y. Adding the two equations cancels the intermediate cells,
so Q + Y equals the earlier item contribution I exactly. Keep U from
the two-switch analysis. This averages the four orders UQY, UYQ,
QYU and YQU, keeping both item switches adjacent. For each seed report
learned minus mean permuted. The paired identity is now

    ΔR(1,1,1) = ΔR(0,0,0) + ΔU + ΔQ + ΔY.

As a sensitivity check, average the marginal changes over all six
orders as well. A pure three-way interaction receives weights
(1/2, 1/4, 1/4) in the grouped calculation and (1/3, 1/3, 1/3)
in the unrestricted calculation. Terms involving one or two switches
have identical allocations because each pair occurs in either order
equally often. Report the largest change in the mean contributions.

Before measurement, compare each of the eight cases with the independent
float64 gradient over repeated items and user revisits (absolute error
≤ 2e−12). Require initial raw predictions to agree to 1e−12, finite
updates, exact replay of all 864 previously measured cells and agreement
with direct path enumeration to 1e−14. These are exploratory controls
on the development split. No profile selection or test predictions.

### Which item table accounts for the gap?

At `dbda056` run `python -m scripts.check_sharing --separate-items` under
the same single-core limits. All 96 trajectories passed the initial
prediction check. The four settings with Q and Y switched together
reproduced all 864 earlier RMSEs exactly over the 18 epochs. Direct
enumeration of marginal changes along the four grouped paths agreed
with the formulas to within 2e−17. Including the two other paths changed
the largest mean contrast by 5.48e−8 at epoch 12 and 1.03e−7 at epoch 18.

Join the [four mixed settings](../cluster-sharing-items-100k.csv) to the
[earlier four](../cluster-sharing-100k.csv) on seed, assignment and epoch.
The earlier r00, r01, r10 and r11 correspond to r000, r011, r100 and r111.
The new item and implicit columns give Q and Y. Their sum recovers the
earlier item column. The table shows paired RMSE differences and sample
standard deviations across three training seeds.

| Learned minus permuted | Epoch 12 mean | SD | Epoch 18 mean | SD |
|---|---:|---:|---:|---:|
| Starting values ΔR(0,0,0) | −0.000032 | 0.000053 | −0.000034 | 0.000158 |
| User ΔU | −0.000275 | 0.000006 | −0.000125 | 0.000115 |
| Target item ΔQ | −0.000693 | 0.000160 | −0.000548 | 0.000278 |
| Implicit history ΔY | −0.000013 | 0.000020 | −0.000004 | 0.000019 |
| Total ΔR(1,1,1) | −0.001013 | 0.000214 | −0.000711 | 0.000278 |

The target-item contrast favored learned labels at both checkpoints
for every seed. It accounted for 68.4% of the mean gap at epoch 12
and 77.1% at epoch 18. At epoch 18 sharing target rows reduced mean
RMSE by 0.000526 with learned labels and increased it by 0.000022
with permuted labels, averaging over the four paths.

Sharing history rows increased mean RMSE in both cases at epoch 18
(+0.000036 learned, +0.000039 permuted). The paired difference changed
sign across seeds at both checkpoints. Its small mean gives little
evidence of a consistent benefit from the learned assignment for Y.
Every arm still uses implicit feedback. This comparison cannot tell
us what would happen if we removed it or changed α. The percentages
refer only to this validation gap at fixed settings on one 100K split.

## Do the assignment contrasts transfer to MovieLens 1M?

Repeat the [matched controls](#matched-controls) on 1M split 1103
using the same rank 96, α = 0.08, user order and seeds 1, 3 and 7.
Retain epoch 18 as the primary endpoint for comparison with 100K.
Run all arms through 23 and report epochs 13 and 23 separately.
These secondary checkpoints come from the earlier [stopping
check](implicit-blocks.md#extending-the-grouped-1m-trajectories).
Neither comparison selects a profile. Use the same epoch for all
arms within a contrast.

Require the learned and zero curves to reproduce all 23 corresponding
values per seed in the [1M traces](../sgd-stopping-1m.csv) exactly.
Require the earlier zero-weight state and prediction checks and four
distinct assignment hashes on each side per seed. Report the mean
and sample SD over seeds of each paired difference. Count directional
replication at epoch 18 only if learned RMSE is below the mean
permuted RMSE for **each** seed. Also count individual comparisons
without treating the nine permutations as independent experiments.

For learned, mean permuted and zero RMSE L, P and Z, decompose
L − Z = (L − P) + (P − Z) within each seed. Check closure within
1e−14. Only L − P holds the factor weights and group counts fixed.
Report P − Z to show how much of the fixed-epoch gap persists with
shuffled labels. This validation analysis makes no test or timing claim.

### MovieLens 1M results

At `13058be`, run the [same commands](#development-check) with
`ml1m`, a fresh output directory and
`--overrides '{"sgd_order":"user","epochs":23}'`. The 21 fits on
U300 CPU 1 passed all checks. All 138 learned and zero-weight
validation errors reproduced the earlier runs exactly. With α = 0,
all three assignments per seed gave identical individual parameter
hashes at every epoch and matching final raw predictions.
The [full curves](../cluster-control-1m.csv) include all permutations.

At epoch 18, L, P and Z are learned, mean permuted and zero-weight
RMSE. Differences use unrounded values.

| Seed | L | P | Z | L − P | P − Z | L − Z |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.836969 | 0.839013 | 0.839851 | −0.002043 | −0.000839 | −0.002882 |
| 3 | 0.837638 | 0.839711 | 0.840389 | −0.002072 | −0.000679 | −0.002751 |
| 7 | 0.837220 | 0.839050 | 0.839623 | −0.001830 | −0.000573 | −0.002403 |
| Mean | 0.837276 | 0.839258 | 0.839954 | −0.001982 | −0.000697 | −0.002679 |
| Seed SD | 0.000338 | 0.000393 | 0.000394 | 0.000132 | 0.000134 | 0.000247 |

| Epoch | Mean L − P | SD | Mean P − Z | SD | Mean L − Z | SD |
|---|---:|---:|---:|---:|---:|---:|
| 13 | −0.002683 | 0.000100 | +0.005046 | 0.000055 | +0.002362 | 0.000085 |
| 18 | −0.001982 | 0.000132 | −0.000697 | 0.000134 | −0.002679 | 0.000247 |
| 23 | −0.001426 | 0.000042 | −0.006830 | 0.000243 | −0.008256 | 0.000237 |

At epoch 18, learned labels beat the mean of the three permutations
on each seed and all nine individual permutations. The direction
replicates the 100K result. The gap to permutations was 0.001982
on 1M and 0.000711 on 100K. These releases differ in more than size
and can share ratings. This comparison cannot establish a scaling law.

The same nine comparisons favored learned labels at each secondary
checkpoint. Yet at 13, even learned labels trailed the zero-weight
model. By 23, the learned advantage over shuffled labels had shrunk
while the gap to zero had grown. The zero curve deteriorated faster.
Thus the large late advantage over zero gives a misleading estimate
of the value of learning the assignment. All 69 decompositions
closed within 1e−14, including when averaging the three paired
differences directly. The means include seed 1, whereas the earlier
stopping comparison reports only seeds 3 and 7 after selection.
