# CB-SVD++

A C++23 implementation of [Mirbakhsh and Ling's rating predictor](https://www.csd.uwo.ca/~xling/papers/RecSys13.pdf)
with a Python interface. One fixed weight mixes individual and cluster
factors for users, items and implicit feedback. The [model specification](docs/math/models/cb_svdpp.md)
spells out the choices left open by the paper.

## MovieLens 1M

CB-SVD++ reached **0.841500 test RMSE** across five training seeds.
The paired reduction against tuned SVD++ was 0.001837 (95% user
bootstrap interval 0.001460 to 0.002213). The comparison with Bayesian
MF was inconclusive on RMSE. Bayesian MF achieved the lowest MAE.

| Model | Test RMSE | Test MAE |
| --- | ---: | ---: |
| CB-SVD++ | 0.841500 | 0.658328 |
| SVD++ | 0.843337 | 0.659950 |
| Earlier CB-SVD++ profile | 0.855163 | 0.670885 |
| Bayesian MF | 0.841667 | 0.656356 |

All models used the same 99,996 held-out ratings. See the [individual
runs and limitations](docs/classic-results.md), [selection curves](docs/classic-development.md)
and [evaluation protocol](docs/classic-study.md).

See the [prospective three-model study](docs/scaling-study.md) for the next comparison.

## CPU performance

On one Intel U300 performance core the median time for the 1M benchmark
fell from 98.76 to 55.93 seconds and peak RSS from 2,075 to 343 MiB.
This workload includes cluster induction, one target epoch and scoring.
All ten pairs produced identical parameter and prediction digests.
The [scaling runs](docs/classic-performance.md#scaling-beyond-1m) completed
one pass over 8.0 and 16.0 million training ratings on MovieLens 10M and
20M. See the [build flags, paired measurements and limitations](docs/classic-performance.md).

## Build and verify

Use Python 3.10 or later, a C++23 compiler and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --extra dev --locked
uv run --no-sync pytest -q tests/unit/test_cb_math.py tests/unit/test_cb_svdpp.py
uv run --no-sync pytest -q
```

After C++ edits, repeat the sync with `--reinstall-package recsys-paper-lab`.
The [Float64 reference](tests/support/cb_reference.py) differentiates the
loss over individual history items. Tests compare central differences,
one native update, complete epochs and the reduction to SVD++.

Given a training split `train` of type [RatingsData](src/recsys_lab/data/processed.py),
fit the clusters once and pass their assignments to the predictor.

```python
from pathlib import Path
from recsys_lab.clustering.latent_kmeans import induce_train_only_clusters
from recsys_lab.models.biased_mf import BiasedMFConfig
from recsys_lab.models.cb_svdpp import CBSVDppConfig, CBSVDppRecommender

groups = induce_train_only_clusters(
    train, induction_config=BiasedMFConfig(seed=1), algorithm="kmeans",
    n_user_clusters=80, n_item_clusters=80, kmeans_n_init=10,
)
model = CBSVDppRecommender(
    CBSVDppConfig(alpha=0.1, seed=1), user_clusters=groups.user_clusters,
    item_clusters=groups.item_clusters, n_user_clusters=80, n_item_clusters=80,
).fit(train)
model.save(Path("artifacts/local/model.npz"))
score = CBSVDppRecommender.load(Path("artifacts/local/model.npz")).predict(0, 0)
```

Snapshots contain training histories and internal IDs. Keep them private and
use the same ID mappings when scoring. Treat model arrays as immutable
during training and after fitting.

## Does clustering help predict movie ratings?

SVD++ uses the movies a person has rated as a signal about their preferences.
CB-SVD++ also lets users and movies share information with others in their
cluster. If someone has rated only a few movies, borrowing information from
similar viewers might help. It could also blur individual preferences.

On MovieLens 100K the tuned CB-SVD++ model reduced test RMSE by **0.005047**
compared with tuned SVD++. How much of that difference came from clustering?

## Historical experiments on MovieLens 100K

### Comparing tuned models

Each row averages the five official folds (`u1` through `u5`) for each of
three model seeds (1, 2, 3). The last column measures variation across those
three seed means. Lower root mean squared error (RMSE) is better.

| Model | Mean test RMSE | SD across seeds |
| --- | ---: | ---: |
| [Biased matrix factorization](docs/evidence/models/biased_mf/2026-04-15_ml100k_biased_mf_stage1_tuned_clean_multiseed.md) | 0.937111 | 0.001492 |
| [SVD++](docs/evidence/models/svdpp/2026-04-15_ml100k_svdpp_stage1_tuned_clean_multiseed.md) | 0.924015 | 0.000461 |
| [CB-SVD++](docs/evidence/models/cb_svdpp/2026-04-15_ml100k_cb_svdpp_stage1_tuned_clean_multiseed.md) | 0.918968 | 0.000917 |

The [SVD++ profile](configs/models/selected/ml100k/ml100k_svdpp_stage1.yaml)
used 80 latent dimensions. The [CB-SVD++ profile](configs/models/selected/ml100k/ml100k_cb_svdpp_stage1.yaml)
used 64, a higher learning rate and weaker regularization. The comparison
measures the combined effect of those choices. It cannot isolate clustering.

### Turning clustering off

In a separate [validation experiment](docs/evidence/reproduction/current/2026-05-03_cb_svdpp_g6_validation_grid_run.md),
the cluster weight `alpha` took three values (0, 0.025, 0.05) at each of
four cluster counts (32, 64, 80, 100). All 12 configurations used 32 latent
dimensions, two training epochs and model seed 1. Each ran on the same three
random 80/10/10 splits (seeds 1, 2, 3).

**All four top spots went to `alpha = 0`**, which switches off the cluster
contribution. The [selected configuration](configs/models/selected/ml100k/ml100k_cb_svdpp_g6_validation_selected.yaml)
averaged 0.956612 validation RMSE and subsequently
[0.959567 test RMSE](docs/evidence/reproduction/current/2026-05-03_cb_svdpp_g6_outer_benchmark_run.md).
The random splits and training budget differ from the official-fold experiment
above, so the scores belong to separate comparisons.

Mean validation RMSE ranged from 0.956612 to 0.957145 even with clustering
switched off. How can the cluster count matter at zero weight? The
original training loop used one random generator
to initialize factors and shuffle ratings. Larger cluster tables consume more
random draws before the first shuffle. Even with the same seed, the optimizer
can see ratings in a different order.

## Try the control experiment

Run `uv run --no-sync pytest -q -s tests/unit/test_cluster_ablation.py`.
The [control](tests/unit/test_cluster_ablation.py) compares two and three
clusters on nine synthetic ratings. The Python API now draws cluster
initialization and rating order from independent random streams.
Existing YAML profiles retain the historical stream unless they specify
`legacy_rng: false` at the top level.

| Cluster weight | Random streams | Maximum prediction difference |
| ---: | --- | ---: |
| 0 | Historical | 0.003210 |
| 0 | Independent | 0.000000 |
| 0.05 | Independent | 0.007480 |

Changing the assignments affects predictions at positive weight. Whether
the change improves accuracy requires a paired held-out comparison.

## Data and methods

The repository includes six [models](src/recsys_lab/models/registry.py) for
explicit ratings. It uses training data to construct histories and clusters.
The [model equations](docs/math/models/cb_svdpp.md) and
[departures from the paper](docs/methodology/deviations_from_paper.md) describe
the implementation. The experiments measure rating errors. They do not
evaluate recommendation rankings or forecasts of future behavior.

The MovieLens scores above come from historical runs. The repository includes their
[experiment notes](docs/evidence/current_evidence_index.md) and configurations.
MovieLens data and generated run directories are excluded. See the
[report](docs/report/project_report.md) and [evaluation protocol](docs/evaluation_protocol.md)
for split definitions, resource limits and the larger datasets.

For local experiments, `uv run --no-sync recsys-lab train --help` lists the
inputs for training a model. [Contributing](CONTRIBUTING.md) describes how
to record the configuration and results.

<details>
<summary>Benchmark coverage and development checks</summary>

Current clean benchmark anchors:

| Dataset | Coverage |
| --- | --- |
| `ml100k` | Clean multi-seed anchors for biased MF, SVD++, CB-SVD++ and CB-ASVD++. |
| `ml1m` | Clean matched multi-seed comparison for `biased_mf` vs `cb_svdpp`. |
| `ml10m` | The comparison covers the two documented transfer profiles. |
| `ml20m` | Resource limits prevented a complete comparison. |

The [results matrix](docs/publish_readiness_matrix.md) makes no final `ml1m cb_asvdpp` benchmark-anchor claim.
The historical release tag is `submission-2026-05-02-r10`.

```sh
uv run --no-sync ruff check .
uv run --no-sync pytest -q
uv run --no-sync mypy --ignore-missing-imports --follow-imports=skip --no-incremental src/recsys_lab/utils/paths.py src/recsys_lab/metrics/errors.py src/recsys_lab/config/loader.py
```

The Mypy command is a scoped smoke gate only. It checks the three files listed above.

</details>

The [MIT license](LICENSE) covers the project code and documentation.
External datasets and papers retain their own terms.
