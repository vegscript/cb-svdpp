# Does clustering help SVD++ predict movie ratings?

SVD++ uses the movies a person has rated as a signal about their preferences.
CB-SVD++ also lets users and movies share information with others in their
cluster. If someone has rated only a few movies, borrowing information from
similar viewers might help. It could also blur individual preferences.

On MovieLens 100K the tuned CB-SVD++ model reduced test RMSE by **0.005047**
compared with tuned SVD++. How much of that difference came from clustering?

## Two experiments on MovieLens 100K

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
[training loop](src/recsys_lab/models/cb_svdpp.py) uses one random generator
to initialize factors and shuffle ratings. Larger cluster tables consume more
random draws before the first shuffle. Even with the same seed, the optimizer
can see ratings in a different order.

## Try the control experiment

With [uv](https://docs.astral.sh/uv/) installed, run these commands from the
repository root. The tests generate their own ratings and need no MovieLens files.

```sh
uv sync --extra dev --locked
uv run --no-sync recsys-lab bootstrap-check
uv run --no-sync pytest -q -s tests/unit/test_cluster_ablation.py
uv run --no-sync pytest -q tests/integration/test_unified_pipeline_smoke_all_models.py
```

The [control](tests/unit/test_cluster_ablation.py) trains on nine ratings with
two and three clusters. It records the order of the ratings in the first
run and replays it in the second. The table shows the largest absolute
difference between the two models' predictions on those nine ratings.

| Cluster weight | Order of ratings | Maximum difference |
| ---: | --- | ---: |
| 0 | Default shuffle, same seed | 0.003210 |
| 0 | Identical order | 0.000000 |
| 0.05 | Identical order | 0.012487 |

This explains how scores *can* differ at zero weight. The last row shows that
the predictions respond to clustering. To measure whether they improve, the
next comparison should vary only `alpha` within each MovieLens split and
model seed, then report paired differences in held-out RMSE.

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
