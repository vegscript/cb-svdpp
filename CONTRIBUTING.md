# Contributing

Start with the [project plan](docs/project_master_plan.md) and
[repository guidelines](docs/repo_governance.md). Use the [README](README.md)
to install the locked environment and run the checks. The research notes
include both English and German documents.

## Changing a model

1. Check the [notation](docs/math/notation.md), the model specification in
   [docs/math/models](docs/math/models), the [objective](docs/math/objective_functions.md)
   and the [update rules](docs/math/update_rules.md). Document the predictor,
   regularization, optimizer and limiting cases before changing the implementation.
2. Keep shared equations in one implementation under `src/`. Keep experiments
   in `configs/` and command-line helpers in `scripts/`. Avoid alternate
   implementations in notebooks or wrappers.
3. Add a focused test under `tests/`. Include a regression case for a bug,
   a reference comparison for a numerical change, and a determinism check
   for any seeded operation. Run the relevant tests after each change.
4. Record [departures from the papers](docs/methodology/deviations_from_paper.md).
   Distinguish an exact reproduction from an interpretation or extension.
   Keep the specification and code consistent before drawing conclusions.

## Running an experiment

Follow the [environment](docs/environment_contract.md),
[data and split](docs/data_and_split_contract.md) and
[evaluation](docs/evaluation_protocol.md) rules. Use the locked dependencies
and a device profile. Keep data under `data/` and generated files under
`artifacts/`. Check memory use before starting a large job. Stream the data
or reduce the workload if it would use more than 80% of local RAM.
Stop only processes you started for the experiment.

Fit clusters and histories on training observations. Choose hyperparameters
on validation data and reserve test ratings for the frozen configuration.
Record any change to the split, metric, seeds, precision or hardware in a
dated note. Verify split and mapping changes against the corresponding
schemas and manifests.

Compare changes against a baseline. For performance work, measure time and
memory before and after the change on the same hardware. Prefer algorithmic
improvements and sparse or compiled operations where profiling warrants them.

## Reporting results

Use the [file naming rules](docs/naming_conventions.md) and
[manifest format](docs/manifest_contract.md). A published result needs a
run or benchmark manifest, the command, dataset, split, seeds, model and
device profiles, and measured metrics. Reuse an existing run only from a
clean checkout at the same commit with matching effective configuration,
data, split, seeds and precision.

Keep the [report](docs/report/report_contract.md) and supporting notes
consistent. Report negative results and failed resource checks. State which
checks ran and which remain open. Keep changes focused and avoid unrelated
formatting edits. Use plain ASCII for project documentation by default.
