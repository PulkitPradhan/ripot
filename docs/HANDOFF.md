# Engineering handoff

The public RIPOT repository contains the collection pipeline, local annotation
workflow, CPU benchmark harness, and optional inference and training scaffolding.

| Area | Entry points | Current scope |
| --- | --- | --- |
| Collection | `ripot collect`, `ripot.github` | Bounded GitHub issue, policy, comment, timeline, and related-PR evidence in SQLite |
| Dataset | `ripot dataset`, `ripot.datasets` | Construct evidence samples, inspect and annotate decisions, and export reviewed data locally |
| Evaluation | `ripot eval`, `evaluation/` | Rules and classical-ML baselines, grouped split checks, and abstention and recommendation metrics |
| Inference and training | `ripot.inference`, `training/` | Structured inference interface, training configuration, CPU dry run, and guarded GPU entry point |

The shipped v1 manifest records a historical dataset with 420 weak labels from
12 repositories and 11 repository families. Human-verified performance and
model-level prompt-injection resistance are **NOT EVALUATED**. The next research
step is to collect time-consistent snapshots and have humans annotate them
before publishing held-out performance. See [evaluation protocol](EVALUATION_PROTOCOL.md)
and [dataset sources](DATA_SOURCES.md).

For setup and working agreements, see [development environments](ENVIRONMENT.md)
and [contributing](../CONTRIBUTING.md).
