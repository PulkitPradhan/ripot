# RIPOT

RIPOT helps contributors investigate whether a public GitHub issue is worth
working on. It gathers the issue, maintainer guidance, discussions, and related
pull requests so a contributor can check for claims, restrictions, duplicate
work, or an existing fix before spending time on a patch.

Use its evidence to make your own decision. Check the current issue and
repository policy before acting. Avoid automated comments, mass issue claiming,
and duplicate pull requests.

## CPU setup

Install Git and uv, then run these commands from the checkout. Python 3.12 is
required.

```bash
uv sync --locked --python 3.12 --extra eval
uv run ripot --help
uv run ripot doctor
uv run ripot collect --repo OWNER/REPO --limit 20
uv run ripot dataset build --db data/raw/ripot.sqlite3 \
  --output data/processed/candidates.jsonl --weak-label
uv run ripot dataset stats --input data/processed/candidates.jsonl
```

Keep credentials and generated data out of Git. Review the evidence with
`ripot dataset annotate` before trusting a triage label.

## Data flow

| Stage | Implementation |
| --- | --- |
| Collect | The GitHub collector reads repository policies, issues, comments, timeline events, and related pull requests. |
| Store | SQLite holds evidence and the conditional HTTP cache locally. |
| Construct and review | The dataset pipeline assembles evidence IDs, records provenance, and supports weak labels and manual annotation. |
| Evaluate | The CPU harness runs rules or classical ML and reports grouping checks, coverage, abstention, and recommendation metrics. |
| Optional model | The structured inference interface and guarded LoRA training entry point are research infrastructure. |

## GitHub access and local privacy

Use anonymous REST for public repositories when its rate limit is sufficient.
For higher limits or optional GraphQL enrichment, set a dedicated
`RIPOT_GITHUB_TOKEN` through your environment or an ignored `.env` file.
`GITHUB_TOKEN` is accepted for compatibility. Enable GitHub CLI credential
fallback only when intended, with `ripot collect --use-gh-cli` or
`RIPOT_USE_GH_CLI=true`.

Use a fine-grained token restricted to the necessary repositories and read access.
Public-resource access is included in fine-grained tokens. Where repository
permissions are needed for the requested resources, use **Metadata**, **Issues**,
**Pull requests**, and **Contents** with read permissions only. [GitHub issues API](https://docs.github.com/en/rest/issues/issues#list-repository-issues) · [GitHub pull requests API](https://docs.github.com/en/rest/pulls/pulls#get-a-pull-request) · [GitHub contents API](https://docs.github.com/en/rest/repos/contents#get-repository-content) · [GitHub GraphQL authentication](https://docs.github.com/en/graphql/guides/forming-calls-with-graphql#authenticating-with-graphql)

Collection is read-only. The collector verifies public visibility before
requesting repository and related evidence. Visibility can change between GitHub
requests, so use credentials without private access when available. Public text
can still contain secrets and personal information. Store databases and exports with
restricted access and review material before sharing it. [Data sources and governance](docs/DATA_SOURCES.md) · [Security policy](SECURITY.md)

## Research status

The historical v1 manifest reports 420 weakly labelled samples across 12
repositories and 11 repository families. It records zero human-verified samples.
Proxy metrics describe agreement with heuristic targets. Human-verified
recommendation quality, trained-model performance, and model-level
prompt-injection resistance are **NOT EVALUATED**. The temporal checks have
limits where historical GitHub state or edits cannot be reconstructed.
Strict evaluation and training preparation require versioned point-in-time
snapshot JSONL. Current SQLite aggregates remain useful for local triage.

The project includes configuration and safeguards for optional BF16 LoRA training.
Future work includes collecting time-consistent snapshots, independent human
annotation, and held-out evaluation. [Evaluation protocol](docs/EVALUATION_PROTOCOL.md) · [Training guide](docs/TRAINING.md)

## Development and licensing

Use the full CPU verification suite before opening PRs. The repository currently
has no project-wide software license. Source datasets and model components have
their own terms. [Contributing](CONTRIBUTING.md) · [Development environment](docs/ENVIRONMENT.md)
