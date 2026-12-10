# Contributing to RIPOT

Check open issues and pull requests for overlapping work before starting. Follow
maintainer instructions for claiming issues, discussing significant changes,
and submitting pull requests. Use RIPOT evidence as a starting point for
manual review. Avoid automated outreach, mass issue claiming, and duplicate PRs.

## Development

Create a focused branch from `main` and use a purpose-driven name such as
`fix/collection-policy`. Use Conventional Commits and a descriptive PR title.
Preserve authorship and any required attribution. [Repository workflow](AGENTS.md)

```bash
uv sync --locked --python 3.12 --extra eval
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests evaluation training
uv run pytest
```

Use synthetic fixtures and mocked HTTP for network security tests. Keep
credentials, raw and processed data, evaluation artifacts containing evidence,
and model weights out of commits. Reproduction details involving real sensitive
data belong in the private reporting process. [Security policy](SECURITY.md)

## Pull requests

Record the problem, root cause, implementation, compatibility impact,
limitations, and verification results. Wait for passing CI, independent review,
and owner approval before merging.
