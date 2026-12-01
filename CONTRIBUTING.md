# Contributing to `ripot`

## Development Workflow

1. Create a branch off `main` (e.g., `feat/<scope>`, `fix/<scope>`, `chore/<scope>`).
2. Set up the Python 3.12 environment with `uv`:
   ```bash
   uv sync --python 3.12 --extra eval
   uv run pre-commit install
   ```
3. Make focused, modular, strictly typed changes following PEP 8.
4. Add unit or integration tests under `tests/unit/` or `tests/integration/`.

## Conventional Commits

Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages and PR titles:

- `feat: ...` — new functionality
- `fix: ...` — bug fix
- `chore: ...` — tooling, dependencies, repo maintenance
- `docs: ...` — documentation only
- `test: ...` — adding or updating tests
- `refactor: ...` — code change without altering behavior

## Branch & PR Policy

- Do not push directly to `main`; open a pull request from a feature/chore branch.
- Never commit secrets (`.env`, tokens), raw/processed datasets, SQLite databases, or model weights.
- CI must pass on every pull request before merge.

## Testing & Linting Commands

```bash
# Lint & formatting
uv run ruff check .
uv run ruff format --check .

# Strict type checking
uv run mypy src tests evaluation training

# Test suite
uv run pytest
```
