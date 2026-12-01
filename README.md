# ripot

**ripot** is an evidence-grounded repository discovery, triage, and verification pipeline built with Python 3.12.

## Objective

- Collect verifiable metadata and repository evidence from GitHub cleanly and reproducibly.
- Ground every triage and verification claim in retrieved, inspectable repository evidence while treating external repository text as untrusted data.
- Support deterministic CPU-based evaluation and reproducible dataset construction before any GPU fine-tuning or local model inference.

## Hardware & Power Guardrails

- **Battery / AC power policy:** Local GPU training and heavy inference jobs must **not** run on battery power (`ACAD/online = 0`). Training scripts refuse to execute unless **both** AC power is connected and explicit authorization (`RIPOT_AUTHORIZE_TRAINING=true`) is provided.
- **Tight disk budget:** Root disk capacity on the development workstation has limited free space (~18 GiB available). Heavy CUDA/ML dependencies (`[project.optional-dependencies].ml`) are isolated and **not** installed into `.venv` during Phase 1.

## Setup with `uv`

```bash
# Install core + dev + lightweight CPU evaluation dependencies (Python 3.12)
uv sync --python 3.12 --extra eval

# Copy environment template if needed (never commit .env)
cp .env.example .env
```

## Project Layout

```text
ripot/
├── src/ripot/
│   ├── config.py          # Typed runtime configuration via pydantic-settings
│   ├── cli/               # Typer CLI entrypoint & diagnostics (`ripot doctor`)
│   ├── github/            # GitHub API client & rate-limit handling (upcoming)
│   ├── discovery/         # Candidate repository discovery (upcoming)
│   ├── evidence/          # Evidence extraction & normalization (upcoming)
│   ├── verification/      # Evidence-grounded verification checks (upcoming)
│   ├── datasets/          # Dataset builders & manifest generation (upcoming)
│   ├── inference/         # Model inference adapters (upcoming)
│   └── storage/           # SQLite persistence layer (upcoming)
├── training/              # Fine-tuning entrypoints & configs (guarded for AC + auth)
├── evaluation/            # Baselines, metrics, and benchmark harness
├── data/                  # Local raw/processed/manifest directories (gitignored)
├── tests/                 # Unit, integration, and fixture tests
└── docs/                  # Environment records and architecture notes
```

## CLI Commands

```bash
# Show available CLI commands and options
uv run ripot --help

# Run system, power, GPU, git/gh, and package diagnostics
uv run ripot doctor

# Emit machine-readable JSON diagnostics
uv run ripot doctor --json
```

## Quality Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests evaluation training
uv run pytest
```

## Phase 1 Status

- **Gate 1 (Project Foundation):** In progress / scaffolded — repository structure, packaging, configuration, CLI foundation (`ripot --help`, `ripot doctor`), CI workflow, and hardware/environment documentation.
- Later gates will add storage, GitHub collection, discovery, evidence extraction, verification, dataset manifests, and guarded training/evaluation pipelines.
