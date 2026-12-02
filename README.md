# ripot

**ripot** is a local-first, evidence-driven open-source contribution intelligence agent built with Python 3.12. It investigates GitHub issues alongside comments, timeline events, competing pull requests, and contribution guidelines to distinguish genuinely actionable contribution opportunities from claimed, restricted, duplicated, or already-resolved issues.

## Objective

- Collect verifiable GitHub evidence cleanly via read-only, rate-limit-aware REST and GraphQL clients.
- Ground every triage decision in cited, inspectable repository evidence while treating all external repository text as untrusted data.
- Benchmark deterministic rules and classical ML baselines on leakage-free splits before fine-tuning **`Qwen/Qwen3.5-2B`** via **BF16 LoRA**.

## Hardware & Power Guardrails

- **AC Power Policy:** Local GPU training and heavy CUDA inference must **not** run on battery power (`ACAD/online = 0`). `training/train.py` and `training/preflight.py` refuse execution unless **both** AC power is verified (`online == 1`) and explicit authorization (`RIPOT_AUTHORIZE_TRAINING=true` + `--authorize-training`) is supplied.
- **Tight Disk Budget:** Root filesystem free space on the development laptop is ~18 GiB (`docs/ENVIRONMENT.md`). Heavy CUDA/ML packages (`[project.optional-dependencies].ml`, `unsloth`) are intentionally isolated from the Phase 1 CPU `.venv`.

## Setup with `uv`

```bash
# Install core + dev + CPU evaluation dependencies (Python 3.12)
uv sync --python 3.12 --extra eval

# Copy environment template if needed (never commit .env)
cp .env.example .env
```

## Project Layout

```text
ripot/
├── src/ripot/
│   ├── config.py          # Typed runtime configuration via pydantic-settings
│   ├── cli/               # Typer CLI: doctor, collect, dataset, eval
│   ├── github/            # Async read-only REST/GraphQL client, collector, sanitizer
│   ├── discovery/         # Bounded GH Archive & SWE-bench semantic source adapters
│   ├── evidence/          # Evidence extraction, policy checks, weak-label heuristics
│   ├── verification/      # Structured predictions, future-event guards, rule classifier
│   ├── datasets/          # Versioned Pydantic dataset schema, builder, JSONL/manifest store
│   ├── inference/         # Provider-independent Qwen/Qwen3.5-2B inference interface & parser
│   └── storage/           # SQLite persistence, HTTP ETag cache, resumable runs
├── training/              # BF16 LoRA config, SFT prep, AC-power/auth preflight, train.py
├── evaluation/            # Leakage-free splits, metrics, resource hooks, baselines, benchmark
├── data/                  # Local raw/processed data (gitignored) + safe manifests/
├── tests/                 # Unit, integration, and fixture tests
└── docs/                  # Architecture, data sources, evaluation, training, handoff & learn guides
```

## CLI Commands

```bash
# System, power, GPU, git/gh, and dependency diagnostics
uv run ripot --help
uv run ripot doctor
uv run ripot doctor --json

# Read-only GitHub collection into SQLite
uv run ripot collect --repo OWNER/REPO --limit 20

# Build, inspect, validate, annotate, and export datasets
uv run ripot dataset build --db data/raw/ripot.sqlite3 --output data/processed/candidates.jsonl --weak-label
uv run ripot dataset stats --input data/processed/candidates.jsonl
uv run ripot dataset validate --input data/processed/candidates.jsonl
uv run ripot dataset annotate --input data/processed/candidates.jsonl --output data/processed/human_verified.jsonl
uv run ripot dataset export --input data/processed/human_verified.jsonl --output data/processed/verified_export.jsonl --verified-only
uv run ripot dataset fetch-gharchive --hour 2026-11-01-12 --output data/raw/gharchive_sample.jsonl --limit 100

# CPU-safe leakage-free baseline evaluation
uv run ripot eval --baseline rules
uv run ripot eval --baseline classical-ml --split val

# Training dry-run (CPU-safe) and preflight guard check
uv run python training/train.py --config training/configs/qwen3_5_2b_bf16_lora.yaml --dry-run
```

## Documentation

- [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) — Verified hardware, OS, toolchain, and power state
- [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) — GitHub APIs, GH Archive, SWE-bench, and Hugging Face dataset evaluations
- [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) — Leakage prevention, metrics, abstention accounting, and error analysis
- [`docs/MODEL_RESEARCH.md`](docs/MODEL_RESEARCH.md) — Blackwell `sm_120` compatibility and `Qwen/Qwen3.5-2B` BF16 LoRA decision
- [`docs/TRAINING.md`](docs/TRAINING.md) — Isolated training setup, preflight guardrails, and post-quantization benchmarking
- [`docs/HANDOFF.md`](docs/HANDOFF.md) — Phase 1 -> Phase 2 engineering handoff
- [`docs/LEARN.md`](docs/LEARN.md) — Beginner-friendly architectural walkthrough

## Quality Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests evaluation training
uv run pytest
```
