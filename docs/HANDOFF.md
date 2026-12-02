# Engineering Handoff — `ripot` (Phase 1 -> Phase 2)

This handoff summarizes the exact implemented state of **ripot** at the completion of Phase 1 (Gates 1–6) and gives the next engineer a verified starting point for Phase 2 (human verification, hard-example mining, teacher-assisted distillation, BF16 LoRA training on `Qwen/Qwen3.5-2B`, and post-quantization evaluation).

---

## 1. Repository & Branch State

- **GitHub Repository:** `https://github.com/PulkitPradhan/ripot` (private)
- **Primary Branch:** `main` (all work must go through feature branches and PRs with passing CI)
- **Python / Package Manager:** Python `3.12.15` managed by `uv` (`uv sync --python 3.12 --extra eval`)
- **Required Verification Suite (must pass before any commit/PR):**
  ```bash
  uv run ruff check .
  uv run ruff format --check .
  uv run mypy src tests evaluation training
  uv run pytest -v
  ```

---

## 2. Verified Hardware & Environment Guardrails

Measured on the development laptop (full details in [`docs/ENVIRONMENT.md`](ENVIRONMENT.md)):

- **OS:** Arch Linux (Omarchy)
- **CPU / RAM:** AMD Ryzen 7 250 w/ Radeon 780M Graphics (8 cores / 16 threads), 14 GiB RAM, 29 GiB swap
- **Root Disk:** `/dev/mapper/omarchy_root` (`222G` total, `204G` used, `18G` free — **tight disk budget**)
- **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120` Blackwell, `8151 MiB` total VRAM), Driver/KMD `615.78.08`, CUDA UMD `13.4`
- **Power State at Phase 1:** On battery (`ACAD/online = 0`)

### Active Non-Negotiable Guardrails
1. **No GPU training or heavy inference on battery power.**
   `training/preflight.py` (`run_training_preflight`) and `training/train.py` refuse execution unless **both** `RIPOT_AUTHORIZE_TRAINING=true` + `--authorize-training` **and** verified AC power (`on_ac_power is True`) pass.
2. **Isolate heavy CUDA/ML dependencies.**
   The CPU `.venv` intentionally excludes `[project.optional-dependencies].ml` and `unsloth` to preserve CI parity and the 18 GiB disk budget. Use a separate `.venv-train` on AC power with sufficient disk headroom (see [`docs/TRAINING.md`](TRAINING.md)).
3. **Untrusted external text rule.**
   All GitHub repo content, issue bodies, comments, timelines, and PR descriptions are untrusted data. Never execute snippets from collected repos. External strings are sanitized in `src/ripot/github/sanitizer.py` and delimited inside `[UNTRUSTED EXTERNAL DATA: ...]` blocks in `src/ripot/inference/prompts.py`.

---

## 3. Implemented Architecture & Key Modules

| Layer | Module(s) | Responsibility |
| --- | --- | --- |
| **Config & Diagnostics** | `src/ripot/config.py`, `src/ripot/cli/doctor.py`, `src/ripot/cli/main.py` | Typed `Settings`, secret-masked `GITHUB_TOKEN`, system/GPU/power/toolchain diagnostics (`ripot doctor [--json]`). |
| **GitHub Collector** | `src/ripot/github/{client,graphql,collector,models,sanitizer}.py` | Async read-only REST (`GET`-only) & GraphQL (query-only) client; `Link` & cursor pagination; `429`/rate-limit `403`/`5xx` `tenacity` backoff; `ETag`/`304` caching with `next_url` preservation; bounded concurrency; PR-from-`/issues` filtering (`"pull_request" in item`); `gh auth token` fallback without token leakage. |
| **SQLite Storage** | `src/ripot/storage/sqlite.py` | WAL-mode SQLite schema (`http_cache`, `repositories`, `issues`, `issue_comments`, `timeline_events`, `pull_requests`, `collection_runs`, `schema_migrations` v2), idempotent upserts, resumable `per_page`, `iter_issue_bundles`, JSONL export. |
| **Dataset Schema & Pipeline** | `src/ripot/datasets/{schema,builder,store}.py`, `src/ripot/evidence/extractor.py`, `src/ripot/discovery/sources.py` | Versioned `DatasetSample` (`1.0.0`), 7 `ClassificationLabel`s + `PRIMARY_LABEL_PRECEDENCE`, `CompletenessIndicators`, `AnnotationProvenance` (`unlabelled` / `weakly_labelled` / `human_verified` / `disputed`), invariant validation, bounded GH Archive `.json.gz` streamer, SWE-bench semantic-pair adapter (`semantic_matching_only=True`). |
| **Annotation & Dataset CLI** | `src/ripot/cli/{collect,dataset,annotate}.py` | `ripot collect`, `ripot dataset build|stats|validate|export|fetch-gharchive|annotate`. Atomic human-verified persistence strictly separated from `candidates.jsonl`. |
| **Verification & Rules** | `src/ripot/verification/{models,guards,rules}.py` | `VerificationPrediction`, `strip_future_events` (cutoff at `observed_at`), `DeterministicRuleClassifier`. |
| **Evaluation Harness** | `evaluation/{splits,configs,benchmark}.py`, `evaluation/baselines/{rules,classical_ml}.py`, `evaluation/metrics/{classification,hooks}.py`, `src/ripot/cli/eval.py` | Union-Find leakage-free splitting (repo family + shared PRs + chronological ordering), `verify_no_leakage`, `E01`–`E07` registry (`Qwen/Qwen3.5-2B` sole LLM), `ClassicalMLBaseline` (`TfidfVectorizer` + `LogisticRegression` on `train` only), full metrics + 95% bootstrap CIs + CPU-safe latency/RAM/VRAM hooks. |
| **Inference Interface** | `src/ripot/inference/{models,prompts,parser,transformers_backend}.py` | Sole-model `InferenceConfig` (`Qwen/Qwen3.5-2B`), evidence-aware untrusted prompt builder, strict JSON parser rejecting unknown/future `evidence_ids`, guarded lazy `TransformersInferenceBackend`. |
| **Training Infrastructure** | `training/{config,data,preflight,train}.py`, `training/configs/qwen3_5_2b_bf16_lora.yaml` | Validated BF16 LoRA config (`quantization_bits: null`), SFT prep excluding `test` split & unlabelled records, `compute_assistant_loss_mask` (`-100`), fail-closed preflight checks, `--dry-run`, `write_experiment_metadata`. |

---

## 4. Current Local Dataset State (Gitignored Raw/Processed + Tracked Manifest)

Collected during Phase 1 across 12 diverse repositories (`limit=35`, `--state all` each):
- **Repositories (12 / 11 families):** `Textualize/rich`, `astral-sh/ruff`, `encode/httpx`, `fastapi/fastapi`, `ggml-org/llama.cpp`, `huggingface/transformers`, `langchain-ai/langchain`, `pola-rs/polars`, `pydantic/pydantic`, `pydantic/pydantic-ai`, `pytorch/pytorch`, `vllm-project/vllm`.
- **Local SQLite (`data/raw/ripot.sqlite3`, gitignored):** 420 issues (`302` open, `118` closed).
- **Local Processed Datasets (gitignored):**
  - `data/processed/candidates_unlabelled.jsonl` (`420` `unlabelled`)
  - `data/processed/candidates.jsonl` (`420` `weakly_labelled`: `173 ACTIONABLE`, `99 EXISTING_FIX_PR`, `92 ALREADY_FIXED`, `41 NOT_ACTIONABLE`, `15 CLAIMED`; `0 human_verified`)
  - `data/raw/gharchive_sample.jsonl` (`100` bounded events from `2026-11-01-12`)
- **Tracked Safe Manifest:** [`data/manifests/dataset_v1_manifest.json`](../data/manifests/dataset_v1_manifest.json) (`processed_sha256: 2483bef24086...`, aggregate counts only, zero raw text/secrets).

> **Important:** `candidates.jsonl` contains heuristic weak labels only. **Zero samples are `human_verified` yet.** Proxy baseline runs (`E01_rules` / `E02_classical_ml`) on `candidates.jsonl` measure heuristic consistency and pipeline wiring—not true benchmark accuracy.

---

## 5. Model Strategy & Experiment Registry

- **Sole Generative LLM:** `Qwen/Qwen3.5-2B` (2.27B params, Apache 2.0, 262K context). All 4B experiments/configs were intentionally removed.
- **Initial Fine-Tuning Method:** **BF16 LoRA** (`method: bf16_lora`, `dtype: bfloat16`, `quantization_bits: null`, `lora_rank: 16`, `lora_alpha: 32`, `assistant_only_loss: true`, `gradient_checkpointing: true`, ~5 GB VRAM on RTX 5060). 4-bit QLoRA is disallowed on Qwen3.5 training due to Unsloth-documented quantization discrepancies.
- **Experiments (`evaluation/configs.py`):**
  - `E01_rules` — Deterministic Python rules (CPU-enabled)
  - `E02_classical_ml` — TF-IDF + structured features `LogisticRegression` (CPU-enabled)
  - `E03_qwen35_2b_pretrained` — Pretrained `Qwen/Qwen3.5-2B` (Phase 1 gated)
  - `E04_hybrid_rules_pretrained_2b` — Hybrid rules + pretrained `Qwen/Qwen3.5-2B` (Phase 1 gated)
  - `E05_qwen35_2b_bf16_lora` — Fine-tuned `Qwen/Qwen3.5-2B` BF16 LoRA (Phase 1 gated)
  - `E06_hybrid_rules_finetuned_2b` — Hybrid rules + fine-tuned `Qwen/Qwen3.5-2B` (Phase 1 gated)
  - `E07_qwen35_2b_quantized` — Post-finetune quantized / CPU evaluation of `Qwen/Qwen3.5-2B` (Phase 1 gated)

---

## 6. Immediate Phase 2 Action Plan

1. **Human Annotation (`human_verified.jsonl`):**
   - Run `uv run ripot dataset annotate --input data/processed/candidates.jsonl --output data/processed/human_verified.jsonl` across the 420 collected candidates (prioritizing `CLAIMED`, `NEEDS_INVESTIGATION`, `EXISTING_FIX_PR`, and ambiguous open issues), plus collect additional smaller/mid-size repositories as needed.
   - Generate a frozen, leakage-free split manifest once `human_verified.jsonl` has sufficient coverage across all 7 labels (note `CLAIMED` had 0 instances in the `val` split of `candidates.jsonl` due to repo-family grouping — inspect label balance across families before freezing `test`!).
2. **Baseline Benchmarking on Verified Ground Truth:**
   - Run `uv run ripot eval --baseline rules --strict-verified` and `uv run ripot eval --baseline classical-ml --strict-verified` to establish real CPU baseline numbers and perform initial error analysis.
3. **Hard-Example Mining & Teacher-Assisted Distillation:**
   - Mine false positives (`false_actionable_recommendation_rate`), abandoned claims, and incomplete-evidence disagreements between `E01_rules` and `E02_classical_ml`.
   - Keep any teacher-distilled records strictly in `train` (`allow_teacher_distilled: true` only after human-verified `val`/`test` splits are frozen; never evaluate on teacher labels).
4. **Isolated Training & Post-Quantization Evaluation (AC Power + Authorization Required):**
   - Free disk space (>15 GiB recommended), connect AC power, pin exact `model_revision` / `tokenizer_revision` SHAs in `training/configs/qwen3_5_2b_bf16_lora.yaml`, set up `.venv-train`, run `--dry-run`, and execute `E05` -> `E06` -> `E07` benchmarks via [`docs/TRAINING.md`](TRAINING.md).

---

## 7. Known Phase 1 Limitations

1. **Zero `human_verified` labels yet:** Proxy `E01`/`E02` metrics on `candidates.jsonl` reflect weak-label consistency (`1.0000` rec precision on `val`), not real-world precision/recall.
2. **Sparse `CLAIMED` count in current 420-issue sample:** Only `15` weak-labelled `CLAIMED` issues across the 12 sampled repos (and `0` landed in `val` under repo-family splitting); targeted sampling or human verification of comment claims is needed for reliable `claim_detection_f1`.
3. **No live GPU execution yet:** `TransformersInferenceBackend` and `training/train.py` real execution paths are tested via mocks and `--dry-run` on CPU; `torch>=2.7` / `transformers>=5` / `unsloth` / `bitsandbytes>=0.48.1` runtime integration on `sm_120` remains to be exercised in `.venv-train` on AC power.
4. **GraphQL enrichment optional:** Default `ripot collect` uses REST + optional GraphQL (`--graphql`); some cross-repo PR references without explicit issue closing links still require semantic retrieval in Phase 2.
