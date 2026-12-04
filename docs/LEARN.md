# Learning Guide: How `ripot` Works

This guide gives a clear, beginner-friendly walkthrough of what **ripot** does, how its pieces fit together, why each library was chosen, and how the data, evaluation, and future `Qwen/Qwen3.5-2B` training pipelines work.

---

## 1. What Problem Does `ripot` Solve?

When developers look for open-source issues to contribute to, standard issue trackers only show whether an issue is `open` or `closed`. In reality, an "open" issue is often **not** actually up for grabs:

- Someone already opened a pull request (`EXISTING_FIX_PR`).
- A contributor wrote `"I'm working on this"` in the comments (`CLAIMED`).
- A fix was already merged on another PR/commit, and the issue simply wasn't closed (`ALREADY_FIXED`).
- The repository's `CONTRIBUTING.md` restricts external PRs (`CONTRIBUTION_RESTRICTED`).
- A maintainer closed it as won't-fix or duplicate (`NOT_ACTIONABLE`).
- Or key evidence like timeline events or comments is missing (`NEEDS_INVESTIGATION`).

`ripot` gathers **all** of that surrounding evidence first, verifies whether an issue is genuinely `ACTIONABLE`, and cites the exact evidence IDs backing every decision.

---

## 2. End-to-End Architecture

```text
GitHub REST / GraphQL (+ GH Archive)
        │  [read-only, rate-limited, cached, sanitized]
        ▼
SQLite Store (data/raw/ripot.sqlite3)
        │  [repositories, issues, comments, timelines, PRs]
        ▼
Evidence Extractor ──► Processed Dataset (DatasetSample JSONL)
                            │
        ┌───────────────────┴───────────────────┐
        ▼                                       ▼
Weakly-Labelled / Unlabelled             Human-Verified (`ripot dataset annotate`)
(candidates.jsonl)                       (human_verified.jsonl)
        │                                       │
        └───────────► Grouped Time Splits ◄─────┘
                      (train / val / test)
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
  E01: Rules         E02: Classical ML    E03–E07: Qwen/Qwen3.5-2B
 (Deterministic)     (TF-IDF + LogReg)    (BF16 LoRA & Quantized)
```

---

## 3. Why Each Library Is Used

- **`uv`**: Fast Python environment and lockfile manager (`uv.lock`) keeping Python `3.12` reproducible across your laptop and GitHub Actions CI.
- **`httpx` + `tenacity`**: `httpx` runs async HTTP requests to GitHub (`GET`-only) with HTTP `ETag`/`304` caching; `tenacity` handles exponential backoff on `429` rate limits and transient `5xx` errors.
- **`sqlite3`**: Built-in local database (`WAL` mode) storing redacted GitHub payloads, HTTP cache headers, and resumable collection state with zero external server setup.
- **`pydantic` & `pydantic-settings`**: Strict typed schemas (`DatasetSample`, `VerificationPrediction`, `TrainingConfig`, `Settings`). Validates field types and labels. Separate evidence and provenance checks validate citations and research inputs.
- **`typer` & `rich`**: Builds the CLI (`ripot collect`, `ripot dataset annotate`, `ripot eval`) and renders clean terminal tables/panels while escaping untrusted external markup.
- **`scikit-learn` & `numpy` & `pandas`**: Powers the fast CPU classical ML baseline (`TfidfVectorizer` + `LogisticRegression`) and evaluation metrics.
- **`pytest`, `respx`, `ruff`, `mypy`**: `respx` fakes GitHub HTTP responses offline so tests never hit the network; `ruff` enforces clean formatting/linting; `mypy` enforces strict static types.
- **`transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `unsloth` (future `.venv-train`)**: Isolated for GPU fine-tuning and post-training quantization on AC power so Phase 1 CPU work stays fast and lightweight.

---

## 4. The Dataset Pipeline & Why Provenance Matters

RIPOT records whether labels came from heuristics or human review. Check the provenance before comparing results:

1. **Collection (`ripot collect`)**: Fetches issues, comments, timeline events, `CONTRIBUTING.md`, and cross-referenced PRs. Importantly, GitHub's `/issues` endpoint returns pull requests too — `ripot` filters those out using `"pull_request" in item` so PRs aren't misclassified as issues.
2. **Untrusted Data Rule**: External GitHub text can contain prompt injections, ANSI escape codes, or Rich markup. `ripot` strips control bytes (`src/ripot/github/sanitizer.py`) and sends allowed repository fields in a bounded JSON message. The parser validates returned citations and can abstain on insufficient evidence.
3. **Weak vs. Verified Labels**:
   - `ripot dataset build --weak-label` generates rough heuristic guesses marked `review_status="weakly_labelled"`.
   - `ripot dataset annotate` lets you inspect each issue and save your verified judgment into a separate `human_verified.jsonl` file (`review_status="human_verified"`).
   - `ripot eval --strict-verified` refuses to run on weak labels so you never fool yourself with circular heuristic scores!

---

## 5. Evaluation Methodology & Preventing Leakage

Evaluation can overstate performance if inputs contain information unavailable at prediction time. Current API responses may include later changes. RIPOT checks grouping and temporal eligibility and reports abstention alongside quality metrics.

1. **Repo-Family & Fork Leakage**: Two issues from `pydantic/pydantic` and `pydantic/pydantic-ai` (or a fork) share maintainers, templates, and phrasing. `evaluation/splits.py` uses **Union-Find** to keep entire `repo_family` groups and linked PR clusters together inside a single split (`train`, `val`, or `test`).
2. **Future-Event Leakage**: An issue collected today might already show a PR merged two weeks after the snapshot time `observed_at`. `strip_future_events` removes any comment, timeline event, or PR with `created_at > observed_at` before the rules, classical ML, or LLM ever sees the sample.
3. **Abstention & Precision Gaming**: A classifier could hit 100% precision by saying `NEEDS_INVESTIGATION` on almost everything. That's why `ripot` tracks **abstention rate**, **coverage**, **selective precision**, **opportunity recall**, **evidence Jaccard**, **false actionable rate**, and **95% bootstrap confidence intervals** together.

---

## 6. Future Training Process (`Qwen/Qwen3.5-2B` + BF16 LoRA)

Optional training requires eligible point-in-time data, verified AC power, and explicit authorization.

1. **Why `Qwen/Qwen3.5-2B` + BF16 LoRA?**
   - **BF16 LoRA** keeps base weights in 16-bit `bfloat16` and trains small low-rank adapter matrices (`lora_rank=16`, `lora_alpha=32`), using a smaller set of trainable parameters. Peak VRAM for RIPOT training is **NOT EVALUATED** and depends on the run configuration and host.
   - Instead of jumping to a larger 4B model when errors happen, Ripot improves data quality via **hard-example mining**, **iterative error analysis**, and optional **teacher-assisted distillation** (strictly in `train`, never in `test`).
2. **Assistant-Only Loss**: `training/data.py` masks prompt tokens with `-100` so the model only learns to predict the structured verification JSON output rather than memorizing raw GitHub issue text.
3. **Post-Training Quantization (`E07`)**: Only *after* BF16 LoRA quality is proven on `val`/`test` do we quantize (`int8`/`4bit` or CPU GGUF) and re-run the exact same benchmark to measure any accuracy/latency/VRAM trade-offs.
