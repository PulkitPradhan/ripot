# Training Guide: BF16 LoRA Fine-Tuning for `Qwen/Qwen3.5-2B`

This guide documents how to validate, authorize, execute, and evaluate BF16 LoRA fine-tuning for `Qwen/Qwen3.5-2B` in `ripot`.

---

## 1. Environment Separation Policy

During Phase 1 CPU development, keep `.venv` lightweight (`uv sync --python 3.12 --extra eval`).

When ready to run GPU training on a machine with sufficient disk space (>15 GiB free recommended for PyTorch CUDA wheels, Hugging Face cache, and checkpoints):

1. Create an **isolated training virtual environment** (separate from the Phase 1 CPU `.venv`) so `uv.lock` and CI checks remain clean:
   ```bash
   python -m venv .venv-train
   source .venv-train/bin/activate
   ```
2. Install Blackwell-compatible PyTorch (`>=2.7.0`, `cu128` or `cu130`) and ML dependencies (`transformers>=5`, `peft`, `trl`, `accelerate`, `datasets`, `safetensors`, `huggingface-hub`; add `bitsandbytes>=0.48.1` for post-finetuning quantization benchmarking):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   pip install -e ".[eval]"
   pip install "transformers>=5.0" "peft>=0.14" "trl>=0.15" "accelerate>=1.4" "datasets>=3.0" "safetensors>=0.5" "huggingface-hub>=0.28" "bitsandbytes>=0.48.1"
   ```
   *(If using Unsloth for faster BF16 LoRA kernels, install `unsloth` inside `.venv-train` only.)*

---

## 2. Pre-Training Safety & Power Verification

`training/train.py` enforces a strict fail-closed preflight check (`training/preflight.py`) before loading weights or touching the GPU:

1. **Verify AC Power & System Health**:
   ```bash
   uv run ripot doctor
   ```
   Confirm `Power` reports **AC online** (`/sys/class/power_supply/*/online == 1`) and `Disk` has sufficient free headroom (`>= 5.0 GiB` minimum enforced by preflight; `>= 15 GiB` recommended before downloading weights).
2. **Dual Authorization Requirement**:
   Real training requires **both**:
   - Environment variable: `RIPOT_AUTHORIZE_TRAINING=true`
   - Explicit CLI flag: `--authorize-training`
3. **Verify Refusal Without Guards**:
   Running without authorization or on battery must fail closed:
   ```bash
   uv run python training/train.py --config training/configs/qwen3_5_2b_bf16_lora.yaml
   # Expected: exits non-zero (1) and refuses execution.
   ```

---

## 3. CPU Dry-Run Validation

Before any GPU run, validate the YAML config, split leakage checks, provenance filtering, and SFT message formatting on CPU:

```bash
uv run python training/train.py \
  --config training/configs/qwen3_5_2b_bf16_lora.yaml \
  --dry-run
```

To dry-run against a specific JSONL dataset path:

```bash
uv run python training/train.py \
  --config training/configs/qwen3_5_2b_bf16_lora.yaml \
  --dataset data/processed/human_verified.jsonl \
  --dry-run
```

`--dry-run` executes `prepare_sft_dataset(...)`, screens for [point-in-time provenance](EVALUATION_PROTOCOL.md#supplying-point-in-time-data) and viable targets, checks known grouping and chronology, and excludes the test split. A dry run can report empty splits and does not import `torch` or start training. Successful fine-tuning and trained-model evaluation are **NOT EVALUATED**.

---

## 4. Pinning Revisions & Running BF16 LoRA Fine-Tuning

1. **Pin Exact Model & Tokenizer Revisions**:
   Before real training, replace `model_revision: main` and `tokenizer_revision: main` in `training/configs/qwen3_5_2b_bf16_lora.yaml` with the exact Hugging Face Hub commit SHA so every run is bitwise-reproducible.
2. **Run Training (Inside `.venv-train`, AC Power Connected)**:
   ```bash
   RIPOT_AUTHORIZE_TRAINING=true python training/train.py \
     --config training/configs/qwen3_5_2b_bf16_lora.yaml \
     --authorize-training
   ```
3. **Training Hyperparameters (`training/configs/qwen3_5_2b_bf16_lora.yaml`)**:
   - Base model: `Qwen/Qwen3.5-2B` (`method: bf16_lora`, `dtype: bfloat16`, `quantization_bits: null`)
   - LoRA: `lora_rank: 16`, `lora_alpha: 32`, `lora_dropout: 0.0`, `target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`
   - Optimization: `learning_rate: 0.0001`, `epochs: 3`, `batch_size: 1`, `gradient_accumulation_steps: 8`, `max_sequence_length: 2048`
   - Memory & Loss: `gradient_checkpointing: true`, `assistant_only_loss: true`, `seed: 42`

---

## 5. Adapter Versioning & Experiment Metadata

Every training run prepares `output_dir` (e.g., `checkpoints/qwen3_5_2b_bf16_lora_v1/`) with:
- `adapter/`: saved LoRA adapter weights and tokenizer files (gitignored under `checkpoints/`).
- `experiment_metadata.json`: automatically recorded by `write_experiment_metadata(...)` with:
  - `git_commit_sha` and `git_dirty` state,
  - `config_sha256` and full `config` snapshot,
  - `model_id`, `model_revision`, `tokenizer_revision`, and `seed`,
  - dataset path, SHA-256 checksum, byte size, train/val counts, and excluded counts,
  - Python and ML package versions.

Bump `experiment_name` and `output_dir` (e.g., `_v2`, `_v3`) for each new training iteration so adapters remain cleanly versioned and comparable.

---

## 6. Hard-Example Mining & Teacher Distillation Workflow

1. **Evaluate on `val` First**: Inspect confusion matrices and `compute_retrieval_vs_classification_failures` from [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) on the `val` split—never tune on `test`.
2. **Route Hard Examples to Human Annotation**:
   Use `ripot dataset annotate --only-uncertain` to human-verify ambiguous claims, draft/cross-repo PRs, and policy edge cases.
3. **Optional Teacher-Distilled Augmentation (`train` Split Only)**:
   - Default `allow_teacher_distilled: false` restricts training strictly to `provenance.review_status == "human_verified"`.
   - If using teacher-distilled silver examples in later iterations, tag them with `provenance.review_status = "weakly_labelled"` and a `teacher`-prefixed `weak_label_rule_version` (e.g., `teacher_distilled_v1`), and set `allow_teacher_distilled: true`.
   - `training/data.py` keeps teacher-distilled records **strictly inside `train`**; `val` and `test` remain 100% `human_verified`, and `verify_no_leakage` enforces zero overlap across `repo_family`, PRs, and cross-references.

---

## 7. Post-Quantization Evaluation (`E07_qwen35_2b_quantized`)

After completing BF16 LoRA training (`E05_qwen35_2b_bf16_lora` / `E06_hybrid_rules_finetuned_2b`):

1. Load the BF16 LoRA adapter via `InferenceConfig(quantization="bf16", adapter_path=...)` and record baseline `val`/`test` metrics.
2. Re-evaluate quantized inference (`quantization="int8"` or `"4bit"` via `bitsandbytes>=0.48.1`, or CPU quantized export for `E07_qwen35_2b_quantized`) on the exact same `human_verified` splits.
3. Verify no regression in `false_actionable_recommendation_rate`, `recommendation_precision`, `valid_structured_outputs_rate`, or `evidence_correctness.valid_id_compliance_rate` before promoting a quantized artifact.
