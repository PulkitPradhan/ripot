# Model Research & Hardware Compatibility

This document records verified hardware compatibility, model-selection decisions, and fine-tuning method trade-offs for `ripot`.

---

## 1. Hardware Compatibility Matrix

Verified against the target development workstation (see [ENVIRONMENT.md](ENVIRONMENT.md)) and upstream CUDA/PyTorch/Blackwell requirements:

| Component | Verified Specification / Requirement | Notes |
| --- | --- | --- |
| **GPU** | NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`, Blackwell) | **8151 MiB** total VRAM (~6823 MiB free at inspection) |
| **Driver / CUDA UMD** | Driver / KMD `615.78.08`, CUDA UMD `13.4` | Supports modern Blackwell `sm_120` execution |
| **System RAM / Disk** | 14 GiB RAM (29 GiB swap), `/dev/mapper/omarchy_root` (~18 GiB free) | Tight disk budget prevents installing CUDA wheels into Phase 1 CPU `.venv` |
| **PyTorch** | `torch >= 2.7.0` (`cu128` / `cu130` wheels) | Required for native Blackwell `sm_120` CUDA kernels; older builds fail kernel dispatch |
| **`bitsandbytes`** | `bitsandbytes >= 0.48.1` | Ships `sm_100`/`sm_120` CUDA 12.x/13.x kernels; used for **post-finetune** quantization (`E07`) only |
| **`transformers` / `unsloth`** | `transformers >= 5` (required for `Qwen3_5ForConditionalGeneration`) | `unsloth` / `unsloth_zoo` bring strict version pins and custom Triton kernels; isolate in a dedicated training venv |

### Isolation Rationale

- The Phase 1 CPU `.venv` uses `uv sync --python 3.12 --extra eval` and intentionally omits `[project.optional-dependencies].ml` (`torch`, `transformers`, `bitsandbytes`, `peft`, `trl`, `accelerate`) and `unsloth`.
- Keeping heavy CUDA packages and `unsloth` in a separate training virtual environment preserves a fast, reproducible CPU/CI environment, avoids `uv.lock` solver conflicts, and respects the ~18 GiB root filesystem budget during CPU development.

---

## 2. Sole Generative Model Decision: `Qwen/Qwen3.5-2B`

**`Qwen/Qwen3.5-2B`** is the sole generative LLM used across all `ripot` inference and fine-tuning experiments (`E03`–`E07`).

| Property | `Qwen/Qwen3.5-2B` | `Qwen/Qwen3.5-4B` (Excluded) | `Qwen/Qwen3-4B-Instruct-2507` (Excluded) |
| --- | --- | --- | --- |
| **Architecture** | `Qwen3_5ForConditionalGeneration` | `Qwen3_5ForConditionalGeneration` | Legacy Qwen3 4B |
| **Parameter Count** | `2,274,069,824` (~2.27B) | ~4B | ~4B |
| **Native Context Window** | `262,144` tokens | `262,144` tokens | — |
| **License** | Apache 2.0 | Apache 2.0 | — |
| **Estimated BF16 LoRA VRAM** | **~5 GB VRAM** | **~10 GB VRAM** | Exceeds BF16 target |
| **Fits 8151 MiB RTX 5060 Laptop?** | **Yes** (with headroom for 2048-token sequences & OS display buffer) | **No** (exceeds 8151 MiB VRAM) | **Excluded** per sole-model strategy |

### Why 4B Models Were Excluded

1. **VRAM Budget Constraint**: BF16 LoRA fine-tuning of `Qwen/Qwen3.5-4B` requires ~10 GB VRAM, exceeding the RTX 5060 Laptop GPU's 8151 MiB physical VRAM (especially with ~1.3 GiB used by desktop/compositor processes).
2. **Sole-Model Discipline**: Maintaining `Qwen/Qwen3.5-2B` as the single base model (enforced programmatically in `InferenceConfig` and `TrainingConfig`) eliminates split experiment matrices and focuses error analysis, hard-example mining, and post-quantization tracking (`E07`) on one reproducible checkpoint lineage.

---

## 3. Why BF16 LoRA Instead of 4-Bit QLoRA

- **Unsloth Qwen3.5 Quantization Warning**: Unsloth explicitly advises **against 4-bit QLoRA training** on the Qwen3.5 model family (both dense and MoE variants) due to higher-than-normal quantization discrepancies and quality degradation compared to native BF16 weights.
- **Native BF16 LoRA Fit**: Because `Qwen/Qwen3.5-2B` requires only ~5 GB VRAM in BF16 LoRA (with `batch_size=1`, `gradient_accumulation_steps=8`, `gradient_checkpointing=true`, and `assistant_only_loss=true`), 4-bit training quantization is unnecessary on an 8151 MiB GPU.
- **`quantization_bits: null` Enforcement**: `TrainingConfig` strictly rejects non-null `quantization_bits` and non-`bf16_lora` methods.

---

## 4. Post-Training Quantization & CPU Re-Evaluation Workflow (`E07`)

Quantization is deferred strictly to **post-finetuning evaluation** (`E07_qwen35_2b_quantized` in `evaluation/configs.py`):

1. Fine-tune `Qwen/Qwen3.5-2B` in full **BF16 LoRA** (`E05_qwen35_2b_bf16_lora` / `E06_hybrid_rules_finetuned_2b`).
2. Benchmark the BF16 LoRA checkpoint on the frozen `human_verified` `val` and `test` splits.
3. Export/load the merged or adapter-attached model under `int8` / `4bit` (`bitsandbytes>=0.48.1`) or CPU-quantized GGUF (`E07_qwen35_2b_quantized`).
4. Compare `E07` directly against `E05`/`E06` on:
   - `recommendation_precision` and `false_actionable_recommendation_rate` (must not regress significantly),
   - `valid_structured_outputs_rate` and `evidence_correctness.valid_id_compliance_rate` (JSON schema & citation integrity),
   - `macro_f1`, `claim_detection_f1`, `competing_pr_detection_f1`, and latency/memory (`mean_ms`, `p95_ms`, `rss_peak_mb`, `peak_vram_mb`).
