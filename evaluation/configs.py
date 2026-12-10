"""Experiment registry (`E01`-`E07`) and Phase 1 hardware/authorization guards."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from ripot.cli.doctor import read_power_status
from ripot.config import Settings, get_settings

SOLE_GENERATIVE_MODEL = "Qwen/Qwen3.5-2B"


class ExperimentGatedError(RuntimeError):
    """Raised when a gated LLM experiment is requested in Phase 1 or without power/auth."""


class ExperimentConfig(BaseModel):
    """Configuration metadata for one reproducible benchmark experiment."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    title: str
    description: str
    baseline_kind: Literal["rules", "classical_ml", "llm", "hybrid"]
    model_name: str | None = None
    fine_tuning_method: Literal["none", "bf16_lora"] = "none"
    quantization: str | None = None
    requires_gpu: bool = False
    requires_training_auth: bool = False
    phase1_enabled: bool = False


EXPERIMENT_REGISTRY: dict[str, ExperimentConfig] = {
    "E01_rules": ExperimentConfig(
        experiment_id="E01_rules",
        title="Deterministic Python Rules",
        description=(
            "Leakage-guarded deterministic rule classifier over completeness, "
            "PR state, policy restrictions, and claim timelines."
        ),
        baseline_kind="rules",
        model_name=None,
        fine_tuning_method="none",
        requires_gpu=False,
        requires_training_auth=False,
        phase1_enabled=True,
    ),
    "E02_classical_ml": ExperimentConfig(
        experiment_id="E02_classical_ml",
        title="Classical ML (TF-IDF + Structured Features)",
        description=(
            "CPU-safe scikit-learn LogisticRegression trained strictly on the train split "
            "using TF-IDF text and temporally screened structured issue/PR features."
        ),
        baseline_kind="classical_ml",
        model_name=None,
        fine_tuning_method="none",
        requires_gpu=False,
        requires_training_auth=False,
        phase1_enabled=True,
    ),
    "E03_qwen35_2b_pretrained": ExperimentConfig(
        experiment_id="E03_qwen35_2b_pretrained",
        title="Pretrained Qwen/Qwen3.5-2B",
        description="Zero-shot/few-shot structured verification with pretrained Qwen/Qwen3.5-2B.",
        baseline_kind="llm",
        model_name=SOLE_GENERATIVE_MODEL,
        fine_tuning_method="none",
        requires_gpu=True,
        requires_training_auth=True,
        phase1_enabled=False,
    ),
    "E04_hybrid_rules_pretrained_2b": ExperimentConfig(
        experiment_id="E04_hybrid_rules_pretrained_2b",
        title="Hybrid Rules + Pretrained Qwen/Qwen3.5-2B",
        description=(
            "Deterministic pre-checks paired with pretrained Qwen/Qwen3.5-2B semantic triage."
        ),
        baseline_kind="hybrid",
        model_name=SOLE_GENERATIVE_MODEL,
        fine_tuning_method="none",
        requires_gpu=True,
        requires_training_auth=True,
        phase1_enabled=False,
    ),
    "E05_qwen35_2b_bf16_lora": ExperimentConfig(
        experiment_id="E05_qwen35_2b_bf16_lora",
        title="Fine-Tuned Qwen/Qwen3.5-2B (BF16 LoRA)",
        description=(
            "Supervised fine-tuning of Qwen/Qwen3.5-2B via BF16 LoRA on human-verified "
            "and strictly separated training splits."
        ),
        baseline_kind="llm",
        model_name=SOLE_GENERATIVE_MODEL,
        fine_tuning_method="bf16_lora",
        requires_gpu=True,
        requires_training_auth=True,
        phase1_enabled=False,
    ),
    "E06_hybrid_rules_finetuned_2b": ExperimentConfig(
        experiment_id="E06_hybrid_rules_finetuned_2b",
        title="Hybrid Rules + Fine-Tuned Qwen/Qwen3.5-2B (BF16 LoRA)",
        description=(
            "Deterministic policy/state guardrails combined with fine-tuned "
            "Qwen/Qwen3.5-2B BF16 LoRA inference."
        ),
        baseline_kind="hybrid",
        model_name=SOLE_GENERATIVE_MODEL,
        fine_tuning_method="bf16_lora",
        requires_gpu=True,
        requires_training_auth=True,
        phase1_enabled=False,
    ),
    "E07_qwen35_2b_quantized": ExperimentConfig(
        experiment_id="E07_qwen35_2b_quantized",
        title="Quantized / CPU Post-Finetuning Qwen/Qwen3.5-2B",
        description=(
            "Post-finetuning quantization degradation benchmark of Qwen/Qwen3.5-2B "
            "(measuring accuracy, evidence fidelity, and latency vs BF16 LoRA)."
        ),
        baseline_kind="llm",
        model_name=SOLE_GENERATIVE_MODEL,
        fine_tuning_method="bf16_lora",
        quantization="post_finetune_quantized",
        requires_gpu=False,
        requires_training_auth=True,
        phase1_enabled=False,
    ),
}


def get_experiment_config(experiment_id: str) -> ExperimentConfig:
    """Look up an experiment config by ID or raise ``KeyError`` with valid IDs."""
    if experiment_id not in EXPERIMENT_REGISTRY:
        valid = ", ".join(sorted(EXPERIMENT_REGISTRY))
        msg = f"Unknown experiment_id {experiment_id!r}. Valid experiments: {valid}"
        raise KeyError(msg)
    return EXPERIMENT_REGISTRY[experiment_id]


def ensure_experiment_executable(
    config: ExperimentConfig,
    *,
    settings: Settings | None = None,
) -> None:
    """Refuse gated GPU/LLM experiments when Phase 1, power, or auth restrictions apply."""
    if config.phase1_enabled:
        return

    cfg = settings or get_settings()
    power = read_power_status()
    reasons: list[str] = [
        "Phase 1 evaluation is CPU-only (only E01_rules and E02_classical_ml are runnable)"
    ]
    if not cfg.authorize_training:
        reasons.append("RIPOT_AUTHORIZE_TRAINING is not enabled")
    if power.on_ac_power is not True:
        reasons.append("AC power is not verified (on_ac_power != True)")

    msg = (
        f"Experiment {config.experiment_id!r} ({config.model_name or config.baseline_kind}) "
        f"is gated and refused: {'; '.join(reasons)}."
    )
    raise ExperimentGatedError(msg)
