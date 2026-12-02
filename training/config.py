"""Typed BF16 LoRA training configuration and YAML loader."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ripot.inference.models import SOLE_GENERATIVE_MODEL


class TrainingConfig(BaseModel):
    """Strict configuration for BF16 LoRA fine-tuning of ``Qwen/Qwen3.5-2B``."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = Field(min_length=1)
    model_id: str = SOLE_GENERATIVE_MODEL
    model_revision: str = Field(default="main", min_length=1)
    tokenizer_revision: str = Field(default="main", min_length=1)
    method: str = "bf16_lora"
    dtype: str = "bfloat16"
    quantization_bits: int | None = None
    lora_rank: int = Field(default=16, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        min_length=1,
    )
    learning_rate: float = Field(default=0.0001, gt=0.0)
    epochs: int = Field(default=3, gt=0)
    batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=8, gt=0)
    max_sequence_length: int = Field(default=2048, gt=0)
    gradient_checkpointing: bool = True
    assistant_only_loss: bool = True
    seed: int = Field(default=42, ge=0)
    dataset_path: Path = Path("data/processed/human_verified.jsonl")
    allow_teacher_distilled: bool = False
    output_dir: Path = Path("checkpoints/qwen3_5_2b_bf16_lora_v1")

    @field_validator("model_id")
    @classmethod
    def _validate_sole_model(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned != SOLE_GENERATIVE_MODEL:
            msg = (
                f"Unsupported model_id {value!r}. Only {SOLE_GENERATIVE_MODEL!r} is permitted "
                "(4B models and alternative base models are excluded)."
            )
            raise ValueError(msg)
        return cleaned

    @field_validator("model_revision", "tokenizer_revision")
    @classmethod
    def _validate_revision(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            msg = "Revision must be a non-empty commit SHA, tag, or branch name."
            raise ValueError(msg)
        return cleaned

    @field_validator("method")
    @classmethod
    def _validate_method(cls, value: str) -> str:
        if value != "bf16_lora":
            msg = f"Unsupported fine-tuning method {value!r}; only 'bf16_lora' is permitted."
            raise ValueError(msg)
        return value

    @field_validator("dtype")
    @classmethod
    def _validate_dtype(cls, value: str) -> str:
        if value != "bfloat16":
            msg = f"Unsupported dtype {value!r}; BF16 LoRA requires 'bfloat16'."
            raise ValueError(msg)
        return value

    @field_validator("quantization_bits")
    @classmethod
    def _validate_no_training_quantization(cls, value: int | None) -> None:
        if value is not None:
            msg = (
                f"quantization_bits={value!r} is disallowed during training; "
                "4-bit QLoRA is disabled on Qwen3.5 (use quantization_bits=null with BF16 LoRA)."
            )
            raise ValueError(msg)
        return None

    @field_validator("target_modules")
    @classmethod
    def _validate_target_modules(cls, value: list[str]) -> list[str]:
        cleaned = [m.strip() for m in value if m.strip()]
        if not cleaned or len(cleaned) != len(value):
            msg = "target_modules must be a non-empty list of non-empty module names."
            raise ValueError(msg)
        return cleaned


def load_training_config(path: Path) -> TrainingConfig:
    """Load and validate a ``TrainingConfig`` from a YAML file."""
    if not path.is_file():
        msg = f"Training config file not found: {path}"
        raise FileNotFoundError(msg)

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"Training config {path} must contain a YAML mapping at top level."
        raise ValueError(msg)
    return TrainingConfig.model_validate(raw)
