"""Provider-independent inference configuration, results, and backend protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

SOLE_GENERATIVE_MODEL = "Qwen/Qwen3.5-2B"

QuantizationMode = Literal["none", "bf16", "int8", "4bit"]
InferenceDevice = Literal["auto", "cpu", "cuda"]


class InferenceConfig(BaseModel):
    """Configuration for structured verification inference."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = SOLE_GENERATIVE_MODEL
    model_revision: str = Field(default="main", min_length=1)
    tokenizer_revision: str = Field(default="main", min_length=1)
    adapter_path: Path | None = None
    quantization: QuantizationMode = "bf16"
    device: InferenceDevice = "cpu"
    max_new_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    seed: int = Field(default=42, ge=0)
    require_ac_power_for_cuda: bool = True

    @field_validator("model_id")
    @classmethod
    def _validate_sole_model(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned != SOLE_GENERATIVE_MODEL:
            msg = (
                f"Unsupported model_id {value!r}. {SOLE_GENERATIVE_MODEL!r} is the sole "
                "supported generative LLM (4B and alternative models are excluded)."
            )
            raise ValueError(msg)
        return cleaned

    @field_validator("model_revision", "tokenizer_revision")
    @classmethod
    def _validate_revision(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            msg = "Revision must be a non-empty branch, tag, or commit SHA."
            raise ValueError(msg)
        return cleaned


class RawGenerationResult(BaseModel):
    """Raw text output and resource telemetry returned by an ``InferenceBackend``."""

    model_config = ConfigDict(extra="forbid")

    text: str
    latency_ms: float = Field(ge=0.0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    peak_vram_mb: float | None = Field(default=None, ge=0.0)


@runtime_checkable
class InferenceBackend(Protocol):
    """Provider-independent interface for chat-completion inference backends."""

    def generate(
        self,
        prompt_messages: list[dict[str, str]],
        config: InferenceConfig,
    ) -> RawGenerationResult:
        """Generate a raw response for ``prompt_messages`` under ``config``."""
        ...
