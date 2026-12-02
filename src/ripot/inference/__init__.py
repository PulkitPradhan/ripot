"""Provider-independent inference interface, prompts, parser, and Transformers backend."""

from __future__ import annotations

from ripot.inference.models import (
    SOLE_GENERATIVE_MODEL,
    InferenceBackend,
    InferenceConfig,
    InferenceDevice,
    QuantizationMode,
    RawGenerationResult,
)
from ripot.inference.parser import StructuredOutputError, parse_structured_prediction
from ripot.inference.prompts import PROMPT_TEMPLATE_VERSION, build_evidence_messages
from ripot.inference.transformers_backend import (
    InferenceGuardError,
    InferenceVerifier,
    TransformersInferenceBackend,
)

__all__ = [
    "PROMPT_TEMPLATE_VERSION",
    "SOLE_GENERATIVE_MODEL",
    "InferenceBackend",
    "InferenceConfig",
    "InferenceDevice",
    "InferenceGuardError",
    "InferenceVerifier",
    "QuantizationMode",
    "RawGenerationResult",
    "StructuredOutputError",
    "TransformersInferenceBackend",
    "build_evidence_messages",
    "parse_structured_prediction",
]
