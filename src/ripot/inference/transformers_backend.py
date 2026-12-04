"""Guarded Transformers inference backend and end-to-end ``InferenceVerifier``."""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Sequence
from typing import Any

from ripot.cli.doctor import PowerStatus, read_power_status
from ripot.datasets.schema import DatasetSample
from ripot.inference.models import (
    InferenceBackend,
    InferenceConfig,
    RawGenerationResult,
)
from ripot.inference.parser import StructuredOutputError, parse_structured_prediction
from ripot.inference.prompts import build_evidence_messages
from ripot.verification.guards import (
    TemporalEvidenceError,
    require_point_in_time,
    strip_future_events,
)
from ripot.verification.models import VerificationPrediction


class InferenceGuardError(RuntimeError):
    """Raised when model inference is blocked by Phase 1 authorization or power guards."""


def _build_model_load_kwargs(
    config: InferenceConfig,
    *,
    torch_mod: Any,
    transformers_mod: Any,
) -> dict[str, Any]:
    """Build ``AutoModelForCausalLM.from_pretrained`` keyword arguments lazily."""
    kwargs: dict[str, Any] = {
        "revision": config.model_revision,
        "trust_remote_code": False,
    }
    if config.device == "auto":
        kwargs["device_map"] = "auto"

    if config.quantization == "bf16":
        kwargs["torch_dtype"] = torch_mod.bfloat16
    elif config.quantization == "int8":
        bnb_cls = transformers_mod.BitsAndBytesConfig
        kwargs["quantization_config"] = bnb_cls(load_in_8bit=True)
    elif config.quantization == "4bit":
        bnb_cls = transformers_mod.BitsAndBytesConfig
        kwargs["quantization_config"] = bnb_cls(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_mod.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    return kwargs


class TransformersInferenceBackend:
    """Lazy-loading Hugging Face Transformers backend with Phase 1 safety guards.

    Does not import ``torch``, ``transformers``, ``bitsandbytes``, or ``peft`` at
    module import or instantiation time. Guardrails are enforced before any
    package import, model download, or GPU allocation.
    """

    def __init__(
        self,
        *,
        authorize_inference: bool = False,
        power_status_provider: Callable[[], PowerStatus] | None = None,
    ) -> None:
        self.authorize_inference = authorize_inference
        self._power_status_provider = power_status_provider or read_power_status
        self._cached_key: tuple[str, str, str, str, str, str] | None = None
        self._cached_model: Any = None
        self._cached_tokenizer: Any = None

    def ensure_execution_allowed(self, config: InferenceConfig) -> None:
        """Enforce authorization and AC-power guardrails before importing ML packages."""
        if not self.authorize_inference:
            msg = (
                "Inference refused: model download/loading is disabled in Phase 1 "
                "(set authorize_inference=True explicitly to enable)."
            )
            raise InferenceGuardError(msg)

        if config.require_ac_power_for_cuda and config.device in {"cuda", "auto"}:
            power = self._power_status_provider()
            if config.device == "cuda" and power.on_ac_power is not True:
                msg = (
                    "Inference refused: CUDA execution requires verified AC power "
                    "(on_ac_power is not True)."
                )
                raise InferenceGuardError(msg)
            if config.device == "auto" and power.on_ac_power is False:
                msg = (
                    "Inference refused: device='auto' is blocked on battery power when "
                    "require_ac_power_for_cuda=True."
                )
                raise InferenceGuardError(msg)

    def _load_model_and_tokenizer(self, config: InferenceConfig) -> tuple[Any, Any, Any]:
        torch_mod = importlib.import_module("torch")
        transformers_mod = importlib.import_module("transformers")

        cache_key = (
            config.model_id,
            config.model_revision,
            config.tokenizer_revision,
            str(config.adapter_path) if config.adapter_path is not None else "",
            config.quantization,
            config.device,
        )
        if self._cached_key == cache_key and self._cached_model is not None:
            return torch_mod, self._cached_model, self._cached_tokenizer

        tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
            config.model_id,
            revision=config.tokenizer_revision,
            trust_remote_code=False,
        )
        model_kwargs = _build_model_load_kwargs(
            config,
            torch_mod=torch_mod,
            transformers_mod=transformers_mod,
        )
        model = transformers_mod.AutoModelForCausalLM.from_pretrained(
            config.model_id,
            **model_kwargs,
        )

        if config.adapter_path is not None:
            peft_mod = importlib.import_module("peft")
            model = peft_mod.PeftModel.from_pretrained(model, str(config.adapter_path))

        if config.device in {"cpu", "cuda"} and config.quantization in {"none", "bf16"}:
            model = model.to(config.device)

        model.eval()
        self._cached_key = cache_key
        self._cached_model = model
        self._cached_tokenizer = tokenizer
        return torch_mod, model, tokenizer

    def generate(
        self,
        prompt_messages: list[dict[str, str]],
        config: InferenceConfig,
    ) -> RawGenerationResult:
        """Generate a response after enforcing authorization and power guardrails."""
        self.ensure_execution_allowed(config)

        torch_mod, model, tokenizer = self._load_model_and_tokenizer(config)
        torch_mod.manual_seed(config.seed)

        cuda = getattr(torch_mod, "cuda", None)
        cuda_active = bool(cuda is not None and cuda.is_available() and config.device != "cpu")
        if cuda_active and cuda is not None:
            cuda.reset_peak_memory_stats()

        if hasattr(tokenizer, "apply_chat_template"):
            rendered = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            rendered = "\n".join(f"{m['role']}: {m['content']}" for m in prompt_messages)

        inputs = tokenizer(rendered, return_tensors="pt")
        target_device = getattr(model, "device", None)
        if target_device is not None:
            inputs = {k: v.to(target_device) for k, v in inputs.items()}

        input_tokens = int(inputs["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": config.max_new_tokens,
            "do_sample": config.temperature > 0.0,
        }
        if config.temperature > 0.0:
            gen_kwargs["temperature"] = config.temperature

        t0 = time.perf_counter()
        with torch_mod.no_grad():
            outputs = model.generate(**inputs, **gen_kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        generated_ids = outputs[0][input_tokens:]
        output_tokens = int(generated_ids.shape[-1])
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        peak_vram_mb: float | None = None
        if cuda_active and cuda is not None:
            peak_vram_mb = round(float(cuda.max_memory_allocated()) / (1024.0 * 1024.0), 4)

        return RawGenerationResult(
            text=text,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            peak_vram_mb=peak_vram_mb,
        )


class InferenceVerifier:
    """End-to-end evidence-grounded verifier wired to any ``InferenceBackend``."""

    def __init__(
        self,
        backend: InferenceBackend,
        config: InferenceConfig | None = None,
        *,
        strict: bool = True,
    ) -> None:
        self.backend = backend
        self.config = config or InferenceConfig()
        self.strict = strict

    def predict_sample(self, sample: DatasetSample) -> VerificationPrediction:
        """Predict structured verification output for a single ``DatasetSample``."""
        try:
            require_point_in_time(sample)
            clean_sample = strip_future_events(sample)
            if not clean_sample.evidence:
                return VerificationPrediction.insufficient_evidence(
                    sample.sample_id, "No usable evidence was available."
                )
            messages = build_evidence_messages(clean_sample)
        except TemporalEvidenceError as exc:
            return VerificationPrediction.insufficient_evidence(sample.sample_id, str(exc))

        raw_result = self.backend.generate(messages, self.config)
        try:
            return parse_structured_prediction(raw_result.text, sample, strict=self.strict)
        except StructuredOutputError:
            return VerificationPrediction.insufficient_evidence(
                sample.sample_id, "Model output failed structural or citation validation."
            )

    def predict_batch(self, samples: Sequence[DatasetSample]) -> list[VerificationPrediction]:
        """Predict structured verification outputs for a sequence of samples."""
        return [self.predict_sample(sample) for sample in samples]
