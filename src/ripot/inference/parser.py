"""Strict structured output parsing and evidence-citation validation."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ripot.datasets.schema import ClassificationLabel, DatasetSample
from ripot.verification.guards import strip_future_events
from ripot.verification.models import VerificationPrediction

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"```(?:json)?\s*\r?\n?(.*?)\r?\n?```",
    flags=re.DOTALL | re.IGNORECASE,
)


class StructuredOutputError(ValueError):
    """Raised when raw model output fails JSON, schema, or evidence validation."""


class _StructuredLLMOutput(BaseModel):
    """Strict intermediate schema for raw JSON returned by generative verifiers."""

    model_config = ConfigDict(extra="forbid")

    status: ClassificationLabel
    secondary_conditions: list[ClassificationLabel] = Field(default_factory=list)
    recommend: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_ids: list[str] = Field(default_factory=list)
    retrieved_pr_numbers: list[int] = Field(default_factory=list)
    abstained: bool = False
    rationale: str = ""


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract and decode a JSON object from raw text or a markdown code fence."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    if not cleaned:
        msg = "Model output is empty; expected a JSON object."
        raise StructuredOutputError(msg)

    fence_match = _CODE_FENCE_RE.search(cleaned)
    candidate = fence_match.group(1).strip() if fence_match is not None else cleaned

    try:
        decoded = json.loads(candidate)
    except json.JSONDecodeError as exc:
        msg = f"Invalid JSON in model output: {exc}"
        raise StructuredOutputError(msg) from exc

    if not isinstance(decoded, dict):
        msg = f"Expected a JSON object at top level, got {type(decoded).__name__}."
        raise StructuredOutputError(msg)
    return decoded


def parse_structured_prediction(
    raw_text: str,
    sample: DatasetSample,
    *,
    strict: bool = True,
) -> VerificationPrediction:
    """Parse ``raw_text`` into a grounded ``VerificationPrediction`` for ``sample``.

    Strips future events from ``sample`` first so citations are validated strictly
    against non-future evidence IDs. When ``strict=True``, unknown or future-leaked
    ``evidence_ids`` raise ``StructuredOutputError``; when ``strict=False``, invalid
    IDs are filtered out while JSON/schema validity is still enforced.
    """
    clean_sample = strip_future_events(sample)
    payload = _extract_json_payload(raw_text)

    try:
        parsed = _StructuredLLMOutput.model_validate(payload)
    except ValidationError as exc:
        msg = f"Model JSON failed schema validation: {exc}"
        raise StructuredOutputError(msg) from exc

    valid_evidence_ids = {item.id for item in clean_sample.evidence}
    deduped_evidence_ids = list(
        dict.fromkeys(eid.strip() for eid in parsed.evidence_ids if eid.strip())
    )
    unknown_ids = [eid for eid in deduped_evidence_ids if eid not in valid_evidence_ids]
    if unknown_ids:
        if strict:
            msg = (
                "Prediction cited unknown or future-stripped evidence_ids: "
                f"{', '.join(unknown_ids)}"
            )
            raise StructuredOutputError(msg)
        filtered_evidence_ids = [eid for eid in deduped_evidence_ids if eid in valid_evidence_ids]
    else:
        filtered_evidence_ids = deduped_evidence_ids

    stripped_future_prs = {pr.number for pr in sample.related_prs} - {
        pr.number for pr in clean_sample.related_prs
    }
    deduped_prs = list(dict.fromkeys(num for num in parsed.retrieved_pr_numbers if num >= 1))
    leaked_prs = [num for num in deduped_prs if num in stripped_future_prs]
    if leaked_prs:
        if strict:
            leaked_str = ", ".join(str(num) for num in leaked_prs)
            msg = f"Prediction cited future-stripped PR numbers: {leaked_str}"
            raise StructuredOutputError(msg)
        filtered_prs = [num for num in deduped_prs if num not in stripped_future_prs]
    else:
        filtered_prs = deduped_prs

    abstained = parsed.abstained or (parsed.status == ClassificationLabel.NEEDS_INVESTIGATION)
    recommend = (parsed.status == ClassificationLabel.ACTIONABLE) and not abstained
    secondary = [
        label for label in dict.fromkeys(parsed.secondary_conditions) if label != parsed.status
    ]

    return VerificationPrediction(
        sample_id=clean_sample.sample_id,
        status=parsed.status,
        secondary_conditions=secondary,
        recommend=recommend,
        confidence=round(float(parsed.confidence), 4),
        evidence_ids=filtered_evidence_ids,
        retrieved_pr_numbers=filtered_prs,
        abstained=abstained,
        rationale=parsed.rationale,
    )
