"""Strict structured output parsing and evidence-citation validation."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    ValidationError,
)

from ripot.datasets.schema import ClassificationLabel, DatasetSample
from ripot.verification.guards import strip_future_events
from ripot.verification.models import VerificationPrediction
from ripot.verification.rules import DeterministicRuleClassifier

_THINK_BLOCK_RE = re.compile(r"\A<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)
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
    recommend: StrictBool
    confidence: StrictFloat = Field(ge=0.0, le=1.0)
    evidence_ids: list[str] = Field(default_factory=list)
    retrieved_pr_numbers: list[StrictInt] = Field(default_factory=list)
    abstained: StrictBool = False
    rationale: str = Field(default="", max_length=2_000)


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise StructuredOutputError("Duplicate keys in model JSON.")
    return result


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract and decode a JSON object from raw text or a markdown code fence."""
    if len(raw_text) > 32_000:
        raise StructuredOutputError("Model output exceeds the size limit.")
    cleaned = _THINK_BLOCK_RE.sub("", raw_text.strip(), count=1).strip()
    if not cleaned:
        msg = "Model output is empty; expected a JSON object."
        raise StructuredOutputError(msg)

    fence_match = _CODE_FENCE_RE.fullmatch(cleaned)
    candidate = fence_match.group(1).strip() if fence_match is not None else cleaned

    try:
        decoded = json.loads(candidate, object_pairs_hook=_unique_json_object)
    except (json.JSONDecodeError, RecursionError):
        raise StructuredOutputError("Invalid JSON in model output.") from None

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
    except ValidationError:
        raise StructuredOutputError("Model JSON failed schema validation.") from None

    valid_evidence_ids = {item.id for item in clean_sample.evidence}
    cited_ids = list(dict.fromkeys(parsed.evidence_ids))
    repos_by_number: dict[int, set[str]] = {}
    for pr in sample.related_prs:
        repos_by_number.setdefault(pr.number, set()).add(pr.repo_full_name.casefold())
    known_prs = {
        pr.number for pr in clean_sample.related_prs if len(repos_by_number[pr.number]) == 1
    }
    cited_prs = list(dict.fromkeys(parsed.retrieved_pr_numbers))
    unknown_ids = set(cited_ids) - valid_evidence_ids
    unknown_prs = set(cited_prs) - known_prs

    if strict and unknown_ids:
        raise StructuredOutputError("Prediction cited unknown or future-stripped evidence_ids.")
    if strict and unknown_prs:
        raise StructuredOutputError("Prediction cited unknown or future-stripped PR numbers.")

    filtered_evidence_ids = [eid for eid in cited_ids if eid in valid_evidence_ids]
    filtered_prs = [num for num in cited_prs if num in known_prs]
    if not filtered_evidence_ids and parsed.status != ClassificationLabel.NEEDS_INVESTIGATION:
        return VerificationPrediction.insufficient_evidence(
            clean_sample.sample_id, "No valid evidence was cited."
        )
    abstained = parsed.abstained or parsed.status == ClassificationLabel.NEEDS_INVESTIGATION
    recommend = (
        parsed.recommend and parsed.status == ClassificationLabel.ACTIONABLE and not abstained
    )
    if parsed.status == ClassificationLabel.ACTIONABLE and (
        not recommend
        or unknown_ids
        or unknown_prs
        or not DeterministicRuleClassifier().evaluate_sample(clean_sample).recommend
    ):
        return VerificationPrediction.insufficient_evidence(
            clean_sample.sample_id, "The evidence did not pass the recommendation checks."
        )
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
