"""Structured verification prediction schemas."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ripot.datasets.schema import ClassificationLabel
from ripot.github.sanitizer import sanitize_text


class VerificationPrediction(BaseModel):
    """Structured triage prediction produced by a rule, ML, or LLM verifier."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    status: ClassificationLabel
    secondary_conditions: list[ClassificationLabel] = Field(default_factory=list)
    recommend: bool
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_ids: list[str] = Field(default_factory=list)
    retrieved_pr_numbers: list[int] = Field(default_factory=list)
    abstained: bool = False
    rationale: str = ""

    @classmethod
    def insufficient_evidence(cls, sample_id: str, rationale: str) -> VerificationPrediction:
        """Return the same conservative outcome for unavailable evidence across backends."""
        return cls(
            sample_id=sample_id,
            status=ClassificationLabel.NEEDS_INVESTIGATION,
            recommend=False,
            confidence=0.0,
            abstained=True,
            rationale=rationale,
        )

    @field_validator("rationale", mode="before")
    @classmethod
    def _sanitize_rationale(cls, value: object) -> str:
        return sanitize_text("" if value is None else str(value), max_length=2000)
