"""Versioned Pydantic dataset schema and deterministic label-precedence rules."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ripot.github.sanitizer import sanitize_optional_text, sanitize_text

DATASET_SCHEMA_VERSION = "1.0.0"

EvidenceKind = Literal[
    "issue_body",
    "comment",
    "timeline_event",
    "pull_request",
    "contributing_policy",
    "repo_metadata",
]

ReviewStatus = Literal[
    "unlabelled",
    "weakly_labelled",
    "human_verified",
    "disputed",
]


class ClassificationLabel(StrEnum):
    """Canonical contribution-triage labels for issue readiness."""

    ACTIONABLE = "ACTIONABLE"
    CLAIMED = "CLAIMED"
    EXISTING_FIX_PR = "EXISTING_FIX_PR"
    ALREADY_FIXED = "ALREADY_FIXED"
    CONTRIBUTION_RESTRICTED = "CONTRIBUTION_RESTRICTED"
    NEEDS_INVESTIGATION = "NEEDS_INVESTIGATION"
    NOT_ACTIONABLE = "NOT_ACTIONABLE"


PRIMARY_LABEL_PRECEDENCE: tuple[ClassificationLabel, ...] = (
    ClassificationLabel.ALREADY_FIXED,
    ClassificationLabel.CONTRIBUTION_RESTRICTED,
    ClassificationLabel.NOT_ACTIONABLE,
    ClassificationLabel.EXISTING_FIX_PR,
    ClassificationLabel.CLAIMED,
    ClassificationLabel.NEEDS_INVESTIGATION,
    ClassificationLabel.ACTIONABLE,
)
"""Deterministic primary-label precedence from strongest blocker to actionable.

Resolution rules:
1. ``ALREADY_FIXED`` wins over everything: a merged fix or completed closure means no
   new contribution is needed.
2. ``CONTRIBUTION_RESTRICTED`` wins next: external contributors cannot submit PRs when
   repo policy or status blocks external contributions.
3. ``NOT_ACTIONABLE`` wins over open PRs/claims when an issue is closed as not planned,
   duplicate, or invalid/wontfix.
4. ``EXISTING_FIX_PR`` beats ``CLAIMED`` because an active open PR is stronger evidence
   of in-flight work than a bare comment or assignment.
5. ``CLAIMED`` beats ``NEEDS_INVESTIGATION`` only when an active, un-abandoned claim
   exists; if a claim is abandoned and critical evidence is missing, ``CLAIMED`` does
   not apply and ``NEEDS_INVESTIGATION`` is returned instead.
6. ``NEEDS_INVESTIGATION`` beats ``ACTIONABLE`` whenever critical evidence is missing
   or ambiguous, preventing unverified issues from being recommended.
7. ``ACTIONABLE`` is selected only when no blocking or uncertainty condition holds.
"""

_PRECEDENCE_RANK: dict[ClassificationLabel, int] = {
    label: idx for idx, label in enumerate(PRIMARY_LABEL_PRECEDENCE)
}


def resolve_primary_label(
    conditions: Sequence[ClassificationLabel],
    *,
    abandoned_claim: bool = False,
    missing_evidence: bool = False,
) -> ClassificationLabel:
    """Resolve a deterministic primary label when multiple conditions apply.

    If ``conditions`` is empty, returns ``ClassificationLabel.NEEDS_INVESTIGATION``.
    When ``abandoned_claim`` is ``True``, any ``CLAIMED`` condition is treated as
    inactive (stripped), and if ``missing_evidence`` is also ``True`` then
    ``NEEDS_INVESTIGATION`` is ensured so an abandoned claim with incomplete evidence
    never falls through to ``ACTIONABLE``.
    """
    active = set(conditions)

    if abandoned_claim:
        active.discard(ClassificationLabel.CLAIMED)
        if missing_evidence:
            active.add(ClassificationLabel.NEEDS_INVESTIGATION)
    elif missing_evidence and ClassificationLabel.ACTIONABLE in active:
        active.add(ClassificationLabel.NEEDS_INVESTIGATION)

    if not active:
        return ClassificationLabel.NEEDS_INVESTIGATION

    return min(active, key=lambda label: _PRECEDENCE_RANK[label])


class EvidenceItem(BaseModel):
    """Single sanitized unit of grounded evidence attached to a dataset sample."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    kind: EvidenceKind
    source_ref: str = Field(min_length=1)
    author: str | None = None
    author_association: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    captured_at: str | None = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("text", mode="before")
    @classmethod
    def _sanitize_evidence_text(cls, value: object) -> str:
        return sanitize_text("" if value is None else str(value))

    @field_validator("author", mode="before")
    @classmethod
    def _sanitize_author(cls, value: object) -> str | None:
        if value is None:
            return None
        return sanitize_optional_text(str(value), max_length=256)


class PullRequestRef(BaseModel):
    """Normalized reference to a pull request linked to the issue."""

    model_config = ConfigDict(extra="forbid")

    number: int = Field(ge=1)
    repo_full_name: str = Field(min_length=1)
    title: str
    state: str
    draft: bool = False
    merged: bool = False
    merged_at: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    closed_at: str | None = None
    captured_at: str | None = None
    author_login: str | None = None
    closing_issue_numbers: list[int] = Field(default_factory=list)
    html_url: str = Field(min_length=1)

    @field_validator("title", mode="before")
    @classmethod
    def _sanitize_pr_title(cls, value: object) -> str:
        return sanitize_text("" if value is None else str(value), max_length=2048)


class ContributionPolicy(BaseModel):
    """Repository contribution guideline summary and detected restrictions."""

    model_config = ConfigDict(extra="forbid")

    has_contributing_file: bool
    contributing_url: str | None = None
    summary: str | None = None
    restrictions_detected: list[str] = Field(default_factory=list)
    captured_at: str | None = None

    @field_validator("summary", mode="before")
    @classmethod
    def _sanitize_summary(cls, value: object) -> str | None:
        if value is None:
            return None
        return sanitize_optional_text(str(value), max_length=2048)


class CompletenessIndicators(BaseModel):
    """Completeness audit signals for an extracted issue sample."""

    model_config = ConfigDict(extra="forbid")

    has_body: bool
    comments_count: int = Field(ge=0)
    timeline_available: bool
    contributing_checked: bool
    pr_cross_refs_checked: bool
    missing_evidence: list[str] = Field(default_factory=list)
    completeness_score: float = Field(ge=0.0, le=1.0)


class DatasetTarget(BaseModel):
    """Classification target and grounded evidence citations."""

    model_config = ConfigDict(extra="forbid")

    status: ClassificationLabel | None = None
    secondary_conditions: list[ClassificationLabel] = Field(default_factory=list)
    recommend: bool | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class AnnotationProvenance(BaseModel):
    """Audit trail distinguishing unlabelled, weak-labelled, and verified samples."""

    model_config = ConfigDict(extra="forbid")

    review_status: ReviewStatus = "unlabelled"
    annotator: str | None = None
    annotated_at: str | None = None
    uncertainty_flag: bool = False
    notes: str | None = None
    weak_label_rule_version: str | None = None

    @field_validator("notes", mode="before")
    @classmethod
    def _sanitize_notes(cls, value: object) -> str | None:
        if value is None:
            return None
        return sanitize_optional_text(str(value), max_length=4096)


class DatasetSample(BaseModel):
    """Versioned canonical dataset sample representing one GitHub issue and its evidence."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = DATASET_SCHEMA_VERSION
    sample_id: str = Field(min_length=1)
    repo_full_name: str = Field(min_length=1)
    repo_family: str = Field(min_length=1)
    issue_number: int = Field(ge=1)
    issue_id: int = Field(ge=1)
    issue_title: str
    issue_body: str
    issue_state: str
    state_reason: str | None = None
    author_login: str = Field(min_length=1)
    author_association: str | None = None
    assignees: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str
    closed_at: str | None = None
    observed_at: str
    temporal_provenance: Literal["unknown", "point_in_time", "retrospective"] = "unknown"
    html_url: str = Field(min_length=1)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    related_prs: list[PullRequestRef] = Field(default_factory=list)
    contribution_policy: ContributionPolicy
    completeness: CompletenessIndicators
    target: DatasetTarget
    provenance: AnnotationProvenance

    @field_validator("issue_title", mode="before")
    @classmethod
    def _sanitize_issue_title(cls, value: object) -> str:
        return sanitize_text("" if value is None else str(value), max_length=2048)

    @field_validator("issue_body", mode="before")
    @classmethod
    def _sanitize_issue_body(cls, value: object) -> str:
        return sanitize_text("" if value is None else str(value))

    @model_validator(mode="after")
    def _validate_invariants(self) -> DatasetSample:
        errors = validate_sample_invariants(self)
        if errors:
            raise ValueError("; ".join(errors))
        return self


def validate_sample_invariants(sample: DatasetSample) -> list[str]:
    """Verify cross-field invariants on ``sample`` and return any error messages."""
    errors: list[str] = []

    if sample.schema_version != DATASET_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version {sample.schema_version!r}; "
            f"expected {DATASET_SCHEMA_VERSION!r}"
        )

    seen_evidence_ids: set[str] = set()
    duplicate_evidence_ids: list[str] = []
    for item in sample.evidence:
        if item.id in seen_evidence_ids:
            duplicate_evidence_ids.append(item.id)
        seen_evidence_ids.add(item.id)

    if duplicate_evidence_ids:
        dups = ", ".join(sorted(set(duplicate_evidence_ids)))
        errors.append(f"Duplicate evidence item IDs in sample {sample.sample_id!r}: {dups}")

    missing_refs = [eid for eid in sample.target.evidence_ids if eid not in seen_evidence_ids]
    if missing_refs:
        errors.append(
            f"target.evidence_ids references unknown evidence IDs: {', '.join(missing_refs)}"
        )

    if sample.provenance.review_status == "human_verified":
        if sample.target.status is None:
            errors.append("human_verified sample must have non-null target.status")
        if sample.target.recommend is None:
            errors.append("human_verified sample must have non-null target.recommend")
        annotator = sample.provenance.annotator
        if annotator is None or not annotator.strip():
            errors.append("human_verified sample must have non-empty provenance.annotator")

    return errors
