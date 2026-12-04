"""Unit tests for versioned dataset schema, invariants, and label precedence."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ripot.datasets.schema import (
    DATASET_SCHEMA_VERSION,
    PRIMARY_LABEL_PRECEDENCE,
    AnnotationProvenance,
    ClassificationLabel,
    CompletenessIndicators,
    ContributionPolicy,
    DatasetSample,
    DatasetTarget,
    EvidenceItem,
    PullRequestRef,
    resolve_primary_label,
    validate_sample_invariants,
)
from ripot.datasets.store import load_samples_jsonl, save_samples_jsonl, validate_dataset_file


def _make_sample(
    *,
    evidence: list[EvidenceItem] | None = None,
    target: DatasetTarget | None = None,
    provenance: AnnotationProvenance | None = None,
    schema_version: str = DATASET_SCHEMA_VERSION,
) -> DatasetSample:
    ev = (
        evidence
        if evidence is not None
        else [
            EvidenceItem(
                id="repo_metadata",
                kind="repo_metadata",
                source_ref="https://api.github.com/repos/acme/demo",
                text="repo=acme/demo | issue=#1 | state=open",
            ),
            EvidenceItem(
                id="issue_body",
                kind="issue_body",
                source_ref="https://github.com/acme/demo/issues/1",
                author="alice",
                text="Steps to reproduce bug.",
            ),
        ]
    )
    return DatasetSample(
        schema_version=schema_version,
        sample_id="acme/demo#1",
        repo_full_name="acme/demo",
        repo_family="acme",
        issue_number=1,
        issue_id=101,
        issue_title="Bug title",
        issue_body="Steps to reproduce bug.",
        issue_state="open",
        author_login="alice",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-02T00:00:00Z",
        observed_at="2026-01-03T00:00:00Z",
        html_url="https://github.com/acme/demo/issues/1",
        evidence=ev,
        related_prs=[
            PullRequestRef(
                number=5,
                repo_full_name="acme/demo",
                title="Draft fix",
                state="open",
                draft=True,
                html_url="https://github.com/acme/demo/pull/5",
            )
        ],
        contribution_policy=ContributionPolicy(has_contributing_file=True),
        completeness=CompletenessIndicators(
            has_body=True,
            comments_count=0,
            timeline_available=True,
            contributing_checked=True,
            pr_cross_refs_checked=True,
            completeness_score=1.0,
        ),
        target=target or DatasetTarget(),
        provenance=provenance or AnnotationProvenance(),
    )


def test_schema_version_and_precedence_tuple() -> None:
    """Schema version and full label precedence order are explicitly defined."""
    assert DATASET_SCHEMA_VERSION == "1.0.0"
    assert PRIMARY_LABEL_PRECEDENCE == (
        ClassificationLabel.ALREADY_FIXED,
        ClassificationLabel.CONTRIBUTION_RESTRICTED,
        ClassificationLabel.NOT_ACTIONABLE,
        ClassificationLabel.EXISTING_FIX_PR,
        ClassificationLabel.CLAIMED,
        ClassificationLabel.NEEDS_INVESTIGATION,
        ClassificationLabel.ACTIONABLE,
    )
    assert set(PRIMARY_LABEL_PRECEDENCE) == set(ClassificationLabel)


def test_resolve_primary_label_precedence_and_abandoned_claim() -> None:
    """`resolve_primary_label` handles multi-condition & abandoned claim cases."""
    assert resolve_primary_label([]) == ClassificationLabel.NEEDS_INVESTIGATION
    assert (
        resolve_primary_label([ClassificationLabel.ACTIONABLE, ClassificationLabel.ALREADY_FIXED])
        == ClassificationLabel.ALREADY_FIXED
    )
    assert (
        resolve_primary_label(
            [ClassificationLabel.EXISTING_FIX_PR, ClassificationLabel.CONTRIBUTION_RESTRICTED]
        )
        == ClassificationLabel.CONTRIBUTION_RESTRICTED
    )
    assert (
        resolve_primary_label([ClassificationLabel.CLAIMED, ClassificationLabel.EXISTING_FIX_PR])
        == ClassificationLabel.EXISTING_FIX_PR
    )
    assert (
        resolve_primary_label(
            [ClassificationLabel.NEEDS_INVESTIGATION, ClassificationLabel.CLAIMED]
        )
        == ClassificationLabel.CLAIMED
    )
    assert (
        resolve_primary_label(
            [ClassificationLabel.ACTIONABLE, ClassificationLabel.NEEDS_INVESTIGATION]
        )
        == ClassificationLabel.NEEDS_INVESTIGATION
    )

    # Abandoned claim + missing evidence -> NEEDS_INVESTIGATION, never CLAIMED/ACTIONABLE
    assert (
        resolve_primary_label(
            [ClassificationLabel.CLAIMED, ClassificationLabel.ACTIONABLE],
            abandoned_claim=True,
            missing_evidence=True,
        )
        == ClassificationLabel.NEEDS_INVESTIGATION
    )


def test_evidence_item_sanitizes_control_chars_and_forbids_extra() -> None:
    """Control chars are sanitized and unknown fields are rejected by strict Pydantic config."""
    item = EvidenceItem(
        id="issue_body",
        kind="issue_body",
        source_ref="https://github.com/acme/demo/issues/1",
        text="Hello\x00world\x07\nline2",
    )
    assert "\x00" not in item.text
    assert "\x07" not in item.text
    assert item.text == "Helloworld\nline2"

    with pytest.raises(ValidationError):
        EvidenceItem.model_validate(
            {
                "id": "x",
                "kind": "issue_body",
                "source_ref": "https://example.com",
                "text": "ok",
                "unexpected_extra": 123,
            }
        )


def test_rejects_invalid_evidence_ids() -> None:
    """Samples referencing nonexistent `target.evidence_ids` must fail validation."""
    with pytest.raises(ValidationError, match="unknown evidence IDs"):
        _make_sample(
            target=DatasetTarget(
                status=ClassificationLabel.ACTIONABLE,
                recommend=True,
                evidence_ids=["issue_body", "nonexistent_id"],
            )
        )


def test_rejects_duplicate_evidence_ids() -> None:
    """Samples with duplicate `evidence` IDs must fail validation."""
    dup = EvidenceItem(
        id="dup_id",
        kind="comment",
        source_ref="https://github.com/acme/demo/issues/1#issuecomment-1",
        text="first",
    )
    with pytest.raises(ValidationError, match="Duplicate evidence item IDs"):
        _make_sample(evidence=[dup, dup])


def test_human_verified_invariants() -> None:
    """`human_verified` requires non-null status, recommend, and non-empty annotator."""
    with pytest.raises(ValidationError, match=r"non-null target\.status"):
        _make_sample(
            target=DatasetTarget(status=None, recommend=True, evidence_ids=["issue_body"]),
            provenance=AnnotationProvenance(review_status="human_verified", annotator="reviewer1"),
        )

    with pytest.raises(ValidationError, match=r"non-null target\.recommend"):
        _make_sample(
            target=DatasetTarget(
                status=ClassificationLabel.ACTIONABLE,
                recommend=None,
                evidence_ids=["issue_body"],
            ),
            provenance=AnnotationProvenance(review_status="human_verified", annotator="reviewer1"),
        )

    with pytest.raises(ValidationError, match=r"non-empty provenance\.annotator"):
        _make_sample(
            target=DatasetTarget(
                status=ClassificationLabel.ACTIONABLE,
                recommend=True,
                evidence_ids=["issue_body"],
            ),
            provenance=AnnotationProvenance(review_status="human_verified", annotator="   "),
        )

    valid = _make_sample(
        target=DatasetTarget(
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            evidence_ids=["issue_body"],
        ),
        provenance=AnnotationProvenance(
            review_status="human_verified",
            annotator="reviewer1",
            annotated_at="2026-01-04T00:00:00Z",
        ),
    )
    assert validate_sample_invariants(valid) == []


def test_save_samples_jsonl_rejects_model_copy_invariant_violations(tmp_path: Path) -> None:
    """`save_samples_jsonl` enforces invariants even when `model_copy()` bypasses validators."""
    base = _make_sample()
    out_path = tmp_path / "out.jsonl"

    bad_verified = base.model_copy(
        update={
            "provenance": AnnotationProvenance(review_status="human_verified", annotator=None),
        }
    )
    with pytest.raises(ValueError, match="human_verified"):
        save_samples_jsonl([bad_verified], out_path)
    assert not out_path.exists()

    bad_evidence = base.model_copy(
        update={
            "target": DatasetTarget(
                status=ClassificationLabel.ACTIONABLE,
                recommend=True,
                evidence_ids=["missing_id"],
            ),
        }
    )
    with pytest.raises(ValueError, match="unknown evidence IDs"):
        save_samples_jsonl([bad_evidence], out_path)
    assert not out_path.exists()

    with pytest.raises(ValueError, match="Duplicate sample_id"):
        save_samples_jsonl([base, base.model_copy()], out_path)
    assert not out_path.exists()


def test_dataset_roundtrip_redacts_during_load_and_export(tmp_path: Path) -> None:
    sample = _make_sample().model_copy(update={"issue_body": 'Password: "fictional credential"'})
    sample_path = tmp_path / "sample.jsonl"
    sample_path.write_text(sample.model_dump_json() + "\n", encoding="utf-8")
    loaded = load_samples_jsonl(sample_path)[0]
    assert "fictional credential" not in loaded.issue_body
    assert loaded.sample_id == sample.sample_id

    save_samples_jsonl([sample], sample_path)
    assert "fictional credential" not in sample_path.read_text(encoding="utf-8")


def test_validation_errors_omit_input_data(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text('{"unknown_field":"fictional password"}\n', encoding="utf-8")
    report = validate_dataset_file(invalid)
    assert not report.valid
    assert all("fictional password" not in error for error in report.errors)
