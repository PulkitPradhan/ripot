"""Unit tests for BF16 LoRA training config validation and SFT dataset preparation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation.splits import SplitAssignment
from ripot.datasets.schema import (
    AnnotationProvenance,
    ClassificationLabel,
    CompletenessIndicators,
    ContributionPolicy,
    DatasetSample,
    DatasetTarget,
    EvidenceItem,
    PullRequestRef,
    ReviewStatus,
)
from ripot.inference.parser import parse_structured_prediction
from training.config import TrainingConfig, load_training_config
from training.data import compute_assistant_loss_mask, prepare_sft_dataset


def _make_sample(
    *,
    repo_family: str,
    issue_number: int,
    observed_at: str,
    review_status: ReviewStatus = "human_verified",
    weak_label_rule_version: str | None = None,
    status: ClassificationLabel | None = ClassificationLabel.ACTIONABLE,
    recommend: bool | None = True,
    with_future: bool = False,
) -> DatasetSample:
    repo_full_name = f"{repo_family}/repo"
    evidence = [
        EvidenceItem(
            id="repo_metadata",
            kind="repo_metadata",
            source_ref=f"https://api.github.com/repos/{repo_full_name}",
            created_at="2026-01-01T00:00:00Z",
            text=f"repo={repo_full_name} | issue=#{issue_number}",
        ),
        EvidenceItem(
            id="issue_body",
            kind="issue_body",
            source_ref=f"https://github.com/{repo_full_name}/issues/{issue_number}",
            author="alice",
            created_at="2026-01-01T00:00:00Z",
            text="Clear issue reproduction details.",
        ),
    ]
    prs: list[PullRequestRef] = []
    if with_future:
        evidence.append(
            EvidenceItem(
                id="future_comment",
                kind="comment",
                source_ref=f"https://github.com/{repo_full_name}/issues/{issue_number}#c99",
                created_at="2026-02-01T00:00:00Z",
                text="Future comment that must be stripped.",
            )
        )
        prs.append(
            PullRequestRef(
                number=999,
                repo_full_name=repo_full_name,
                title="Future PR",
                state="closed",
                merged=True,
                created_at="2026-02-01T00:00:00Z",
                merged_at="2026-02-02T00:00:00Z",
                html_url=f"https://github.com/{repo_full_name}/pull/999",
            )
        )

    return DatasetSample(
        sample_id=f"{repo_full_name}#{issue_number}",
        repo_full_name=repo_full_name,
        repo_family=repo_family,
        issue_number=issue_number,
        issue_id=5000 + issue_number,
        issue_title=f"Issue {issue_number}",
        issue_body="Clear issue reproduction details.",
        issue_state="open",
        author_login="alice",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-02T00:00:00Z",
        observed_at=observed_at,
        temporal_provenance="point_in_time",
        html_url=f"https://github.com/{repo_full_name}/issues/{issue_number}",
        evidence=evidence,
        related_prs=prs,
        contribution_policy=ContributionPolicy(has_contributing_file=True),
        completeness=CompletenessIndicators(
            has_body=True,
            comments_count=0,
            timeline_available=True,
            contributing_checked=True,
            pr_cross_refs_checked=True,
            completeness_score=1.0,
        ),
        target=DatasetTarget(
            status=status,
            recommend=recommend,
            evidence_ids=["repo_metadata", "issue_body"],
        ),
        provenance=AnnotationProvenance(
            review_status=review_status,
            annotator="tester" if review_status == "human_verified" else None,
            annotated_at="2026-01-15T00:00:00Z" if review_status == "human_verified" else None,
            weak_label_rule_version=weak_label_rule_version,
        ),
    )


def test_load_training_config_yaml_and_reject_invalid_settings() -> None:
    """Default BF16 LoRA YAML loads cleanly and invalid/4B configs are rejected."""
    cfg = load_training_config(Path("training/configs/qwen3_5_2b_bf16_lora.yaml"))
    assert cfg.experiment_name == "qwen3_5_2b_bf16_lora_v1"
    assert cfg.model_id == "Qwen/Qwen3.5-2B"
    assert cfg.method == "bf16_lora"
    assert cfg.dtype == "bfloat16"
    assert cfg.quantization_bits is None
    assert cfg.lora_rank == 16
    assert cfg.lora_alpha == 32
    assert cfg.lora_dropout == 0.0
    assert cfg.assistant_only_loss is True
    assert cfg.seed == 42

    with pytest.raises(ValidationError, match=r"Qwen/Qwen3\.5-2B"):
        TrainingConfig(
            experiment_name="bad_4b",
            model_id="Qwen/Qwen3.5-4B",
        )

    with pytest.raises(ValidationError, match=r"Qwen/Qwen3\.5-2B"):
        TrainingConfig(
            experiment_name="bad_4b_legacy",
            model_id="Qwen/Qwen3-4B-Instruct-2507",
        )

    with pytest.raises(ValidationError, match="quantization_bits"):
        TrainingConfig(
            experiment_name="bad_qlora",
            quantization_bits=4,
        )

    with pytest.raises(ValidationError, match="bf16_lora"):
        TrainingConfig(
            experiment_name="bad_method",
            method="qlora",
        )

    with pytest.raises(ValidationError, match="bfloat16"):
        TrainingConfig(
            experiment_name="bad_dtype",
            dtype="float16",
        )


def test_prepare_sft_dataset_excludes_test_and_unlabelled_and_strips_future() -> None:
    """SFT dataset preparation filters provenance, drops test split, and strips future data."""
    cfg = load_training_config(Path("training/configs/qwen3_5_2b_bf16_lora.yaml"))

    verified_samples = [
        _make_sample(
            repo_family=f"fam{i:02d}",
            issue_number=i + 1,
            observed_at=f"2026-01-{10 + i:02d}T00:00:00Z",
            with_future=(i == 0),
        )
        for i in range(10)
    ]
    extra_samples = [
        _make_sample(
            repo_family="fam_unlabelled",
            issue_number=100,
            observed_at="2026-01-25T00:00:00Z",
            review_status="unlabelled",
            status=None,
            recommend=None,
        ),
        _make_sample(
            repo_family="fam_weak",
            issue_number=101,
            observed_at="2026-01-26T00:00:00Z",
            review_status="weakly_labelled",
            weak_label_rule_version="rules_v1",
        ),
        _make_sample(
            repo_family="fam_disputed",
            issue_number=102,
            observed_at="2026-01-27T00:00:00Z",
            review_status="disputed",
        ),
    ]

    note = "The retry count should be < 10."
    verified_samples[1].provenance.notes = note
    verified_samples[1].related_prs = [
        PullRequestRef(
            number=145,
            repo_full_name=repo,
            title="Closed related PR",
            state="closed",
            created_at="2026-01-01T00:00:00Z",
            html_url=f"https://github.com/{repo}/pull/145",
        )
        for repo in ("other/first", "other/second")
    ]
    prepared = prepare_sft_dataset([*verified_samples, *extra_samples], cfg)
    assert prepared.leakage_check.passed is True
    assert len(prepared.train_examples) == 6
    assert len(prepared.val_examples) == 1
    assert prepared.excluded_counts["test_split"] == 2
    assert prepared.excluded_counts["unlabelled"] == 1
    assert prepared.excluded_counts["weakly_labelled"] == 1
    assert prepared.excluded_counts["disputed"] == 1

    # Confirm test sample IDs never enter train or val.
    all_sft_ids = {ex.sample_id for ex in [*prepared.train_examples, *prepared.val_examples]}
    assert "fam08/repo#9" not in all_sft_ids
    assert "fam09/repo#10" not in all_sft_ids

    assert prepared.excluded_counts["temporal_or_stale_target"] == 1
    assert "fam00/repo#1" not in all_sft_ids

    # A temporally screened row has a prompt and target without future data.
    first_ex = prepared.train_examples[0]
    assert "<" not in first_ex.target_json
    assert json.loads(first_ex.target_json)["rationale"] == note
    assert first_ex.messages[-1]["content"] == first_ex.target_json
    assert "future_comment" not in first_ex.prompt_messages[1]["content"]
    assert "Future PR" not in first_ex.prompt_messages[1]["content"]
    parsed_back = parse_structured_prediction(first_ex.target_json, verified_samples[1])
    assert parsed_back.status == ClassificationLabel.ACTIONABLE
    assert parsed_back.recommend is True
    assert parsed_back.retrieved_pr_numbers == []


def test_prepare_sft_dataset_teacher_distilled_isolated_to_train() -> None:
    """Teacher-distilled samples are allowed only in train when enabled, never in val."""
    cfg = load_training_config(Path("training/configs/qwen3_5_2b_bf16_lora.yaml")).model_copy(
        update={"allow_teacher_distilled": True}
    )

    train_verified = _make_sample(
        repo_family="fam_a",
        issue_number=1,
        observed_at="2026-01-05T00:00:00Z",
    )
    train_teacher = _make_sample(
        repo_family="fam_a",
        issue_number=2,
        observed_at="2026-01-06T00:00:00Z",
        review_status="weakly_labelled",
        weak_label_rule_version="teacher_distilled_v1",
    )
    val_verified = _make_sample(
        repo_family="fam_b",
        issue_number=3,
        observed_at="2026-01-10T00:00:00Z",
    )
    val_teacher = _make_sample(
        repo_family="fam_b",
        issue_number=4,
        observed_at="2026-01-11T00:00:00Z",
        review_status="weakly_labelled",
        weak_label_rule_version="teacher_distilled_v1",
    )
    test_verified = _make_sample(
        repo_family="fam_c",
        issue_number=5,
        observed_at="2026-01-15T00:00:00Z",
    )

    splits = SplitAssignment(
        train=[train_verified, train_teacher],
        val=[val_verified, val_teacher],
        test=[test_verified],
    )
    prepared = prepare_sft_dataset([], cfg, split_assignment=splits)
    assert [ex.sample_id for ex in prepared.train_examples] == [
        train_verified.sample_id,
        train_teacher.sample_id,
    ]
    assert [ex.sample_id for ex in prepared.val_examples] == [val_verified.sample_id]
    assert prepared.excluded_counts["test_split"] == 1
    assert prepared.excluded_counts["weakly_labelled"] == 1


def test_compute_assistant_loss_mask() -> None:
    """Prompt tokens are masked to -100 while assistant tokens retain their IDs."""
    input_ids = [10, 20, 30, 40, 50]
    labels = compute_assistant_loss_mask(input_ids, prompt_len=3)
    assert labels == [-100, -100, -100, 40, 50]

    assert compute_assistant_loss_mask(input_ids, prompt_len=0) == input_ids
    assert compute_assistant_loss_mask(input_ids, prompt_len=5) == [-100] * 5

    with pytest.raises(ValueError, match="prompt_len"):
        compute_assistant_loss_mask(input_ids, prompt_len=-1)

    with pytest.raises(ValueError, match="prompt_len"):
        compute_assistant_loss_mask(input_ids, prompt_len=6)
