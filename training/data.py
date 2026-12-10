"""Temporally screened SFT dataset preparation and assistant-only loss masking."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evaluation.splits import (
    LeakageCheckReport,
    SplitAssignment,
    build_leakage_free_splits,
    verify_no_leakage,
)
from ripot.datasets.schema import ClassificationLabel, DatasetSample, ReviewStatus
from ripot.github.sanitizer import sanitize_text, scrub_secrets
from ripot.inference.prompts import build_evidence_messages, serialize_chat_json
from ripot.verification.guards import TemporalEvidenceError, research_sample, unambiguous_pr_numbers
from training.config import TrainingConfig


class SFTExample(BaseModel):
    """Single formatted supervised fine-tuning record (no ``test`` samples allowed)."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    split: Literal["train", "val"]
    provenance_status: ReviewStatus
    prompt_messages: list[dict[str, str]]
    target_json: str
    messages: list[dict[str, str]]
    assistant_only_loss: bool = True


class PreparedSFTDataset(BaseModel):
    """Leakage-checked train/val SFT records and exclusion audit counts."""

    model_config = ConfigDict(extra="forbid")

    train_examples: list[SFTExample] = Field(default_factory=list)
    val_examples: list[SFTExample] = Field(default_factory=list)
    excluded_counts: dict[str, int] = Field(default_factory=dict)
    leakage_check: LeakageCheckReport


def compute_assistant_loss_mask(input_ids: Sequence[int], prompt_len: int) -> list[int]:
    """Return token labels masking prompt tokens with ``-100`` for assistant-only loss."""
    if prompt_len < 0 or prompt_len > len(input_ids):
        msg = f"prompt_len ({prompt_len}) must be between 0 and len(input_ids) ({len(input_ids)})."
        raise ValueError(msg)
    return [-100] * prompt_len + [int(token_id) for token_id in input_ids[prompt_len:]]


def _is_human_verified(sample: DatasetSample) -> bool:
    return (
        sample.provenance.review_status == "human_verified"
        and sample.target.status is not None
        and sample.target.recommend is not None
    )


def _is_teacher_distilled(sample: DatasetSample) -> bool:
    rule_version = (sample.provenance.weak_label_rule_version or "").strip().lower()
    return (
        sample.provenance.review_status == "weakly_labelled"
        and rule_version.startswith("teacher_distilled_")
        and sample.target.status is not None
        and sample.target.recommend is not None
    )


def _build_target_json(sample: DatasetSample) -> str:
    assert sample.target.status is not None
    assert sample.target.recommend is not None
    abstained = sample.target.status == ClassificationLabel.NEEDS_INVESTIGATION
    recommend = (sample.target.status == ClassificationLabel.ACTIONABLE) and bool(
        sample.target.recommend
    )
    payload: dict[str, object] = {
        "status": sample.target.status.value,
        "secondary_conditions": [cond.value for cond in sample.target.secondary_conditions],
        "recommend": recommend,
        "confidence": 1.0,
        "evidence_ids": list(sample.target.evidence_ids),
        "retrieved_pr_numbers": unambiguous_pr_numbers(sample.related_prs),
        "abstained": abstained,
        "rationale": sanitize_text(scrub_secrets(sample.provenance.notes or ""), max_length=2_000),
    }
    return serialize_chat_json(payload)


def _format_sft_example(
    sample: DatasetSample,
    *,
    split: Literal["train", "val"],
    assistant_only_loss: bool,
) -> SFTExample:
    clean = sample
    prompt_messages = build_evidence_messages(clean)
    target_json = _build_target_json(clean)
    messages = [*prompt_messages, {"role": "assistant", "content": target_json}]
    return SFTExample(
        sample_id=clean.sample_id,
        split=split,
        provenance_status=clean.provenance.review_status,
        prompt_messages=prompt_messages,
        target_json=target_json,
        messages=messages,
        assistant_only_loss=assistant_only_loss,
    )


def prepare_sft_dataset(
    samples: Sequence[DatasetSample],
    config: TrainingConfig,
    split_assignment: SplitAssignment | None = None,
) -> PreparedSFTDataset:
    """Prepare temporally screened train and validation SFT examples, excluding test rows.

    By default, only ``human_verified`` samples are included. When
    ``config.allow_teacher_distilled=True``, samples tagged with a teacher-distilled
    ``weak_label_rule_version`` are permitted strictly inside the ``train`` split while
    ``val`` remains 100% ``human_verified``.
    """
    excluded: Counter[str] = Counter()

    def accept(sample: DatasetSample, *, allow_teacher: bool) -> DatasetSample | None:
        if not (_is_human_verified(sample) or (allow_teacher and _is_teacher_distilled(sample))):
            excluded[sample.provenance.review_status] += 1
            return None
        try:
            return research_sample(sample)
        except TemporalEvidenceError:
            excluded["temporal_or_stale_target"] += 1
            return None

    if split_assignment is not None:
        verify_no_leakage(split_assignment, raise_on_error=True)
        excluded["test_split"] += len(split_assignment.test)

        effective_assignment = SplitAssignment(
            train=[
                clean
                for sample in split_assignment.train
                if (clean := accept(sample, allow_teacher=config.allow_teacher_distilled))
                is not None
            ],
            val=[
                clean
                for sample in split_assignment.val
                if (clean := accept(sample, allow_teacher=False)) is not None
            ],
            group_ids=dict(split_assignment.group_ids),
            temporal_partition_warning=split_assignment.temporal_partition_warning,
        )
        leakage_report = verify_no_leakage(effective_assignment, raise_on_error=True)
    else:
        eligible: list[DatasetSample] = []
        for sample in samples:
            clean = accept(sample, allow_teacher=config.allow_teacher_distilled)
            if clean is not None:
                eligible.append(clean)
        splits = build_leakage_free_splits(eligible, strip_future=False)
        excluded["test_split"] += len(splits.test)
        excluded["weakly_labelled"] += sum(_is_teacher_distilled(s) for s in splits.val)
        effective_assignment = splits.model_copy(
            update={"val": [sample for sample in splits.val if _is_human_verified(sample)]}
        )
        leakage_report = verify_no_leakage(effective_assignment, raise_on_error=True)

    train_examples = [
        _format_sft_example(
            sample,
            split="train",
            assistant_only_loss=config.assistant_only_loss,
        )
        for sample in effective_assignment.train
    ]
    val_examples = [
        _format_sft_example(
            sample,
            split="val",
            assistant_only_loss=config.assistant_only_loss,
        )
        for sample in effective_assignment.val
    ]

    return PreparedSFTDataset(
        train_examples=train_examples,
        val_examples=val_examples,
        excluded_counts=dict(sorted(excluded.items())),
        leakage_check=leakage_report,
    )
