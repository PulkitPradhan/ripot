"""Leakage-free SFT dataset preparation and assistant-only loss masking."""

from __future__ import annotations

import json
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
from ripot.inference.prompts import build_evidence_messages
from ripot.verification.guards import strip_future_events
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
        and ("teacher" in rule_version)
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
    payload = {
        "status": sample.target.status.value,
        "secondary_conditions": [cond.value for cond in sample.target.secondary_conditions],
        "recommend": recommend,
        "confidence": 1.0,
        "evidence_ids": list(sample.target.evidence_ids),
        "retrieved_pr_numbers": [pr.number for pr in sample.related_prs],
        "abstained": abstained,
        "rationale": sample.provenance.notes or "",
    }
    return json.dumps(payload, ensure_ascii=False)


def _format_sft_example(
    sample: DatasetSample,
    *,
    split: Literal["train", "val"],
    assistant_only_loss: bool,
) -> SFTExample:
    clean = strip_future_events(sample)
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
    """Prepare leakage-free ``train`` and ``val`` SFT examples, never including ``test``.

    By default, only ``human_verified`` samples are included. When
    ``config.allow_teacher_distilled=True``, samples tagged with a teacher-distilled
    ``weak_label_rule_version`` are permitted strictly inside the ``train`` split while
    ``val`` remains 100% ``human_verified``.
    """
    excluded: Counter[str] = Counter()

    if split_assignment is not None:
        verify_no_leakage(split_assignment, raise_on_error=True)
        excluded["test_split"] += len(split_assignment.test)

        train_candidates: list[DatasetSample] = []
        for sample in split_assignment.train:
            if _is_human_verified(sample) or (
                config.allow_teacher_distilled and _is_teacher_distilled(sample)
            ):
                train_candidates.append(sample)
            else:
                excluded[sample.provenance.review_status] += 1

        val_candidates: list[DatasetSample] = []
        for sample in split_assignment.val:
            if _is_human_verified(sample):
                val_candidates.append(sample)
            else:
                excluded[sample.provenance.review_status] += 1

        effective_assignment = SplitAssignment(
            train=[strip_future_events(s) for s in train_candidates],
            val=[strip_future_events(s) for s in val_candidates],
            test=[],
            group_ids=dict(split_assignment.group_ids),
        )
        leakage_report = verify_no_leakage(effective_assignment, raise_on_error=True)
    else:
        verified_samples: list[DatasetSample] = []
        teacher_samples: list[DatasetSample] = []
        for sample in samples:
            if _is_human_verified(sample):
                verified_samples.append(sample)
            elif config.allow_teacher_distilled and _is_teacher_distilled(sample):
                teacher_samples.append(sample)
            else:
                excluded[sample.provenance.review_status] += 1

        splits = build_leakage_free_splits(verified_samples, strip_future=True)
        excluded["test_split"] += len(splits.test)

        train_candidates = list(splits.train)
        if teacher_samples:
            train_candidates.extend(strip_future_events(s) for s in teacher_samples)

        effective_assignment = SplitAssignment(
            train=train_candidates,
            val=list(splits.val),
            test=list(splits.test),
            group_ids=dict(splits.group_ids),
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
