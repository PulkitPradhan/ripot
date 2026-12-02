"""Exact deterministic evaluation metrics, bootstrap CIs, and error attribution."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from ripot.datasets.schema import ClassificationLabel, DatasetSample
from ripot.verification.guards import strip_future_events
from ripot.verification.models import VerificationPrediction

ALL_CLASSIFICATION_LABELS: tuple[ClassificationLabel, ...] = tuple(ClassificationLabel)


class PerClassMetrics(BaseModel):
    """Precision, recall, F1, and support for a single ``ClassificationLabel``."""

    model_config = ConfigDict(extra="forbid")

    label: str
    precision: float
    recall: float
    f1: float
    support: int


class EvidenceCorrectnessMetrics(BaseModel):
    """Grounded evidence citation quality metrics."""

    model_config = ConfigDict(extra="forbid")

    mean_jaccard: float
    exact_subset_containment_rate: float
    valid_id_compliance_rate: float
    mean_evidence_recall: float
    mean_evidence_precision: float


class PRRetrievalMetrics(BaseModel):
    """Pull-request retrieval Recall@K over samples with ground-truth PRs."""

    model_config = ConfigDict(extra="forbid")

    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    evaluated_samples_with_prs: int


class ErrorAttributionBreakdown(BaseModel):
    """Separation of misclassifications into retrieval vs classification failures."""

    model_config = ConfigDict(extra="forbid")

    total_errors: int
    retrieval_failures: int
    classification_failures: int


class BootstrapInterval(BaseModel):
    """Deterministic percentile 95% bootstrap confidence interval."""

    model_config = ConfigDict(extra="forbid")

    point_estimate: float
    lower_95: float
    upper_95: float


class BootstrapConfidenceIntervals(BaseModel):
    """Seeded 95% bootstrap confidence intervals for headline metrics."""

    model_config = ConfigDict(extra="forbid")

    n_bootstrap: int
    seed: int
    recommendation_precision: BootstrapInterval
    opportunity_recall: BootstrapInterval
    macro_f1: BootstrapInterval


class EvaluationMetrics(BaseModel):
    """Complete deterministic classification, ranking, evidence, and safety metrics."""

    model_config = ConfigDict(extra="forbid")

    sample_count: int
    recommendation_precision: float
    opportunity_recall: float
    claim_detection_f1: float
    competing_pr_detection_f1: float
    evidence_correctness: EvidenceCorrectnessMetrics
    valid_structured_outputs_rate: float
    macro_f1: float
    macro_f1_present: float
    per_class: dict[str, PerClassMetrics]
    confusion_matrix: dict[str, dict[str, int]]
    precision_at_5: float
    precision_at_10: float
    pr_retrieval_recall_at_k: PRRetrievalMetrics
    false_actionable_recommendation_rate: float
    abstention_rate: float
    coverage: float
    selective_recommendation_precision: float
    retrieval_vs_classification_failures: ErrorAttributionBreakdown
    bootstrap_confidence_intervals: BootstrapConfidenceIntervals


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 6) if den > 0.0 else 0.0


def _binary_f1(y_true: Sequence[bool], y_pred: Sequence[bool]) -> tuple[float, float, float, int]:
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t and not p)
    support = sum(1 for t in y_true if t)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return (round(precision, 6), round(recall, 6), round(f1, 6), support)


def _recommend_ranking_score(pred: VerificationPrediction) -> tuple[int, float, str]:
    """Deterministic key for ranking samples by recommendation confidence descending."""
    if pred.abstained:
        return (0, 0.0, pred.sample_id)
    if pred.recommend:
        return (2, pred.confidence, pred.sample_id)
    return (1, 1.0 - pred.confidence, pred.sample_id)


def compute_recommendation_precision(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
) -> float:
    """Precision of ``pred.recommend is True`` against ``sample.target.recommend is True``."""
    recommended_indices = [idx for idx, pred in enumerate(predictions) if pred.recommend]
    if not recommended_indices:
        return 0.0
    tp = sum(1 for idx in recommended_indices if samples[idx].target.recommend is True)
    return _safe_div(tp, len(recommended_indices))


def compute_opportunity_recall(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
) -> float:
    """Recall on ground-truth actionable opportunities (``target.recommend is True``)."""
    gt_positives = [idx for idx, sample in enumerate(samples) if sample.target.recommend is True]
    if not gt_positives:
        return 0.0
    tp = sum(1 for idx in gt_positives if predictions[idx].recommend)
    return _safe_div(tp, len(gt_positives))


def compute_label_f1(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
    label: ClassificationLabel,
) -> float:
    """Compute binary F1 for a specific ``ClassificationLabel``."""
    y_true = [sample.target.status == label for sample in samples]
    y_pred = [pred.status == label for pred in predictions]
    _, _, f1, _ = _binary_f1(y_true, y_pred)
    return f1


def compute_false_actionable_recommendation_rate(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
) -> float:
    """False-positive rate of ``recommend=True`` over non-actionable ground-truth samples."""
    non_actionable = [
        idx for idx, sample in enumerate(samples) if sample.target.recommend is not True
    ]
    if not non_actionable:
        return 0.0
    fp = sum(1 for idx in non_actionable if predictions[idx].recommend)
    return _safe_div(fp, len(non_actionable))


def compute_abstention_metrics(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
) -> tuple[float, float, float]:
    """Return ``(abstention_rate, coverage, selective_recommendation_precision)``."""
    n = len(samples)
    if n == 0:
        return (0.0, 0.0, 0.0)
    abstained_count = sum(1 for pred in predictions if pred.abstained)
    abstention_rate = _safe_div(abstained_count, n)
    coverage = round(1.0 - abstention_rate, 6)

    selective_rec_indices = [
        idx for idx, pred in enumerate(predictions) if not pred.abstained and pred.recommend
    ]
    if not selective_rec_indices:
        selective_precision = 0.0
    else:
        tp = sum(1 for idx in selective_rec_indices if samples[idx].target.recommend is True)
        selective_precision = _safe_div(tp, len(selective_rec_indices))
    return (abstention_rate, coverage, selective_precision)


def compute_precision_at_k(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
    k: int,
) -> float:
    """Compute Precision@K ranking predictions by recommendation confidence descending."""
    if k <= 0 or not samples:
        return 0.0
    ranked = sorted(
        zip(samples, predictions, strict=True),
        key=lambda pair: (
            -_recommend_ranking_score(pair[1])[0],
            -_recommend_ranking_score(pair[1])[1],
            pair[0].sample_id,
        ),
    )
    top_k = ranked[: min(k, len(ranked))]
    hits = sum(1 for sample, _ in top_k if sample.target.recommend is True)
    return _safe_div(hits, len(top_k))


def compute_pr_retrieval_recall_at_k(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
) -> PRRetrievalMetrics:
    """Compute PR retrieval Recall@1, Recall@3, Recall@5 over samples with ground-truth PRs."""
    r1_scores: list[float] = []
    r3_scores: list[float] = []
    r5_scores: list[float] = []
    for sample, pred in zip(samples, predictions, strict=True):
        gt_prs = {pr.number for pr in sample.related_prs}
        if not gt_prs:
            continue
        retrieved = pred.retrieved_pr_numbers
        r1_scores.append(len(set(retrieved[:1]) & gt_prs) / len(gt_prs))
        r3_scores.append(len(set(retrieved[:3]) & gt_prs) / len(gt_prs))
        r5_scores.append(len(set(retrieved[:5]) & gt_prs) / len(gt_prs))

    evaluated = len(r1_scores)
    if evaluated == 0:
        return PRRetrievalMetrics(
            recall_at_1=0.0,
            recall_at_3=0.0,
            recall_at_5=0.0,
            evaluated_samples_with_prs=0,
        )
    return PRRetrievalMetrics(
        recall_at_1=round(sum(r1_scores) / evaluated, 6),
        recall_at_3=round(sum(r3_scores) / evaluated, 6),
        recall_at_5=round(sum(r5_scores) / evaluated, 6),
        evaluated_samples_with_prs=evaluated,
    )


def compute_evidence_correctness(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
) -> EvidenceCorrectnessMetrics:
    """Compute Jaccard, exact-subset containment, and valid-ID compliance for evidence."""
    if not samples:
        return EvidenceCorrectnessMetrics(
            mean_jaccard=0.0,
            exact_subset_containment_rate=0.0,
            valid_id_compliance_rate=0.0,
            mean_evidence_recall=0.0,
            mean_evidence_precision=0.0,
        )

    jaccards: list[float] = []
    containments: list[float] = []
    valid_id_flags: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []

    for sample, pred in zip(samples, predictions, strict=True):
        clean_sample = strip_future_events(sample)
        available_ids = {item.id for item in clean_sample.evidence}
        gt_set = set(sample.target.evidence_ids)
        pred_set = set(pred.evidence_ids)

        valid_id_flags.append(1.0 if pred_set.issubset(available_ids) else 0.0)

        union = gt_set | pred_set
        inter = gt_set & pred_set
        jaccards.append((len(inter) / len(union)) if union else 1.0)
        containments.append(1.0 if gt_set.issubset(pred_set) else 0.0)
        recalls.append((len(inter) / len(gt_set)) if gt_set else 1.0)
        precisions.append(
            (len(inter) / len(pred_set)) if pred_set else (1.0 if not gt_set else 0.0)
        )

    n = len(samples)
    return EvidenceCorrectnessMetrics(
        mean_jaccard=round(sum(jaccards) / n, 6),
        exact_subset_containment_rate=round(sum(containments) / n, 6),
        valid_id_compliance_rate=round(sum(valid_id_flags) / n, 6),
        mean_evidence_recall=round(sum(recalls) / n, 6),
        mean_evidence_precision=round(sum(precisions) / n, 6),
    )


def compute_per_class_and_confusion(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
) -> tuple[float, float, dict[str, PerClassMetrics], dict[str, dict[str, int]]]:
    """Compute macro F1, per-class metrics, and 7x7 confusion matrix."""
    confusion: dict[str, dict[str, int]] = {
        true_lbl.value: {pred_lbl.value: 0 for pred_lbl in ALL_CLASSIFICATION_LABELS}
        for true_lbl in ALL_CLASSIFICATION_LABELS
    }

    for sample, pred in zip(samples, predictions, strict=True):
        if sample.target.status is None:
            msg = f"Cannot evaluate unlabelled sample {sample.sample_id!r} (target.status is None)."
            raise ValueError(msg)
        confusion[sample.target.status.value][pred.status.value] += 1

    per_class: dict[str, PerClassMetrics] = {}
    f1_all: list[float] = []
    f1_present: list[float] = []

    for label in ALL_CLASSIFICATION_LABELS:
        y_true = [sample.target.status == label for sample in samples]
        y_pred = [pred.status == label for pred in predictions]
        precision, recall, f1, support = _binary_f1(y_true, y_pred)
        per_class[label.value] = PerClassMetrics(
            label=label.value,
            precision=precision,
            recall=recall,
            f1=f1,
            support=support,
        )
        f1_all.append(f1)
        if support > 0:
            f1_present.append(f1)

    macro_f1 = round(sum(f1_all) / len(f1_all), 6) if f1_all else 0.0
    macro_f1_present = round(sum(f1_present) / len(f1_present), 6) if f1_present else 0.0
    return (macro_f1, macro_f1_present, per_class, confusion)


def compute_retrieval_vs_classification_failures(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
) -> ErrorAttributionBreakdown:
    """Attribute label errors to retrieval/completeness gaps vs pure classification."""
    total_errors = 0
    retrieval_failures = 0
    classification_failures = 0

    for sample, pred in zip(samples, predictions, strict=True):
        if sample.target.status is None or pred.status == sample.target.status:
            continue
        total_errors += 1

        clean = strip_future_events(sample)
        gt_pr_numbers = {pr.number for pr in sample.related_prs}
        missing_prs = bool(gt_pr_numbers - set(pred.retrieved_pr_numbers))
        missing_gt_evidence = not set(sample.target.evidence_ids).issubset(set(pred.evidence_ids))
        incomplete_sample = (
            not clean.completeness.timeline_available
            or not clean.completeness.pr_cross_refs_checked
            or bool(clean.completeness.missing_evidence)
        )

        if missing_prs or missing_gt_evidence or incomplete_sample:
            retrieval_failures += 1
        else:
            classification_failures += 1

    return ErrorAttributionBreakdown(
        total_errors=total_errors,
        retrieval_failures=retrieval_failures,
        classification_failures=classification_failures,
    )


def _bootstrap_metric(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
    metric_fn: Callable[[Sequence[DatasetSample], Sequence[VerificationPrediction]], float],
    *,
    n_bootstrap: int,
    seed: int,
) -> BootstrapInterval:
    point = metric_fn(samples, predictions)
    n = len(samples)
    if n <= 1 or n_bootstrap <= 0:
        return BootstrapInterval(point_estimate=point, lower_95=point, upper_95=point)

    rng = np.random.default_rng(seed)
    boot_values = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        sampled_x = [samples[int(i)] for i in indices]
        sampled_y = [predictions[int(i)] for i in indices]
        boot_values[b] = metric_fn(sampled_x, sampled_y)

    lower, upper = np.percentile(boot_values, [2.5, 97.5])
    return BootstrapInterval(
        point_estimate=point,
        lower_95=round(float(lower), 6),
        upper_95=round(float(upper), 6),
    )


def compute_bootstrap_confidence_intervals(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> BootstrapConfidenceIntervals:
    """Compute deterministic seeded 95% bootstrap CIs for headline metrics."""

    def _macro_f1_fn(
        s_sub: Sequence[DatasetSample], p_sub: Sequence[VerificationPrediction]
    ) -> float:
        macro, _, _, _ = compute_per_class_and_confusion(s_sub, p_sub)
        return macro

    return BootstrapConfidenceIntervals(
        n_bootstrap=n_bootstrap,
        seed=seed,
        recommendation_precision=_bootstrap_metric(
            samples,
            predictions,
            compute_recommendation_precision,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        opportunity_recall=_bootstrap_metric(
            samples,
            predictions,
            compute_opportunity_recall,
            n_bootstrap=n_bootstrap,
            seed=seed + 1,
        ),
        macro_f1=_bootstrap_metric(
            samples,
            predictions,
            _macro_f1_fn,
            n_bootstrap=n_bootstrap,
            seed=seed + 2,
        ),
    )


def _normalize_predictions(
    samples: Sequence[DatasetSample],
    raw_predictions: Sequence[VerificationPrediction | Mapping[str, Any]],
) -> tuple[list[VerificationPrediction], float]:
    """Validate structured predictions and compute `valid_structured_outputs_rate`."""
    if len(samples) != len(raw_predictions):
        msg = (
            f"Prediction count ({len(raw_predictions)}) does not match "
            f"sample count ({len(samples)})."
        )
        raise ValueError(msg)
    if not samples:
        return ([], 0.0)

    # Align by sample_id if all items are valid VerificationPrediction with matching IDs.
    normalized: list[VerificationPrediction] = []
    valid_count = 0

    for sample, raw_item in zip(samples, raw_predictions, strict=True):
        clean_sample = strip_future_events(sample)
        available_ids = {item.id for item in clean_sample.evidence}

        parsed: VerificationPrediction | None = None
        if isinstance(raw_item, VerificationPrediction):
            try:
                parsed = VerificationPrediction.model_validate(raw_item.model_dump())
            except ValidationError:
                parsed = None
        else:
            try:
                parsed = VerificationPrediction.model_validate(raw_item)
            except ValidationError:
                parsed = None

        if parsed is None:
            normalized.append(
                VerificationPrediction(
                    sample_id=sample.sample_id,
                    status=ClassificationLabel.NEEDS_INVESTIGATION,
                    recommend=False,
                    confidence=0.0,
                    abstained=True,
                    rationale="Invalid structured prediction fallback.",
                )
            )
            continue

        if parsed.sample_id != sample.sample_id:
            msg = (
                f"Prediction sample_id {parsed.sample_id!r} does not match expected "
                f"sample_id {sample.sample_id!r}."
            )
            raise ValueError(msg)

        if set(parsed.evidence_ids).issubset(available_ids):
            valid_count += 1
        normalized.append(parsed)

    return (normalized, _safe_div(valid_count, len(samples)))


def evaluate_predictions(
    samples: Sequence[DatasetSample],
    predictions: Sequence[VerificationPrediction | Mapping[str, Any]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EvaluationMetrics:
    """Compute the full Phase 1 deterministic evaluation metric suite."""
    for sample in samples:
        if sample.target.status is None or sample.target.recommend is None:
            msg = (
                f"Cannot evaluate unlabelled sample {sample.sample_id!r}: "
                "target.status and target.recommend must both be populated."
            )
            raise ValueError(msg)

    preds, valid_structured_rate = _normalize_predictions(samples, predictions)
    n = len(samples)

    rec_precision = compute_recommendation_precision(samples, preds)
    opp_recall = compute_opportunity_recall(samples, preds)
    claim_f1 = compute_label_f1(samples, preds, ClassificationLabel.CLAIMED)
    pr_f1 = compute_label_f1(samples, preds, ClassificationLabel.EXISTING_FIX_PR)
    evidence_metrics = compute_evidence_correctness(samples, preds)
    macro_f1, macro_f1_present, per_class, confusion = compute_per_class_and_confusion(
        samples, preds
    )
    p_at_5 = compute_precision_at_k(samples, preds, 5)
    p_at_10 = compute_precision_at_k(samples, preds, 10)
    pr_retrieval = compute_pr_retrieval_recall_at_k(samples, preds)
    false_actionable_rate = compute_false_actionable_recommendation_rate(samples, preds)
    abstention_rate, coverage, selective_precision = compute_abstention_metrics(samples, preds)
    attribution = compute_retrieval_vs_classification_failures(samples, preds)
    cis = compute_bootstrap_confidence_intervals(samples, preds, n_bootstrap=n_bootstrap, seed=seed)

    return EvaluationMetrics(
        sample_count=n,
        recommendation_precision=rec_precision,
        opportunity_recall=opp_recall,
        claim_detection_f1=claim_f1,
        competing_pr_detection_f1=pr_f1,
        evidence_correctness=evidence_metrics,
        valid_structured_outputs_rate=valid_structured_rate,
        macro_f1=macro_f1,
        macro_f1_present=macro_f1_present,
        per_class=per_class,
        confusion_matrix=confusion,
        precision_at_5=p_at_5,
        precision_at_10=p_at_10,
        pr_retrieval_recall_at_k=pr_retrieval,
        false_actionable_recommendation_rate=false_actionable_rate,
        abstention_rate=abstention_rate,
        coverage=coverage,
        selective_recommendation_precision=selective_precision,
        retrieval_vs_classification_failures=attribution,
        bootstrap_confidence_intervals=cis,
    )
