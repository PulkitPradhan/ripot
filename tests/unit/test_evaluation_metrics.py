"""Unit tests for evaluation metrics, bootstrap CIs, attribution, and resource hooks."""

from __future__ import annotations

import pytest

from evaluation.metrics.classification import evaluate_predictions
from evaluation.metrics.hooks import measure_inference_resources
from ripot.datasets.schema import (
    AnnotationProvenance,
    ClassificationLabel,
    CompletenessIndicators,
    ContributionPolicy,
    DatasetSample,
    DatasetTarget,
    EvidenceItem,
    PullRequestRef,
)
from ripot.verification.models import VerificationPrediction


def _make_sample(
    idx: int,
    *,
    status: ClassificationLabel,
    recommend: bool,
    gt_evidence_ids: list[str] | None = None,
    related_prs: list[PullRequestRef] | None = None,
    timeline_available: bool = True,
    missing_evidence: list[str] | None = None,
) -> DatasetSample:
    evidence = [
        EvidenceItem(
            id="repo_metadata",
            kind="repo_metadata",
            source_ref="https://api.github.com/repos/acme/demo",
            created_at="2026-01-02T00:00:00Z",
            text=f"repo=acme/demo | issue=#{idx}",
        ),
        EvidenceItem(
            id="issue_body",
            kind="issue_body",
            source_ref=f"https://github.com/acme/demo/issues/{idx}",
            created_at="2026-01-02T00:00:00Z",
            text="Detailed reproduction steps.",
        ),
        EvidenceItem(
            id="comment_1",
            kind="comment",
            source_ref=f"https://github.com/acme/demo/issues/{idx}#issuecomment-1",
            created_at="2026-01-02T00:00:00Z",
            text="I am working on this.",
        ),
    ]
    for pr in related_prs or []:
        evidence.append(
            EvidenceItem(
                id=f"pr_{pr.number}",
                kind="pull_request",
                source_ref=pr.html_url,
                created_at="2026-01-02T00:00:00Z",
                text=f"PR #{pr.number}: {pr.title}",
                metadata={"pr_number": pr.number, "repo_full_name": pr.repo_full_name},
            )
        )
    return DatasetSample(
        sample_id=f"acme/demo#{idx}",
        repo_full_name="acme/demo",
        repo_family="acme",
        issue_number=idx,
        issue_id=5000 + idx,
        issue_title=f"Issue {idx}",
        issue_body="Detailed reproduction steps.",
        issue_state="open",
        author_login="alice",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-02T00:00:00Z",
        observed_at="2026-01-05T00:00:00Z",
        html_url=f"https://github.com/acme/demo/issues/{idx}",
        evidence=evidence,
        related_prs=related_prs or [],
        contribution_policy=ContributionPolicy(has_contributing_file=True),
        completeness=CompletenessIndicators(
            has_body=True,
            comments_count=1,
            timeline_available=timeline_available,
            contributing_checked=True,
            pr_cross_refs_checked=True,
            missing_evidence=missing_evidence or [],
            completeness_score=1.0 if timeline_available else 0.7,
        ),
        target=DatasetTarget(
            status=status,
            recommend=recommend,
            evidence_ids=gt_evidence_ids if gt_evidence_ids is not None else ["repo_metadata"],
        ),
        provenance=AnnotationProvenance(
            review_status="human_verified",
            annotator="tester",
            annotated_at="2026-01-06T00:00:00Z",
        ),
    )


def _pr(num: int) -> PullRequestRef:
    return PullRequestRef(
        number=num,
        repo_full_name="acme/demo",
        title=f"Fix #{num}",
        created_at="2026-01-02T00:00:00Z",
        state="open",
        html_url=f"https://github.com/acme/demo/pull/{num}",
    )


def test_evaluate_predictions_all_metrics_and_attribution() -> None:
    """Verify exact precision/recall/F1, P@K, PR Recall@K, abstention, and attribution."""
    samples = [
        # 1. GT ACTIONABLE -> TP recommend, exact evidence
        _make_sample(
            1,
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            gt_evidence_ids=["repo_metadata", "issue_body"],
        ),
        # 2. GT ACTIONABLE -> FN (abstained as NEEDS_INVESTIGATION)
        _make_sample(
            2,
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            gt_evidence_ids=["repo_metadata"],
            timeline_available=True,
        ),
        # 3. GT CLAIMED -> TP CLAIMED
        _make_sample(
            3,
            status=ClassificationLabel.CLAIMED,
            recommend=False,
            gt_evidence_ids=["comment_1"],
        ),
        # 4. GT EXISTING_FIX_PR -> TP EXISTING_FIX_PR, PR 10 retrieved at rank 1
        _make_sample(
            4,
            status=ClassificationLabel.EXISTING_FIX_PR,
            recommend=False,
            gt_evidence_ids=["pr_10"],
            related_prs=[_pr(10)],
        ),
        # 5. GT EXISTING_FIX_PR -> Misclassified as ACTIONABLE (FP) and missed PR 20 -> retrieval
        _make_sample(
            5,
            status=ClassificationLabel.EXISTING_FIX_PR,
            recommend=False,
            gt_evidence_ids=["pr_20"],
            related_prs=[_pr(20)],
        ),
        # 6. GT ALREADY_FIXED -> Misclassified as NOT_ACTIONABLE -> classification failure
        _make_sample(
            6,
            status=ClassificationLabel.ALREADY_FIXED,
            recommend=False,
            gt_evidence_ids=["repo_metadata"],
        ),
    ]

    preds = [
        VerificationPrediction(
            sample_id="acme/demo#1",
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            confidence=0.95,
            evidence_ids=["repo_metadata", "issue_body"],
            retrieved_pr_numbers=[],
            abstained=False,
            rationale="tp actionable",
        ),
        VerificationPrediction(
            sample_id="acme/demo#2",
            status=ClassificationLabel.NEEDS_INVESTIGATION,
            recommend=False,
            confidence=0.40,
            evidence_ids=["repo_metadata"],
            retrieved_pr_numbers=[],
            abstained=True,
            rationale="abstained",
        ),
        VerificationPrediction(
            sample_id="acme/demo#3",
            status=ClassificationLabel.CLAIMED,
            recommend=False,
            confidence=0.80,
            evidence_ids=["comment_1"],
            retrieved_pr_numbers=[],
            abstained=False,
            rationale="tp claimed",
        ),
        VerificationPrediction(
            sample_id="acme/demo#4",
            status=ClassificationLabel.EXISTING_FIX_PR,
            recommend=False,
            confidence=0.90,
            evidence_ids=["pr_10"],
            retrieved_pr_numbers=[10],
            abstained=False,
            rationale="tp existing pr",
        ),
        VerificationPrediction(
            sample_id="acme/demo#5",
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            confidence=0.70,
            evidence_ids=["repo_metadata"],
            retrieved_pr_numbers=[99, 98, 97],
            abstained=False,
            rationale="missed pr -> false recommend",
        ),
        VerificationPrediction(
            sample_id="acme/demo#6",
            status=ClassificationLabel.NOT_ACTIONABLE,
            recommend=False,
            confidence=0.85,
            evidence_ids=["repo_metadata"],
            retrieved_pr_numbers=[],
            abstained=False,
            rationale="pure classification error",
        ),
    ]

    m = evaluate_predictions(samples, preds, n_bootstrap=50, seed=42)

    assert m.sample_count == 6
    # Recommended on #1 (TP) and #5 (FP) -> 1 / 2 = 0.5
    assert m.recommendation_precision == pytest.approx(0.5)
    # GT actionable = #1 and #2; recommended TP = #1 -> 1 / 2 = 0.5
    assert m.opportunity_recall == pytest.approx(0.5)
    # CLAIMED: 1 TP (#3), 0 FP, 0 FN -> F1 = 1.0
    assert m.claim_detection_f1 == pytest.approx(1.0)
    # EXISTING_FIX_PR: 1 TP (#4), 0 FP, 1 FN (#5) -> P=1.0, R=0.5, F1=2/3
    assert m.competing_pr_detection_f1 == pytest.approx(2.0 / 3.0, abs=1e-5)
    # Non-actionable GT: #3, #4, #5, #6 (4 samples); FP recommend: #5 (1) -> 1/4 = 0.25
    assert m.false_actionable_recommendation_rate == pytest.approx(0.25)
    # Abstention: 1/6, Coverage: 5/6, Selective rec precision: 1/2 = 0.5
    assert m.abstention_rate == pytest.approx(1.0 / 6.0, abs=1e-5)
    assert m.coverage == pytest.approx(5.0 / 6.0, abs=1e-5)
    assert m.selective_recommendation_precision == pytest.approx(0.5)
    # Evidence valid IDs: all 6 valid -> 1.0
    assert m.valid_structured_outputs_rate == pytest.approx(1.0)
    assert m.evidence_correctness.valid_id_compliance_rate == pytest.approx(1.0)
    # Exact subset containment: 5 out of 6 (#5 missed pr_20)
    assert m.evidence_correctness.exact_subset_containment_rate == pytest.approx(
        5.0 / 6.0, abs=1e-5
    )
    # PR retrieval: #4 hit (1.0), #5 miss (0.0) -> mean 0.5
    assert m.pr_retrieval_recall_at_k.evaluated_samples_with_prs == 2
    assert m.pr_retrieval_recall_at_k.recall_at_1 == pytest.approx(0.5)
    assert m.pr_retrieval_recall_at_k.recall_at_3 == pytest.approx(0.5)
    assert m.pr_retrieval_recall_at_k.recall_at_5 == pytest.approx(0.5)
    # Ranking top 5: #1 (rec 0.95, GT True), #5 (rec 0.70, GT False), then non-rec -> 1/5 = 0.2
    assert m.precision_at_5 == pytest.approx(0.2)
    # Error attribution: 3 errors (#2, #5, #6):
    # #2 (NEEDS_INVESTIGATION instead of ACTIONABLE, all GT evidence present) -> classification
    # #5 (missed pr_20) -> retrieval
    # #6 (NOT_ACTIONABLE instead of ALREADY_FIXED, GT evidence present) -> classification
    assert m.retrieval_vs_classification_failures.total_errors == 3
    assert m.retrieval_vs_classification_failures.retrieval_failures == 1
    assert m.retrieval_vs_classification_failures.classification_failures == 2
    # Confusion matrix covers all 7 labels
    assert len(m.confusion_matrix) == 7
    assert m.confusion_matrix["ALREADY_FIXED"]["NOT_ACTIONABLE"] == 1
    # Bootstrap CIs are deterministic & bracketed in [0, 1]
    ci_again = evaluate_predictions(samples, preds, n_bootstrap=50, seed=42)
    assert m.bootstrap_confidence_intervals == ci_again.bootstrap_confidence_intervals
    assert (
        m.bootstrap_confidence_intervals.recommendation_precision.lower_95
        <= m.recommendation_precision
        <= m.bootstrap_confidence_intervals.recommendation_precision.upper_95
    )


def test_valid_structured_outputs_rate_flags_invalid_dicts_and_hallucinated_ids() -> None:
    """Malformed dict outputs and nonexistent evidence IDs reduce structured validity rate."""
    s1 = _make_sample(1, status=ClassificationLabel.ACTIONABLE, recommend=True)
    s2 = _make_sample(2, status=ClassificationLabel.ACTIONABLE, recommend=True)
    s3 = _make_sample(3, status=ClassificationLabel.ACTIONABLE, recommend=True)

    raw_preds: list[VerificationPrediction | dict[str, object]] = [
        # Valid
        VerificationPrediction(
            sample_id="acme/demo#1",
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            confidence=0.9,
            evidence_ids=["repo_metadata"],
            rationale="ok",
        ),
        # Hallucinated evidence ID
        VerificationPrediction(
            sample_id="acme/demo#2",
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            confidence=0.9,
            evidence_ids=["nonexistent_comment"],
            rationale="bad eid",
        ),
        # Invalid schema dict (extra unknown field)
        {
            "sample_id": "acme/demo#3",
            "status": "ACTIONABLE",
            "recommend": True,
            "confidence": 0.8,
            "unexpected_field": True,
        },
    ]

    m = evaluate_predictions([s1, s2, s3], raw_preds, n_bootstrap=10, seed=42)
    assert m.valid_structured_outputs_rate == pytest.approx(1.0 / 3.0, abs=1e-5)


def test_measure_inference_resources_cpu_safe() -> None:
    """Resource hook records latency, RAM, and cleanly returns `peak_vram_mb=None` on CPU."""
    items = [1, 2, 3, 4]
    outputs, resources = measure_inference_resources(lambda x: x * 2, items=items)
    assert outputs == [2, 4, 6, 8]
    assert resources.sample_count == 4
    assert resources.total_wall_seconds >= 0.0
    assert resources.mean_ms >= 0.0
    assert resources.p50_ms >= 0.0
    assert resources.p95_ms >= resources.p50_ms
    assert resources.samples_per_sec >= 0.0
    assert resources.tracemalloc_peak_mb >= 0.0
    assert resources.peak_vram_mb is None

    batch_out, batch_res = measure_inference_resources(lambda: [10, 20, 30])
    assert batch_out == [10, 20, 30]
    assert batch_res.sample_count == 3
    assert batch_res.peak_vram_mb is None
