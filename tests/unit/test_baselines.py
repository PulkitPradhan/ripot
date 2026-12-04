"""Unit tests for DeterministicRuleClassifier, ClassicalMLBaseline, and experiment registry."""

from __future__ import annotations

import pytest

from evaluation.baselines.classical_ml import ClassicalMLBaseline
from evaluation.configs import (
    EXPERIMENT_REGISTRY,
    SOLE_GENERATIVE_MODEL,
    ExperimentGatedError,
    ensure_experiment_executable,
)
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
from ripot.verification.rules import DeterministicRuleClassifier


def _sample_fixture(
    idx: int,
    *,
    issue_state: str = "open",
    state_reason: str | None = None,
    issue_body: str = "Reproducible bug with clear steps and expected behavior.",
    assignees: list[str] | None = None,
    labels: list[str] | None = None,
    restrictions: list[str] | None = None,
    related_prs: list[PullRequestRef] | None = None,
    extra_evidence: list[EvidenceItem] | None = None,
    timeline_available: bool = True,
    completeness_score: float = 1.0,
    target_status: ClassificationLabel | None = ClassificationLabel.ACTIONABLE,
    target_recommend: bool | None = True,
    review_status: str = "human_verified",
) -> DatasetSample:
    evidence: list[EvidenceItem] = [
        EvidenceItem(
            id="repo_metadata",
            kind="repo_metadata",
            source_ref="https://api.github.com/repos/acme/demo",
            created_at="2026-01-01T00:00:00Z",
            text=f"repo=acme/demo | issue=#{idx} | state={issue_state}",
        ),
    ]
    if issue_body.strip():
        evidence.append(
            EvidenceItem(
                id="issue_body",
                kind="issue_body",
                source_ref=f"https://github.com/acme/demo/issues/{idx}",
                created_at="2026-01-01T00:00:00Z",
                text=issue_body,
            )
        )
    if restrictions is not None:
        evidence.append(
            EvidenceItem(
                id="contributing",
                kind="contributing_policy",
                source_ref="https://github.com/acme/demo/blob/main/CONTRIBUTING.md",
                created_at="2026-01-01T00:00:00Z",
                text="Policy details",
            )
        )
    for pr in related_prs or []:
        evidence.append(
            EvidenceItem(
                id=f"pr_{pr.number}",
                kind="pull_request",
                source_ref=pr.html_url,
                created_at=pr.created_at or "2026-01-03T00:00:00Z",
                text=f"PR #{pr.number}: {pr.title}",
                metadata={"pr_number": pr.number, "repo_full_name": pr.repo_full_name},
            )
        )
    if extra_evidence:
        evidence.extend(extra_evidence)

    return DatasetSample(
        sample_id=f"acme/demo#{idx}",
        repo_full_name="acme/demo",
        repo_family="acme",
        issue_number=idx,
        issue_id=2000 + idx,
        issue_title=f"Issue #{idx}",
        issue_body=issue_body,
        issue_state=issue_state,
        state_reason=state_reason,
        author_login="alice",
        assignees=assignees or [],
        labels=labels or [],
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-04T00:00:00Z",
        observed_at="2026-01-05T00:00:00Z",
        html_url=f"https://github.com/acme/demo/issues/{idx}",
        evidence=evidence,
        related_prs=related_prs or [],
        contribution_policy=ContributionPolicy(
            has_contributing_file=restrictions is not None,
            restrictions_detected=restrictions or [],
        ),
        completeness=CompletenessIndicators(
            has_body=bool(issue_body.strip()),
            comments_count=0,
            timeline_available=timeline_available,
            contributing_checked=True,
            pr_cross_refs_checked=True,
            missing_evidence=[] if timeline_available else ["timeline:error"],
            completeness_score=completeness_score,
        ),
        target=DatasetTarget(
            status=target_status,
            recommend=target_recommend,
            evidence_ids=["repo_metadata"],
        ),
        provenance=AnnotationProvenance(
            review_status=review_status,  # type: ignore[arg-type]
            annotator="tester" if review_status == "human_verified" else None,
            annotated_at="2026-01-06T00:00:00Z" if review_status == "human_verified" else None,
        ),
    )


def test_deterministic_rule_classifier_covers_all_seven_labels() -> None:
    """DeterministicRuleClassifier handles all 7 classification labels and abstention."""
    clf = DeterministicRuleClassifier()

    # 1. ALREADY_FIXED
    fixed = _sample_fixture(
        1,
        issue_state="closed",
        state_reason="completed",
        related_prs=[
            PullRequestRef(
                number=11,
                repo_full_name="acme/demo",
                title="Fix bug",
                state="closed",
                merged=True,
                created_at="2026-01-02T00:00:00Z",
                merged_at="2026-01-03T00:00:00Z",
                html_url="https://github.com/acme/demo/pull/11",
            )
        ],
    )
    p_fixed = clf.evaluate_sample(fixed)
    assert p_fixed.status == ClassificationLabel.ALREADY_FIXED
    assert not p_fixed.recommend
    assert not p_fixed.abstained
    assert 11 in p_fixed.retrieved_pr_numbers
    assert "pr_11" in p_fixed.evidence_ids

    # 2. CONTRIBUTION_RESTRICTED
    restricted = _sample_fixture(2, restrictions=["closed_to_external_prs"])
    p_restricted = clf.evaluate_sample(restricted)
    assert p_restricted.status == ClassificationLabel.CONTRIBUTION_RESTRICTED
    assert not p_restricted.recommend
    assert "contributing" in p_restricted.evidence_ids

    # 3. NOT_ACTIONABLE
    not_act = _sample_fixture(
        3, issue_state="closed", state_reason="not_planned", labels=["wontfix"]
    )
    p_not_act = clf.evaluate_sample(not_act)
    assert p_not_act.status == ClassificationLabel.NOT_ACTIONABLE
    assert not p_not_act.recommend

    # 4. EXISTING_FIX_PR (draft PR)
    draft_pr = _sample_fixture(
        4,
        related_prs=[
            PullRequestRef(
                number=14,
                repo_full_name="acme/demo",
                title="WIP fix",
                state="open",
                draft=True,
                created_at="2026-01-03T00:00:00Z",
                html_url="https://github.com/acme/demo/pull/14",
            )
        ],
    )
    p_pr = clf.evaluate_sample(draft_pr)
    assert p_pr.status == ClassificationLabel.EXISTING_FIX_PR
    assert not p_pr.recommend
    assert p_pr.retrieved_pr_numbers == [14]
    assert "pr_14" in p_pr.evidence_ids

    # 5. CLAIMED
    claimed = _sample_fixture(
        5,
        extra_evidence=[
            EvidenceItem(
                id="comment_1",
                kind="comment",
                source_ref="https://github.com/acme/demo/issues/5#issuecomment-1",
                created_at="2026-01-03T00:00:00Z",
                text="I'll fix this over the weekend!",
            )
        ],
    )
    p_claimed = clf.evaluate_sample(claimed)
    assert p_claimed.status == ClassificationLabel.CLAIMED
    assert not p_claimed.recommend
    assert "comment_1" in p_claimed.evidence_ids

    # 6a. NEEDS_INVESTIGATION (missing timeline)
    missing = _sample_fixture(6, timeline_available=False, completeness_score=0.7)
    p_missing = clf.evaluate_sample(missing)
    assert p_missing.status == ClassificationLabel.NEEDS_INVESTIGATION
    assert p_missing.abstained is True
    assert p_missing.recommend is False

    # 6b. NEEDS_INVESTIGATION (conflicting assignee + abandonment comment)
    conflicting = _sample_fixture(
        7,
        assignees=["bob"],
        extra_evidence=[
            EvidenceItem(
                id="comment_abandon",
                kind="comment",
                source_ref="https://github.com/acme/demo/issues/7#issuecomment-2",
                created_at="2026-01-04T00:00:00Z",
                text="Sorry, I am stepping back and anyone else can take this.",
            )
        ],
    )
    p_conflict = clf.evaluate_sample(conflicting)
    assert p_conflict.status == ClassificationLabel.NEEDS_INVESTIGATION
    assert p_conflict.abstained is True
    assert p_conflict.recommend is False

    # 7. ACTIONABLE
    actionable = _sample_fixture(8)
    p_act = clf.evaluate_sample(actionable)
    assert p_act.status == ClassificationLabel.ACTIONABLE
    assert p_act.recommend is True
    assert p_act.abstained is False
    assert 0.5 <= p_act.confidence <= 1.0


def test_deterministic_rule_classifier_strips_future_events() -> None:
    """Future PRs and future claim comments after `observed_at` never influence predictions."""
    clf = DeterministicRuleClassifier()
    sample = _sample_fixture(
        99,
        related_prs=[
            PullRequestRef(
                number=999,
                repo_full_name="acme/demo",
                title="Future merged PR",
                state="closed",
                merged=True,
                created_at="2026-01-10T00:00:00Z",
                merged_at="2026-01-11T00:00:00Z",
                html_url="https://github.com/acme/demo/pull/999",
            )
        ],
        extra_evidence=[
            EvidenceItem(
                id="comment_future",
                kind="comment",
                source_ref="https://github.com/acme/demo/issues/99#issuecomment-1",
                created_at="2026-01-09T00:00:00Z",
                text="I'm working on this right now.",
            )
        ],
    )

    pred = clf.evaluate_sample(sample)
    assert pred.status == ClassificationLabel.NEEDS_INVESTIGATION
    assert pred.abstained
    assert not pred.recommend
    assert pred.retrieved_pr_numbers == []
    assert "pr_999" not in pred.evidence_ids
    assert "comment_future" not in pred.evidence_ids


def test_classical_ml_baseline_fit_predict_and_edge_cases() -> None:
    """ClassicalMLBaseline trains on train split only and handles edge cases cleanly."""
    train_samples = [
        _sample_fixture(
            1,
            issue_body="Crash when parsing empty config file with stack trace.",
            target_status=ClassificationLabel.ACTIONABLE,
            target_recommend=True,
        ),
        _sample_fixture(
            2,
            issue_body="Feature request: support JSON output format in CLI.",
            target_status=ClassificationLabel.ACTIONABLE,
            target_recommend=True,
        ),
        _sample_fixture(
            3,
            issue_state="closed",
            state_reason="completed",
            issue_body="Fixed in latest commit.",
            related_prs=[
                PullRequestRef(
                    number=31,
                    repo_full_name="acme/demo",
                    title="Fix parser crash",
                    state="closed",
                    merged=True,
                    created_at="2026-01-02T00:00:00Z",
                    merged_at="2026-01-03T00:00:00Z",
                    html_url="https://github.com/acme/demo/pull/31",
                )
            ],
            target_status=ClassificationLabel.ALREADY_FIXED,
            target_recommend=False,
        ),
        _sample_fixture(
            4,
            issue_state="closed",
            state_reason="completed",
            issue_body="Resolved via PR #32.",
            related_prs=[
                PullRequestRef(
                    number=32,
                    repo_full_name="acme/demo",
                    title="Resolve CLI bug",
                    state="closed",
                    merged=True,
                    created_at="2026-01-02T00:00:00Z",
                    merged_at="2026-01-03T00:00:00Z",
                    html_url="https://github.com/acme/demo/pull/32",
                )
            ],
            target_status=ClassificationLabel.ALREADY_FIXED,
            target_recommend=False,
        ),
    ]
    eval_samples = [
        _sample_fixture(10, issue_body="Bug in config loader with reproduction steps."),
        _sample_fixture(
            11,
            issue_state="closed",
            state_reason="completed",
            issue_body="Fixed via merged PR.",
            related_prs=[
                PullRequestRef(
                    number=41,
                    repo_full_name="acme/demo",
                    title="Fix config loader",
                    state="closed",
                    merged=True,
                    created_at="2026-01-02T00:00:00Z",
                    merged_at="2026-01-03T00:00:00Z",
                    html_url="https://github.com/acme/demo/pull/41",
                )
            ],
        ),
    ]

    model = ClassicalMLBaseline().fit(train_samples)
    preds = model.predict_batch(eval_samples)
    assert len(preds) == 2
    assert preds[0].status == ClassificationLabel.ACTIONABLE
    assert preds[1].status == ClassificationLabel.ALREADY_FIXED
    assert preds[1].retrieved_pr_numbers == [41]

    # Single-class train edge case works without crashing.
    single_class_model = ClassicalMLBaseline().fit([train_samples[0], train_samples[1]])
    single_preds = single_class_model.predict_batch(eval_samples)
    assert all(p.status == ClassificationLabel.ACTIONABLE for p in single_preds)

    # Unfitted predict raises RuntimeError.
    with pytest.raises(RuntimeError, match="fitted"):
        ClassicalMLBaseline().predict_batch(eval_samples)

    # Unlabelled training sample raises ValueError.
    unlabelled = _sample_fixture(
        99, target_status=None, target_recommend=None, review_status="unlabelled"
    )
    with pytest.raises(ValueError, match="unlabelled"):
        ClassicalMLBaseline().fit([unlabelled])


def test_experiment_registry_uses_sole_2b_model_and_gates_llm_runs() -> None:
    """Registry has E01-E07 with Qwen/Qwen3.5-2B as sole LLM and zero 4B references."""
    assert SOLE_GENERATIVE_MODEL == "Qwen/Qwen3.5-2B"
    assert set(EXPERIMENT_REGISTRY) == {
        "E01_rules",
        "E02_classical_ml",
        "E03_qwen35_2b_pretrained",
        "E04_hybrid_rules_pretrained_2b",
        "E05_qwen35_2b_bf16_lora",
        "E06_hybrid_rules_finetuned_2b",
        "E07_qwen35_2b_quantized",
    }

    for exp_id, cfg in EXPERIMENT_REGISTRY.items():
        serialized = cfg.model_dump_json()
        assert "4b" not in serialized.lower(), f"Forbidden 4B reference in {exp_id}"
        if cfg.model_name is not None:
            assert cfg.model_name == "Qwen/Qwen3.5-2B"
        if cfg.phase1_enabled:
            ensure_experiment_executable(cfg)
        else:
            with pytest.raises(ExperimentGatedError, match="Phase 1"):
                ensure_experiment_executable(cfg)


def test_classical_baseline_refuses_a_target_that_lost_support() -> None:
    sample = _sample_fixture(
        80,
        extra_evidence=[
            EvidenceItem(
                id="later_comment",
                kind="comment",
                source_ref="https://github.com/acme/demo/issues/80#issuecomment-9",
                created_at="2026-01-06T00:00:00Z",
                text="Observation came later.",
            )
        ],
    )
    sample.target.evidence_ids = ["later_comment"]
    with pytest.raises(ValueError, match="missing or stale target"):
        ClassicalMLBaseline().fit([sample])
