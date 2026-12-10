"""Unit tests for future-event stripping, leakage-free splitting, and verification."""

from __future__ import annotations

import pytest

from evaluation.splits import (
    SplitAssignment,
    build_leakage_free_splits,
    strip_future_events,
    verify_no_leakage,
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


def _make_sample(
    *,
    repo_full_name: str = "acme/demo",
    repo_family: str = "acme",
    issue_number: int = 1,
    observed_at: str = "2026-01-10T00:00:00Z",
    evidence: list[EvidenceItem] | None = None,
    related_prs: list[PullRequestRef] | None = None,
    target_evidence_ids: list[str] | None = None,
) -> DatasetSample:
    ev = (
        evidence
        if evidence is not None
        else [
            EvidenceItem(
                id="repo_metadata",
                kind="repo_metadata",
                source_ref=f"https://api.github.com/repos/{repo_full_name}",
                created_at="2026-01-01T00:00:00Z",
                text=f"repo={repo_full_name} | issue=#{issue_number} | state=open",
            ),
            EvidenceItem(
                id="issue_body",
                kind="issue_body",
                source_ref=f"https://github.com/{repo_full_name}/issues/{issue_number}",
                author="alice",
                created_at="2026-01-01T00:00:00Z",
                text="Detailed reproducible issue description with clear steps.",
            ),
        ]
    )
    return DatasetSample(
        sample_id=f"{repo_full_name}#{issue_number}",
        repo_full_name=repo_full_name,
        repo_family=repo_family,
        issue_number=issue_number,
        issue_id=1000 + issue_number,
        issue_title=f"Issue #{issue_number}",
        issue_body="Detailed reproducible issue description with clear steps.",
        issue_state="open",
        author_login="alice",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        observed_at=observed_at,
        html_url=f"https://github.com/{repo_full_name}/issues/{issue_number}",
        evidence=ev,
        related_prs=related_prs or [],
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
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            evidence_ids=(
                target_evidence_ids if target_evidence_ids is not None else ["repo_metadata"]
            ),
        ),
        provenance=AnnotationProvenance(
            review_status="human_verified",
            annotator="tester",
            annotated_at="2026-01-11T00:00:00Z",
        ),
    )


def test_strip_future_events_filters_future_evidence_and_prs_without_mutation() -> None:
    """Future comments, timeline events, PRs, and merged_at > observed_at are stripped."""
    sample = _make_sample(
        observed_at="2026-01-10T00:00:00Z",
        evidence=[
            EvidenceItem(
                id="repo_metadata",
                kind="repo_metadata",
                source_ref="https://api.github.com/repos/acme/demo",
                created_at="2026-01-01T00:00:00Z",
                text="repo=acme/demo",
            ),
            EvidenceItem(
                id="comment_past",
                kind="comment",
                source_ref="https://github.com/acme/demo/issues/1#issuecomment-1",
                created_at="2026-01-09T23:59:59Z",
                text="Past comment.",
            ),
            EvidenceItem(
                id="comment_future",
                kind="comment",
                source_ref="https://github.com/acme/demo/issues/1#issuecomment-2",
                created_at="2026-01-10T00:00:01Z",
                text="Future claim comment.",
            ),
            EvidenceItem(
                id="pr_10",
                kind="pull_request",
                source_ref="https://github.com/acme/demo/pull/10",
                created_at="2026-01-08T00:00:00Z",
                text="PR #10 merged later",
                metadata={"pr_number": 10, "repo_full_name": "acme/demo"},
            ),
            EvidenceItem(
                id="pr_11",
                kind="pull_request",
                source_ref="https://github.com/acme/demo/pull/11",
                created_at="2026-01-12T00:00:00Z",
                text="PR #11 created in future",
                metadata={"pr_number": 11, "repo_full_name": "acme/demo"},
            ),
        ],
        related_prs=[
            PullRequestRef(
                number=10,
                repo_full_name="acme/demo",
                title="Fix merged after observed_at",
                state="closed",
                merged=True,
                created_at="2026-01-08T00:00:00Z",
                merged_at="2026-01-11T00:00:00Z",
                html_url="https://github.com/acme/demo/pull/10",
            ),
            PullRequestRef(
                number=11,
                repo_full_name="acme/demo",
                title="Future PR",
                state="open",
                created_at="2026-01-12T00:00:00Z",
                html_url="https://github.com/acme/demo/pull/11",
            ),
            PullRequestRef(
                number=9,
                repo_full_name="acme/demo",
                title="Valid in-window PR",
                state="open",
                created_at="2026-01-05T00:00:00Z",
                html_url="https://github.com/acme/demo/pull/9",
            ),
        ],
        target_evidence_ids=["repo_metadata", "comment_future", "pr_10"],
    )

    cleaned = strip_future_events(sample)

    assert [item.id for item in cleaned.evidence] == ["repo_metadata", "comment_past"]
    assert [pr.number for pr in cleaned.related_prs] == [9]
    assert cleaned.target.evidence_ids == []
    assert cleaned.target.status is None
    # Input sample remains unmodified.
    assert len(sample.evidence) == 5
    assert len(sample.related_prs) == 3
    assert "comment_future" in sample.target.evidence_ids


def test_build_leakage_free_splits_groups_repo_families_and_shared_prs() -> None:
    """Samples sharing repo_family OR shared PRs across families never span splits."""
    shared_pr = PullRequestRef(
        number=99,
        repo_full_name="upstream/core",
        title="Cross-repo fix",
        state="open",
        created_at="2026-01-02T00:00:00Z",
        html_url="https://github.com/upstream/core/pull/99",
    )

    samples = [
        # Family alpha (oldest) - two repos under same family
        _make_sample(
            repo_full_name="alpha/one",
            repo_family="alpha",
            issue_number=1,
            observed_at="2026-01-02T00:00:00Z",
        ),
        _make_sample(
            repo_full_name="alpha/two",
            repo_family="alpha",
            issue_number=2,
            observed_at="2026-01-03T00:00:00Z",
        ),
        # Family beta and family gamma bridged by shared_pr!
        _make_sample(
            repo_full_name="beta/lib",
            repo_family="beta",
            issue_number=1,
            observed_at="2026-01-04T00:00:00Z",
            related_prs=[shared_pr],
        ),
        _make_sample(
            repo_full_name="gamma/fork",
            repo_family="gamma",
            issue_number=1,
            observed_at="2026-01-05T00:00:00Z",
            related_prs=[shared_pr],
        ),
        # Newer independent families for val and test
        _make_sample(
            repo_full_name="delta/app",
            repo_family="delta",
            issue_number=1,
            observed_at="2026-01-08T00:00:00Z",
        ),
        _make_sample(
            repo_full_name="epsilon/cli",
            repo_family="epsilon",
            issue_number=1,
            observed_at="2026-01-12T00:00:00Z",
        ),
    ]

    splits = build_leakage_free_splits(samples, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    report = verify_no_leakage(splits)
    assert report.passed, report.errors
    assert len(splits.train) + len(splits.val) + len(splits.test) == len(samples)

    # Bridged beta/lib#1 and gamma/fork#1 must share the same group & split.
    assert splits.group_ids["beta/lib#1"] == splits.group_ids["gamma/fork#1"]
    assert splits.group_ids["alpha/one#1"] == splits.group_ids["alpha/two#2"]

    train_ids = {s.sample_id for s in splits.train}
    val_ids = {s.sample_id for s in splits.val}
    test_ids = {s.sample_id for s in splits.test}
    assert ("beta/lib#1" in train_ids) == ("gamma/fork#1" in train_ids)
    assert ("beta/lib#1" in val_ids) == ("gamma/fork#1" in val_ids)
    assert ("beta/lib#1" in test_ids) == ("gamma/fork#1" in test_ids)
    # Newest family epsilon goes to test.
    assert "epsilon/cli#1" in test_ids


def test_verify_no_leakage_catches_intentional_leakage() -> None:
    """`verify_no_leakage` catches sample_id, repo_family, PR, and cross-ref leakage."""
    s1 = _make_sample(repo_full_name="org1/a", repo_family="org1", issue_number=1)
    s2 = _make_sample(repo_full_name="org1/b", repo_family="org1", issue_number=2)
    bad_family = SplitAssignment(train=[s1], val=[s2], test=[])
    fam_report = verify_no_leakage(bad_family)
    assert not fam_report.passed
    assert "org1" in fam_report.overlapping_repo_families
    with pytest.raises(AssertionError, match="repo_family"):
        verify_no_leakage(bad_family, raise_on_error=True)

    # Intentional duplicate sample_id across splits.
    bad_id = SplitAssignment(train=[s1], val=[], test=[s1.model_copy(deep=True)])
    id_report = verify_no_leakage(bad_id)
    assert not id_report.passed
    assert "org1/a#1" in id_report.overlapping_sample_ids

    # Intentional shared PR across different repo_families.
    pr_ref = PullRequestRef(
        number=42,
        repo_full_name="shared/repo",
        title="Fix",
        state="open",
        html_url="https://github.com/shared/repo/pull/42",
    )
    p1 = _make_sample(
        repo_full_name="fam1/x", repo_family="fam1", issue_number=1, related_prs=[pr_ref]
    )
    p2 = _make_sample(
        repo_full_name="fam2/y", repo_family="fam2", issue_number=2, related_prs=[pr_ref]
    )
    bad_pr = SplitAssignment(train=[p1], val=[p2], test=[])
    pr_report = verify_no_leakage(bad_pr)
    assert not pr_report.passed
    assert "shared/repo#42" in pr_report.overlapping_prs


@pytest.mark.parametrize("observed_at", ["", "not-a-date", "2026-01-10", "2026-01-10T00:00:00"])
def test_split_rejects_ambiguous_observation_time(observed_at: str) -> None:
    sample = _make_sample(observed_at=observed_at)
    with pytest.raises(ValueError, match="observation"):
        build_leakage_free_splits([sample])


def test_temporal_filter_excludes_edited_comment_and_invalidates_target() -> None:
    sample = _make_sample()
    sample.evidence.append(
        EvidenceItem(
            id="edit",
            kind="comment",
            source_ref="https://github.com/acme/demo/issues/1#issuecomment-1",
            text="Edited comment",
            created_at="2026-01-02T00:00:00Z",
            metadata={"updated_at": "2026-02-02T00:00:00Z"},
        )
    )
    sample.target.evidence_ids.append("edit")
    cleaned = strip_future_events(sample)
    assert "edit" not in {item.id for item in cleaned.evidence}
    assert cleaned.target.status is None
    assert cleaned.target.recommend is None


def test_group_intervals_cannot_straddle_chronological_splits() -> None:
    early = _make_sample(repo_full_name="a/one", observed_at="2026-01-02T00:00:00Z")
    middle = _make_sample(
        repo_full_name="b/one", repo_family="b", observed_at="2026-01-05T00:00:00Z"
    )
    late = _make_sample(repo_full_name="a/two", observed_at="2026-01-07T00:00:00Z")

    overlapping = SplitAssignment(train=[middle], val=[early, late])
    assert not verify_no_leakage(overlapping).passed
    grouped = build_leakage_free_splits([early, middle, late])
    assert [sample.sample_id for sample in grouped.train] == [
        early.sample_id,
        middle.sample_id,
        late.sample_id,
    ]
    assert not grouped.val
    assert grouped.temporal_partition_warning


@pytest.mark.parametrize(
    "changes",
    [
        {"updated_at": "2026-02-01T00:00:00Z"},
        {"closed_at": "2026-02-01T00:00:00Z", "issue_state": "closed"},
        {"updated_at": ""},
    ],
)
def test_unreliable_issue_state_is_refused(changes: dict[str, str]) -> None:
    sample = _make_sample().model_copy(update=changes)
    with pytest.raises(ValueError, match="Issue"):
        strip_future_events(sample)


@pytest.mark.parametrize(
    "changes",
    [
        {"updated_at": "2026-02-01T00:00:00Z"},
        {"closed_at": "bad-date"},
        {"merged": True},
        {"captured_at": "2026-02-01T00:00:00Z"},
    ],
)
def test_unreliable_pr_state_removes_cross_repo_pr_evidence(changes: dict[str, object]) -> None:
    related_pr = PullRequestRef(
        number=9,
        repo_full_name="related/repo",
        title="Issue fix",
        state="open",
        created_at="2026-01-03T00:00:00Z",
        html_url="https://github.com/related/repo/pull/9",
    ).model_copy(update=changes)
    sample = _make_sample(
        related_prs=[related_pr],
        target_evidence_ids=["timeline"],
        evidence=[
            EvidenceItem(
                id="timeline",
                kind="timeline_event",
                source_ref="https://api.github.com/repos/acme/demo/issues/1/timeline",
                created_at="2026-01-03T00:00:00Z",
                text="Linked pull request",
                metadata={
                    "source_type": "pull_request",
                    "source_repo": "related/repo",
                    "source_number": 9,
                },
            )
        ],
    )
    clean = strip_future_events(sample)
    assert not clean.related_prs
    assert not clean.evidence
    assert clean.target.status is None


def test_out_of_window_policy_does_not_leak_restrictions() -> None:
    sample = _make_sample()
    sample.contribution_policy = ContributionPolicy(
        has_contributing_file=True,
        summary="New policy",
        restrictions_detected=["maintainer_only"],
        captured_at="2026-02-02T00:00:00Z",
    )
    clean = strip_future_events(sample)
    assert not clean.contribution_policy.restrictions_detected
    assert not clean.completeness.contributing_checked
    assert clean.target.status is None
