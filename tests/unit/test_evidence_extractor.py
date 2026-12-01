"""Unit tests for evidence extraction, policy detection, weak labelling, and dataset store."""

from __future__ import annotations

import json
from pathlib import Path

from ripot.datasets.builder import build_dataset_from_sqlite
from ripot.datasets.schema import ClassificationLabel
from ripot.datasets.store import (
    compute_dataset_stats,
    load_samples_jsonl,
    save_samples_jsonl,
    validate_dataset_file,
    write_manifest,
)
from ripot.evidence.extractor import (
    analyze_contribution_policy,
    extract_samples_from_store,
    weak_label_sample,
)
from ripot.github.models import (
    IssueCommentRecord,
    IssueRecord,
    PullRequestRecord,
    RepositoryRecord,
    TimelineEventRecord,
)
from ripot.storage.sqlite import SQLiteStore


def _seed_repo(
    store: SQLiteStore,
    *,
    full_name: str = "acme/widget",
    contributing_text: str | None = "Run pytest before submitting a PR.",
    is_fork: bool = False,
    parent_full_name: str | None = None,
    has_issues: bool = True,
    raw_json: str = '{"archived": false}',
) -> None:
    owner, name = full_name.split("/", 1)
    store.upsert_repository(
        RepositoryRecord(
            full_name=full_name,
            owner=owner,
            name=name,
            default_branch="main",
            stars=100,
            forks=10,
            open_issues_count=2,
            language="Python",
            license_spdx="MIT",
            is_fork=is_fork,
            parent_full_name=parent_full_name,
            has_issues=has_issues,
            contributing_text=contributing_text,
            contributing_url=f"https://github.com/{full_name}/blob/main/CONTRIBUTING.md"
            if contributing_text
            else None,
            source_url=f"https://api.github.com/repos/{full_name}",
            observed_at="2026-01-05T00:00:00Z",
            raw_json=raw_json,
            fetched_at="2026-01-05T00:00:00Z",
        )
    )


def _seed_issue(
    store: SQLiteStore,
    *,
    repo_full_name: str = "acme/widget",
    issue_number: int = 1,
    title: str = "Fix parser crash",
    body: str | None = "Detailed reproduction steps for the parser crash on empty input.",
    state: str = "open",
    state_reason: str | None = None,
    assignees: list[str] | None = None,
    labels: list[str] | None = None,
    comments_count: int = 0,
    timeline_status: str = "ok",
) -> None:
    status_typed = (
        timeline_status
        if timeline_status in {"pending", "ok", "missing", "forbidden", "error"}
        else "pending"
    )
    store.upsert_issue(
        IssueRecord(
            repo_full_name=repo_full_name,
            issue_number=issue_number,
            issue_id=1000 + issue_number,
            title=title,
            body=body,
            state=state,
            state_reason=state_reason,
            author_login="reporter",
            assignees=assignees or [],
            labels=labels or [],
            comments_count=comments_count,
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-02T00:00:00Z",
            html_url=f"https://github.com/{repo_full_name}/issues/{issue_number}",
            source_url=f"https://api.github.com/repos/{repo_full_name}/issues",
            observed_at="2026-01-05T00:00:00Z",
            timeline_status=status_typed,  # type: ignore[arg-type]
            raw_json=f'{{"number": {issue_number}}}',
            fetched_at="2026-01-05T00:00:00Z",
        )
    )


def test_extract_sample_ids_completeness_and_repo_family(tmp_path: Path) -> None:
    """Extractor produces deterministic IDs, fork-aware `repo_family`, and completeness scores."""
    db_path = tmp_path / "extract.sqlite3"
    with SQLiteStore(db_path) as store:
        _seed_repo(
            store,
            full_name="forker/widget",
            is_fork=True,
            parent_full_name="upstream-org/widget",
        )
        _seed_issue(store, repo_full_name="forker/widget", issue_number=7, comments_count=1)
        store.upsert_issue_comment(
            IssueCommentRecord(
                repo_full_name="forker/widget",
                comment_id=901,
                issue_number=7,
                author_login="helper",
                body="I can reproduce this.",
                created_at="2026-01-02T00:00:00Z",
                source_url="https://api.github.com/repos/forker/widget/issues/7/comments",
                observed_at="2026-01-05T00:00:00Z",
                raw_json='{"id": 901}',
                fetched_at="2026-01-05T00:00:00Z",
            )
        )
        store.upsert_timeline_event(
            TimelineEventRecord(
                repo_full_name="forker/widget",
                issue_number=7,
                event_key="id:44",
                event_type="cross-referenced",
                actor_login="dev",
                source_type="pull_request",
                source_number=12,
                source_repo="forker/widget",
                created_at="2026-01-03T00:00:00Z",
                source_url="https://api.github.com/repos/forker/widget/issues/7/timeline",
                observed_at="2026-01-05T00:00:00Z",
                raw_json='{"id": 44}',
                fetched_at="2026-01-05T00:00:00Z",
            )
        )
        store.upsert_pull_request(
            PullRequestRecord(
                repo_full_name="forker/widget",
                pr_number=12,
                pr_id=2012,
                title="Fix parser crash",
                state="open",
                draft=False,
                merged=False,
                author_login="dev",
                closing_issue_numbers=[7],
                source_url="https://api.github.com/repos/forker/widget/pulls/12",
                observed_at="2026-01-05T00:00:00Z",
                raw_json='{"number": 12}',
                fetched_at="2026-01-05T00:00:00Z",
            )
        )

        # Second issue with missing timeline and missing body
        _seed_issue(
            store,
            repo_full_name="forker/widget",
            issue_number=8,
            body=None,
            comments_count=2,
            timeline_status="missing",
        )

        samples = extract_samples_from_store(store)

    assert len(samples) == 2
    s1, s2 = samples
    assert s1.sample_id == "forker/widget#7"
    assert s1.repo_family == "upstream-org"
    assert s1.provenance.review_status == "unlabelled"
    assert s1.target.status is None
    assert [e.id for e in s1.evidence] == [
        "repo_metadata",
        "issue_body",
        "comment_901",
        "timeline_id:44",
        "pr_12",
        "contributing",
    ]
    assert s1.completeness.completeness_score == 1.0
    assert s1.completeness.missing_evidence == []

    assert s2.sample_id == "forker/widget#8"
    assert s2.completeness.has_body is False
    assert s2.completeness.timeline_available is False
    assert s2.completeness.pr_cross_refs_checked is False
    assert s2.completeness.completeness_score < 1.0
    assert "issue_body:missing" in s2.completeness.missing_evidence
    assert "timeline:missing" in s2.completeness.missing_evidence
    assert "comments:incomplete" in s2.completeness.missing_evidence


def test_contributing_restriction_detection() -> None:
    """Policy detector flags PR bans, internal-only, unsolicited PRs, CLA, maintainer-only."""
    repo = RepositoryRecord(
        full_name="corp/internal",
        owner="corp",
        name="internal",
        has_issues=False,
        contributing_text=(
            "This repository is internal only and closed to external PRs. "
            "No unsolicited PRs will be reviewed; maintainer-only merges. "
            "A CLA is required for approved partners."
        ),
        source_url="https://api.github.com/repos/corp/internal",
        observed_at="2026-01-01T00:00:00Z",
        raw_json='{"archived": true}',
        fetched_at="2026-01-01T00:00:00Z",
    )
    policy = analyze_contribution_policy(repo)
    assert policy.has_contributing_file is True
    assert set(policy.restrictions_detected) == {
        "closed_to_external_prs",
        "internal_only",
        "no_unsolicited_prs",
        "cla_required",
        "maintainer_only",
        "issues_disabled",
        "repository_archived",
    }


def test_weak_labelling_never_human_verified_and_handles_abandoned_claim(tmp_path: Path) -> None:
    """Weak labelling never sets `human_verified` and handles all primary classes cleanly."""
    db_path = tmp_path / "weak.sqlite3"
    with SQLiteStore(db_path) as store:
        _seed_repo(
            store,
            full_name="open/repo",
            contributing_text="A CLA is required to contribute.",
        )
        _seed_repo(
            store,
            full_name="closed/repo",
            contributing_text="This project is closed to external PRs.",
        )

        # 1. Clean open issue (CLA only is procedural, still ACTIONABLE)
        _seed_issue(store, repo_full_name="open/repo", issue_number=1)

        # 2. Open issue with abandoned claim comment AND missing timeline -> NEEDS_INVESTIGATION
        _seed_issue(
            store,
            repo_full_name="open/repo",
            issue_number=2,
            timeline_status="forbidden",
        )
        store.upsert_issue_comment(
            IssueCommentRecord(
                repo_full_name="open/repo",
                comment_id=11,
                issue_number=2,
                author_login="alice",
                body="I'll take this and fix it this weekend.",
                created_at="2026-01-02T00:00:00Z",
                source_url="https://api.github.com/repos/open/repo/issues/2/comments",
                observed_at="2026-01-05T00:00:00Z",
                raw_json='{"id": 11}',
                fetched_at="2026-01-05T00:00:00Z",
            )
        )
        store.upsert_issue_comment(
            IssueCommentRecord(
                repo_full_name="open/repo",
                comment_id=12,
                issue_number=2,
                author_login="alice",
                body="Sorry, no longer working on this — anyone else can take it.",
                created_at="2026-01-03T00:00:00Z",
                source_url="https://api.github.com/repos/open/repo/issues/2/comments",
                observed_at="2026-01-05T00:00:00Z",
                raw_json='{"id": 12}',
                fetched_at="2026-01-05T00:00:00Z",
            )
        )

        # 3. Open issue in restricted repo -> CONTRIBUTION_RESTRICTED
        _seed_issue(store, repo_full_name="closed/repo", issue_number=3)

        # 4. Open issue with merged PR -> ALREADY_FIXED
        _seed_issue(store, repo_full_name="open/repo", issue_number=4)
        store.upsert_pull_request(
            PullRequestRecord(
                repo_full_name="open/repo",
                pr_number=99,
                pr_id=2099,
                title="Merged fix",
                state="closed",
                merged=True,
                merged_at="2026-01-04T00:00:00Z",
                closing_issue_numbers=[4],
                source_url="https://api.github.com/repos/open/repo/pulls/99",
                observed_at="2026-01-05T00:00:00Z",
                raw_json='{"number": 99}',
                fetched_at="2026-01-05T00:00:00Z",
            )
        )

    unlabelled = build_dataset_from_sqlite(db_path, weak_label=False)
    assert all(s.provenance.review_status == "unlabelled" for s in unlabelled)

    weak_samples = {s.sample_id: weak_label_sample(s) for s in unlabelled}
    for sample in weak_samples.values():
        assert sample.provenance.review_status == "weakly_labelled"
        assert sample.provenance.weak_label_rule_version is not None

    assert weak_samples["open/repo#1"].target.status == ClassificationLabel.ACTIONABLE
    assert weak_samples["open/repo#1"].target.recommend is True

    abandoned_sample = weak_samples["open/repo#2"]
    assert abandoned_sample.target.status == ClassificationLabel.NEEDS_INVESTIGATION
    assert abandoned_sample.target.recommend is False
    assert ClassificationLabel.CLAIMED not in abandoned_sample.target.secondary_conditions
    assert abandoned_sample.provenance.uncertainty_flag is True

    restricted_sample = weak_samples["closed/repo#3"]
    assert restricted_sample.target.status == ClassificationLabel.CONTRIBUTION_RESTRICTED
    assert restricted_sample.target.recommend is False

    assert weak_samples["open/repo#4"].target.status == ClassificationLabel.ALREADY_FIXED
    assert "pr_99" in weak_samples["open/repo#4"].target.evidence_ids


def test_store_roundtrip_stats_validation_and_safe_manifest(tmp_path: Path) -> None:
    """JSONL roundtrip, validation, stats, and manifest contain no raw external text."""
    db_path = tmp_path / "store.sqlite3"
    with SQLiteStore(db_path) as store:
        _seed_repo(store, full_name="acme/demo")
        _seed_issue(
            store,
            repo_full_name="acme/demo",
            issue_number=1,
            title="SECRET_UNIQUE_ISSUE_TITLE_XYZ",
            body="SECRET_UNIQUE_BODY_CONTENT_ABC",
        )

    samples = build_dataset_from_sqlite(db_path, weak_label=True)
    jsonl_path = tmp_path / "processed" / "dataset.jsonl"
    manifest_path = tmp_path / "manifests" / "dataset.manifest.json"

    assert save_samples_jsonl(samples, jsonl_path) == 1
    loaded = load_samples_jsonl(jsonl_path)
    assert len(loaded) == 1
    assert loaded[0].sample_id == "acme/demo#1"

    report = validate_dataset_file(jsonl_path)
    assert report.valid is True
    assert report.valid_samples == 1

    stats = compute_dataset_stats(loaded)
    assert stats.total_samples == 1
    assert stats.weak_vs_verified["weakly_labelled"] == 1
    assert stats.by_repo == {"acme/demo": 1}

    manifest = write_manifest(loaded, processed_path=jsonl_path, manifest_path=manifest_path)
    assert manifest.total_samples == 1
    assert manifest.repositories == ["acme/demo"]
    raw_manifest_text = manifest_path.read_text(encoding="utf-8")
    parsed_manifest = json.loads(raw_manifest_text)
    assert parsed_manifest["processed_sha256"] == manifest.processed_sha256
    assert "SECRET_UNIQUE_ISSUE_TITLE_XYZ" not in raw_manifest_text
    assert "SECRET_UNIQUE_BODY_CONTENT_ABC" not in raw_manifest_text
