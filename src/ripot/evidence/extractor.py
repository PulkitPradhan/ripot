"""Deterministic evidence extraction and heuristic weak labelling from SQLite."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from ripot.datasets.schema import (
    DATASET_SCHEMA_VERSION,
    AnnotationProvenance,
    ClassificationLabel,
    CompletenessIndicators,
    ContributionPolicy,
    DatasetSample,
    DatasetTarget,
    EvidenceItem,
    PullRequestRef,
    resolve_primary_label,
)
from ripot.github.models import (
    IssueCommentRecord,
    IssueRecord,
    PullRequestRecord,
    RepositoryRecord,
    TimelineEventRecord,
    utc_now_iso,
)
from ripot.github.sanitizer import sanitize_optional_text, sanitize_text
from ripot.storage.sqlite import SQLiteStore, StoredIssueBundle

WEAK_LABEL_RULE_VERSION = "0.1.0"

_RESTRICTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "closed_to_external_prs",
        re.compile(
            r"\b(?:closed to external (?:prs|pull requests|contributions)"
            r"|not accepting (?:external )?(?:prs|pull requests|contributions)"
            r"|do not accept (?:external )?(?:prs|pull requests|contributions)"
            r"|no external (?:prs|pull requests|contributions))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "internal_only",
        re.compile(
            r"\b(?:internal(?:\s+use)?\s+only|for internal use only"
            r"|private development only|read-only mirror)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_unsolicited_prs",
        re.compile(
            r"\b(?:no unsolicited (?:prs|pull requests|contributions)"
            r"|unsolicited (?:prs|pull requests) (?:will be closed|are not accepted|are closed)"
            r"|do not submit unsolicited (?:prs|pull requests))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cla_required",
        re.compile(
            r"\b(?:cla\b[^.\n]{0,40}\brequired"
            r"|must sign (?:the|our|a) (?:contributor license agreement|cla)"
            r"|contributor license agreement\b[^.\n]{0,40}\brequired"
            r"|requires? (?:signing )?(?:a |the )?(?:cla|contributor license agreement)"
            r"|dco\b[^.\n]{0,40}\brequired)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "maintainer_only",
        re.compile(
            r"\b(?:maintainer[- ]only|core team only|committers? only"
            r"|only maintainers may (?:open|submit|merge))\b",
            re.IGNORECASE,
        ),
    ),
)

_BLOCKING_RESTRICTIONS: frozenset[str] = frozenset(
    {
        "closed_to_external_prs",
        "internal_only",
        "no_unsolicited_prs",
        "maintainer_only",
        "repository_archived",
        "issues_disabled",
    }
)

_NON_ACTIONABLE_LABELS: frozenset[str] = frozenset(
    {
        "wontfix",
        "won't fix",
        "invalid",
        "duplicate",
        "not planned",
        "out of scope",
        "spam",
    }
)

_NEEDS_INVESTIGATION_LABELS: frozenset[str] = frozenset(
    {
        "needs-info",
        "needs info",
        "needs-repro",
        "needs reproduction",
        "triage",
        "awaiting response",
        "more-info-needed",
    }
)

_CLAIM_RE = re.compile(
    r"\b(?:i(?:'ll| will| am|'m) (?:working on|taking|fix(?:ing)?|pick(?:ing)? up|claim(?:ing)?)"
    r"|assign(?:ed)? to me|let me (?:work on|fix|take) this)\b",
    re.IGNORECASE,
)

_ABANDON_CLAIM_RE = re.compile(
    r"\b(?:no longer working|stopping work|unassign(?:ing)?|stepping back"
    r"|anyone (?:else )?(?:can|feel free to) take|abandon(?:ing)?"
    r"|won't be able to finish|cannot finish)\b",
    re.IGNORECASE,
)

BLOCKING_RESTRICTIONS = _BLOCKING_RESTRICTIONS
NON_ACTIONABLE_LABELS = _NON_ACTIONABLE_LABELS
NEEDS_INVESTIGATION_LABELS = _NEEDS_INVESTIGATION_LABELS
CLAIM_RE = _CLAIM_RE
ABANDON_CLAIM_RE = _ABANDON_CLAIM_RE


def compute_repo_family(repo: RepositoryRecord | None, repo_full_name: str) -> str:
    """Derive leakage-grouping family from upstream parent owner or repo owner."""
    if repo is not None and repo.is_fork and repo.parent_full_name:
        return repo.parent_full_name.split("/", 1)[0].strip().lower()
    if repo is not None and repo.owner.strip():
        return repo.owner.strip().lower()
    return repo_full_name.split("/", 1)[0].strip().lower()


def analyze_contribution_policy(repo: RepositoryRecord | None) -> ContributionPolicy:
    """Detect contribution restrictions heuristically from repository metadata."""
    if repo is None:
        return ContributionPolicy(
            has_contributing_file=False,
            contributing_url=None,
            summary=None,
            restrictions_detected=[],
        )

    text = repo.contributing_text
    has_file = bool(text and text.strip())
    restrictions: list[str] = []

    if has_file and text is not None:
        for code, pattern in _RESTRICTION_PATTERNS:
            if pattern.search(text):
                restrictions.append(code)

    if not repo.has_issues:
        restrictions.append("issues_disabled")

    if repo.raw_json:
        try:
            raw_repo = json.loads(repo.raw_json)
            if isinstance(raw_repo, dict) and raw_repo.get("archived") is True:
                restrictions.append("repository_archived")
        except ValueError:
            pass

    summary: str | None = None
    if has_file and text is not None:
        summary = sanitize_optional_text(text.strip(), max_length=500)

    return ContributionPolicy(
        has_contributing_file=has_file,
        contributing_url=repo.contributing_url,
        summary=summary,
        restrictions_detected=list(dict.fromkeys(restrictions)),
    )


def compute_completeness(
    *,
    issue: IssueRecord,
    repo: RepositoryRecord | None,
    comments: Sequence[IssueCommentRecord],
    related_prs: Sequence[PullRequestRef],
) -> CompletenessIndicators:
    """Compute evidence completeness flags, missing items, and normalized score."""
    has_body = bool(issue.body and issue.body.strip())
    comments_count = len(comments)
    timeline_available = issue.timeline_status == "ok"
    contributing_checked = repo is not None and bool(
        repo.contributing_text and repo.contributing_text.strip()
    )
    pr_cross_refs_checked = timeline_available or len(related_prs) > 0
    comments_complete = issue.comments_count <= comments_count

    missing_evidence: list[str] = []
    if not has_body:
        missing_evidence.append("issue_body:missing")
    if not timeline_available:
        missing_evidence.append(f"timeline:{issue.timeline_status}")
    if not contributing_checked:
        missing_evidence.append("contributing_guidelines:missing")
    if not comments_complete:
        missing_evidence.append("comments:incomplete")

    score = 0.0
    if has_body:
        score += 0.25
    if timeline_available:
        score += 0.30
    if pr_cross_refs_checked:
        score += 0.20
    if contributing_checked:
        score += 0.15
    if comments_complete:
        score += 0.10

    return CompletenessIndicators(
        has_body=has_body,
        comments_count=comments_count,
        timeline_available=timeline_available,
        contributing_checked=contributing_checked,
        pr_cross_refs_checked=pr_cross_refs_checked,
        missing_evidence=missing_evidence,
        completeness_score=round(min(max(score, 0.0), 1.0), 4),
    )


def _pr_evidence_id(pr: PullRequestRecord, issue_repo: str) -> str:
    if pr.repo_full_name == issue_repo:
        return f"pr_{pr.pr_number}"
    return f"pr_{pr.repo_full_name}#{pr.pr_number}"


def _build_pr_ref(pr: PullRequestRecord) -> PullRequestRef:
    html_url = (
        pr.html_url
        or pr.source_url
        or f"https://github.com/{pr.repo_full_name}/pull/{pr.pr_number}"
    )
    return PullRequestRef(
        number=pr.pr_number,
        repo_full_name=pr.repo_full_name,
        title=pr.title,
        state=pr.state,
        draft=pr.draft,
        merged=pr.merged,
        merged_at=pr.merged_at,
        created_at=pr.created_at,
        updated_at=pr.updated_at,
        closed_at=pr.closed_at,
        captured_at=pr.observed_at,
        author_login=pr.author_login,
        closing_issue_numbers=sorted(set(pr.closing_issue_numbers)),
        html_url=html_url,
    )


def _format_repo_metadata_text(repo: RepositoryRecord | None, issue: IssueRecord) -> str:
    parts = [
        f"repo={issue.repo_full_name}",
        f"issue=#{issue.issue_number}",
        f"state={issue.state}",
    ]
    if issue.state_reason:
        parts.append(f"state_reason={issue.state_reason}")
    if issue.labels:
        parts.append(f"labels={','.join(issue.labels)}")
    if issue.assignees:
        parts.append(f"assignees={','.join(issue.assignees)}")
    if repo is not None:
        if repo.language:
            parts.append(f"language={repo.language}")
        if repo.license_spdx:
            parts.append(f"license={repo.license_spdx}")
        parts.append(f"has_issues={repo.has_issues}")
        parts.append(f"is_fork={repo.is_fork}")
    return " | ".join(parts)


def _format_timeline_text(event: TimelineEventRecord, issue_repo: str) -> str:
    parts = [f"event={event.event_type}"]
    if event.actor_login:
        parts.append(f"actor={event.actor_login}")
    if event.source_number is not None:
        src_repo = event.source_repo or issue_repo
        src_type = event.source_type or "reference"
        parts.append(f"source={src_type}:{src_repo}#{event.source_number}")
    if event.commit_id:
        parts.append(f"commit={event.commit_id}")
    return " | ".join(parts)


def _build_evidence_items(bundle: StoredIssueBundle) -> list[EvidenceItem]:
    issue = bundle.issue
    repo = bundle.repository
    items: list[EvidenceItem] = []

    items.append(
        EvidenceItem(
            id="repo_metadata",
            kind="repo_metadata",
            source_ref=repo.source_url if repo is not None else issue.source_url,
            author=repo.owner if repo is not None else None,
            created_at=repo.observed_at if repo is not None else issue.observed_at,
            text=_format_repo_metadata_text(repo, issue),
            metadata={
                "repo_full_name": issue.repo_full_name,
                "stars": repo.stars if repo is not None else None,
                "has_issues": repo.has_issues if repo is not None else None,
                "is_fork": repo.is_fork if repo is not None else None,
                "issue_state": issue.state,
                "state_reason": issue.state_reason,
                "labels": list(issue.labels),
                "assignees": list(issue.assignees),
            },
        )
    )

    if issue.body and issue.body.strip():
        items.append(
            EvidenceItem(
                id="issue_body",
                kind="issue_body",
                source_ref=issue.html_url or issue.source_url,
                author=issue.author_login,
                author_association=issue.author_association,
                created_at=issue.created_at,
                updated_at=issue.updated_at,
                captured_at=issue.observed_at,
                text=issue.body,
                metadata={"title": issue.title},
            )
        )

    for comment in bundle.comments:
        items.append(
            EvidenceItem(
                id=f"comment_{comment.comment_id}",
                kind="comment",
                source_ref=comment.html_url or comment.source_url,
                author=comment.author_login,
                author_association=comment.author_association,
                created_at=comment.created_at,
                updated_at=comment.updated_at,
                captured_at=comment.observed_at,
                text=comment.body or "",
                metadata={"comment_id": comment.comment_id},
            )
        )

    for event in bundle.timeline_events:
        items.append(
            EvidenceItem(
                id=f"timeline_{event.event_key}",
                kind="timeline_event",
                source_ref=event.source_url,
                author=event.actor_login,
                created_at=event.created_at,
                captured_at=event.observed_at,
                text=_format_timeline_text(event, issue.repo_full_name),
                metadata={
                    "event_key": event.event_key,
                    "event_type": event.event_type,
                    "source_type": event.source_type,
                    "source_number": event.source_number,
                    "source_repo": event.source_repo,
                    "commit_id": event.commit_id,
                },
            )
        )

    for pr in bundle.related_pull_requests:
        status_flags = [pr.state]
        if pr.merged:
            status_flags.append("merged")
        if pr.draft:
            status_flags.append("draft")
        pr_summary = f"PR #{pr.pr_number} ({', '.join(status_flags)}): {pr.title}"
        if pr.body and pr.body.strip():
            pr_summary = f"{pr_summary}\n{sanitize_text(pr.body, max_length=2000)}"
        items.append(
            EvidenceItem(
                id=_pr_evidence_id(pr, issue.repo_full_name),
                kind="pull_request",
                source_ref=pr.html_url or pr.source_url,
                author=pr.author_login,
                author_association=pr.author_association,
                created_at=pr.created_at,
                updated_at=pr.updated_at,
                captured_at=pr.observed_at,
                text=pr_summary,
                metadata={
                    "pr_number": pr.pr_number,
                    "repo_full_name": pr.repo_full_name,
                    "state": pr.state,
                    "draft": pr.draft,
                    "merged": pr.merged,
                    "closing_issue_numbers": list(pr.closing_issue_numbers),
                },
            )
        )

    if repo is not None and repo.contributing_text and repo.contributing_text.strip():
        items.append(
            EvidenceItem(
                id="contributing",
                kind="contributing_policy",
                source_ref=repo.contributing_url or repo.source_url,
                author=repo.owner,
                created_at=repo.observed_at,
                text=repo.contributing_text,
                metadata={"contributing_url": repo.contributing_url},
            )
        )

    return items


def extract_sample_from_bundle(bundle: StoredIssueBundle) -> DatasetSample:
    """Build an unlabelled `DatasetSample` from a joined SQLite issue bundle."""
    issue = bundle.issue
    repo = bundle.repository
    related_prs = [_build_pr_ref(pr) for pr in bundle.related_pull_requests]
    evidence = _build_evidence_items(bundle)
    contribution_policy = analyze_contribution_policy(repo)
    completeness = compute_completeness(
        issue=issue,
        repo=repo,
        comments=bundle.comments,
        related_prs=related_prs,
    )

    html_url = (
        issue.html_url or f"https://github.com/{issue.repo_full_name}/issues/{issue.issue_number}"
    )

    return DatasetSample(
        schema_version=DATASET_SCHEMA_VERSION,
        sample_id=f"{issue.repo_full_name}#{issue.issue_number}",
        repo_full_name=issue.repo_full_name,
        repo_family=compute_repo_family(repo, issue.repo_full_name),
        issue_number=issue.issue_number,
        issue_id=issue.issue_id,
        issue_title=issue.title,
        issue_body=issue.body or "",
        issue_state=issue.state,
        state_reason=issue.state_reason,
        author_login=issue.author_login or "[ghost]",
        author_association=issue.author_association,
        assignees=list(issue.assignees),
        labels=list(issue.labels),
        created_at=issue.created_at or "",
        updated_at=issue.updated_at or "",
        closed_at=issue.closed_at,
        observed_at=issue.observed_at,
        temporal_provenance="retrospective",
        html_url=html_url,
        evidence=evidence,
        related_prs=related_prs,
        contribution_policy=contribution_policy.model_copy(
            update={"captured_at": repo.observed_at if repo is not None else None}
        ),
        completeness=completeness,
        target=DatasetTarget(),
        provenance=AnnotationProvenance(review_status="unlabelled"),
    )


def extract_samples_from_store(
    store: SQLiteStore,
    *,
    repo_full_name: str | None = None,
) -> list[DatasetSample]:
    """Extract deterministic unlabelled `DatasetSample` records from `SQLiteStore`."""
    return [
        extract_sample_from_bundle(bundle)
        for bundle in store.iter_issue_bundles(repo_full_name=repo_full_name)
    ]


def weak_label_sample(sample: DatasetSample) -> DatasetSample:
    """Apply heuristic weak-labelling rules to an extracted `DatasetSample`.

    Weak labelling ALWAYS sets ``provenance.review_status = "weakly_labelled"`` and
    never marks a sample ``"human_verified"``.
    """
    evidence_ids_available = {item.id for item in sample.evidence}
    cited_ids: list[str] = []
    conditions: list[ClassificationLabel] = []

    def _cite(eid: str) -> None:
        if eid in evidence_ids_available and eid not in cited_ids:
            cited_ids.append(eid)

    pr_evidence_map: dict[tuple[str, int], str] = {}
    for item in sample.evidence:
        if item.kind == "pull_request":
            pr_repo = str(item.metadata.get("repo_full_name") or sample.repo_full_name)
            pr_num = item.metadata.get("pr_number")
            if isinstance(pr_num, int):
                pr_evidence_map[(pr_repo, pr_num)] = item.id

    # 1. Already fixed: merged PR or closed as completed / merged timeline event.
    merged_prs = [pr for pr in sample.related_prs if pr.merged]
    if merged_prs:
        conditions.append(ClassificationLabel.ALREADY_FIXED)
        for pr in merged_prs:
            eid = pr_evidence_map.get((pr.repo_full_name, pr.number))
            if eid:
                _cite(eid)

    if sample.issue_state.lower() == "closed" and sample.state_reason == "completed":
        conditions.append(ClassificationLabel.ALREADY_FIXED)
        _cite("repo_metadata")
        for item in sample.evidence:
            if item.kind == "timeline_event" and item.metadata.get("event_type") in {
                "closed",
                "merged",
            }:
                _cite(item.id)

    # 2. Contribution restricted: blocking policy/repo restrictions.
    blocking_restrictions = [
        r for r in sample.contribution_policy.restrictions_detected if r in _BLOCKING_RESTRICTIONS
    ]
    if blocking_restrictions:
        conditions.append(ClassificationLabel.CONTRIBUTION_RESTRICTED)
        if "contributing" in evidence_ids_available:
            _cite("contributing")
        else:
            _cite("repo_metadata")

    # 3. Not actionable: closed as not_planned/duplicate or explicit non-actionable label.
    lowered_labels = {lbl.strip().lower() for lbl in sample.labels}
    if (
        sample.issue_state.lower() == "closed"
        and sample.state_reason in {"not_planned", "duplicate"}
    ) or bool(lowered_labels & _NON_ACTIONABLE_LABELS):
        conditions.append(ClassificationLabel.NOT_ACTIONABLE)
        _cite("repo_metadata")

    # 4. Existing fix PR: open non-merged PR linked to the issue.
    open_prs = [pr for pr in sample.related_prs if pr.state.lower() == "open" and not pr.merged]
    if open_prs:
        conditions.append(ClassificationLabel.EXISTING_FIX_PR)
        for pr in open_prs:
            eid = pr_evidence_map.get((pr.repo_full_name, pr.number))
            if eid:
                _cite(eid)

    # 5. Claimed vs abandoned claim.
    abandoned_claim = False
    claimed_comment_id: str | None = None
    for item in sample.evidence:
        if item.kind != "comment":
            continue
        if _ABANDON_CLAIM_RE.search(item.text):
            if claimed_comment_id is not None:
                abandoned_claim = True
                claimed_comment_id = None
        elif _CLAIM_RE.search(item.text):
            claimed_comment_id = item.id
            abandoned_claim = False

    assigned_seen = False
    unassigned_after_assign = False
    for item in sample.evidence:
        if item.kind != "timeline_event":
            continue
        ev_type = item.metadata.get("event_type")
        if ev_type == "assigned":
            assigned_seen = True
            unassigned_after_assign = False
        elif ev_type == "unassigned" and assigned_seen:
            unassigned_after_assign = True

    if sample.assignees:
        conditions.append(ClassificationLabel.CLAIMED)
        _cite("repo_metadata")
    elif claimed_comment_id is not None:
        conditions.append(ClassificationLabel.CLAIMED)
        _cite(claimed_comment_id)
    elif unassigned_after_assign:
        abandoned_claim = True

    # 6. Missing critical evidence or triage uncertainty -> NEEDS_INVESTIGATION.
    missing_critical = (
        not sample.completeness.timeline_available
        or not sample.completeness.has_body
        or "comments:incomplete" in sample.completeness.missing_evidence
    )
    short_body = len(sample.issue_body.strip()) < 20
    closed_ambiguous = (
        sample.issue_state.lower() == "closed"
        and ClassificationLabel.ALREADY_FIXED not in conditions
        and ClassificationLabel.NOT_ACTIONABLE not in conditions
    )
    if (
        missing_critical
        or short_body
        or closed_ambiguous
        or bool(lowered_labels & _NEEDS_INVESTIGATION_LABELS)
    ):
        conditions.append(ClassificationLabel.NEEDS_INVESTIGATION)
        _cite("repo_metadata")
        if "issue_body" in evidence_ids_available:
            _cite("issue_body")

    # 7. Default open issue with sufficient evidence -> ACTIONABLE.
    if not conditions and sample.issue_state.lower() == "open":
        conditions.append(ClassificationLabel.ACTIONABLE)
        _cite("repo_metadata")
        if "issue_body" in evidence_ids_available:
            _cite("issue_body")
        if "contributing" in evidence_ids_available:
            _cite("contributing")

    if not cited_ids and "repo_metadata" in evidence_ids_available:
        _cite("repo_metadata")

    primary = resolve_primary_label(
        conditions,
        abandoned_claim=abandoned_claim,
        missing_evidence=missing_critical,
    )
    secondary = [
        label
        for label in dict.fromkeys(conditions)
        if label != primary and not (abandoned_claim and label == ClassificationLabel.CLAIMED)
    ]
    uncertainty_flag = (
        primary == ClassificationLabel.NEEDS_INVESTIGATION or abandoned_claim or missing_critical
    )

    notes_parts: list[str] = [f"weak_label_rule={WEAK_LABEL_RULE_VERSION}"]
    if abandoned_claim:
        notes_parts.append("abandoned_claim_detected")
    if missing_critical:
        notes_parts.append("missing_critical_evidence")

    return sample.model_copy(
        update={
            "target": DatasetTarget(
                status=primary,
                secondary_conditions=secondary,
                recommend=(primary == ClassificationLabel.ACTIONABLE),
                evidence_ids=cited_ids,
            ),
            "provenance": AnnotationProvenance(
                review_status="weakly_labelled",
                annotator=None,
                annotated_at=utc_now_iso(),
                uncertainty_flag=uncertainty_flag,
                notes="; ".join(notes_parts),
                weak_label_rule_version=WEAK_LABEL_RULE_VERSION,
            ),
        }
    )
