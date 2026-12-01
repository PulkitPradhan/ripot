"""Pydantic data models and normalization helpers for GitHub collection."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ripot.github.sanitizer import sanitize_optional_text, sanitize_text

IssueStateFilter = Literal["all", "open", "closed"]
TimelineStatus = Literal["pending", "ok", "missing", "forbidden", "error"]
CollectionRunStatus = Literal["running", "completed", "failed"]


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _extract_login(user_obj: Any, *, default: str | None = "[ghost]") -> str | None:
    if isinstance(user_obj, dict):
        login = user_obj.get("login")
        if isinstance(login, str) and login.strip():
            return sanitize_text(login.strip(), max_length=256)
    return default


def _extract_label_names(raw_labels: Any) -> list[str]:
    if not isinstance(raw_labels, list):
        return []
    names: list[str] = []
    for label in raw_labels:
        if isinstance(label, dict):
            name = label.get("name")
            if isinstance(name, str) and name.strip():
                names.append(sanitize_text(name.strip(), max_length=256))
        elif isinstance(label, str) and label.strip():
            names.append(sanitize_text(label.strip(), max_length=256))
    return names


def _extract_assignee_logins(raw_assignees: Any) -> list[str]:
    if not isinstance(raw_assignees, list):
        return []
    logins: list[str] = []
    for assignee in raw_assignees:
        login = _extract_login(assignee, default=None)
        if login:
            logins.append(login)
    return logins


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


class RepositoryRecord(BaseModel):
    """Normalized repository metadata persisted in SQLite."""

    full_name: str
    owner: str
    name: str
    default_branch: str | None = None
    description: str | None = None
    stars: int = 0
    forks: int = 0
    open_issues_count: int = 0
    language: str | None = None
    license_spdx: str | None = None
    is_fork: bool = False
    parent_full_name: str | None = None
    has_issues: bool = True
    contributing_text: str | None = None
    contributing_url: str | None = None
    source_url: str
    observed_at: str
    raw_json: str
    fetched_at: str


class IssueRecord(BaseModel):
    """Normalized GitHub issue record (PRs excluded)."""

    repo_full_name: str
    issue_number: int
    issue_id: int
    node_id: str | None = None
    title: str
    body: str | None = None
    state: str
    state_reason: str | None = None
    author_login: str | None = "[ghost]"
    author_association: str | None = None
    assignees: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    comments_count: int = 0
    created_at: str | None = None
    updated_at: str | None = None
    closed_at: str | None = None
    html_url: str | None = None
    source_url: str
    observed_at: str
    timeline_status: TimelineStatus = "pending"
    raw_json: str
    fetched_at: str


class IssueCommentRecord(BaseModel):
    """Normalized GitHub issue comment record."""

    repo_full_name: str
    comment_id: int
    issue_number: int
    author_login: str | None = "[ghost]"
    author_association: str | None = None
    body: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    html_url: str | None = None
    source_url: str
    observed_at: str
    raw_json: str
    fetched_at: str


class TimelineEventRecord(BaseModel):
    """Normalized GitHub issue timeline event record."""

    repo_full_name: str
    issue_number: int
    event_key: str
    event_type: str
    actor_login: str | None = None
    commit_id: str | None = None
    source_type: str | None = None
    source_number: int | None = None
    source_repo: str | None = None
    created_at: str | None = None
    source_url: str
    observed_at: str
    raw_json: str
    fetched_at: str


class PullRequestRecord(BaseModel):
    """Normalized GitHub pull request record."""

    repo_full_name: str
    pr_number: int
    pr_id: int
    node_id: str | None = None
    title: str
    body: str | None = None
    state: str
    draft: bool = False
    merged: bool = False
    merged_at: str | None = None
    author_login: str | None = "[ghost]"
    author_association: str | None = None
    labels: list[str] = Field(default_factory=list)
    head_ref: str | None = None
    base_ref: str | None = None
    closing_issue_numbers: list[int] = Field(default_factory=list)
    changed_files: int | None = None
    created_at: str | None = None
    updated_at: str | None = None
    closed_at: str | None = None
    html_url: str | None = None
    source_url: str
    observed_at: str
    raw_json: str
    fetched_at: str


class CollectionRunRecord(BaseModel):
    """Resumable collection run audit record."""

    run_id: str
    repo_full_name: str
    state_filter: IssueStateFilter
    status: CollectionRunStatus
    last_page: int = 0
    per_page: int = 0
    issues_collected: int = 0
    started_at: str
    updated_at: str
    completed_at: str | None = None
    error_message: str | None = None


class RateLimitState(BaseModel):
    """Latest observed GitHub API rate-limit header values."""

    limit: int | None = None
    remaining: int | None = None
    reset_at: float | None = None
    resource: str | None = None


class CollectionSummary(BaseModel):
    """Structured summary returned by `GitHubCollector.collect_repository`."""

    repo: str
    run_id: str
    state_filter: IssueStateFilter
    issues_saved: int = 0
    prs_skipped_from_issues_endpoint: int = 0
    comments_saved: int = 0
    timeline_events_saved: int = 0
    related_prs_saved: int = 0
    cache_hits: int = 0
    errors_handled: int = 0
    resumed_from_page: int = 1
    exported_jsonl_path: str | None = None
    exported_bundles: int = 0


def parse_repository(
    raw: dict[str, Any],
    *,
    source_url: str,
    fetched_at: str,
    contributing_text: str | None = None,
    contributing_url: str | None = None,
) -> RepositoryRecord:
    """Convert raw GitHub `/repos/{owner}/{repo}` JSON into `RepositoryRecord`."""
    full_name = str(raw["full_name"])
    owner_obj = raw.get("owner")
    owner = (
        str(owner_obj["login"])
        if isinstance(owner_obj, dict) and owner_obj.get("login")
        else full_name.split("/", 1)[0]
    )
    name = str(raw.get("name") or full_name.split("/", 1)[-1])

    license_obj = raw.get("license")
    license_spdx: str | None = None
    if isinstance(license_obj, dict):
        spdx = license_obj.get("spdx_id")
        if isinstance(spdx, str) and spdx and spdx != "NOASSERTION":
            license_spdx = spdx

    parent_obj = raw.get("parent")
    parent_full_name = (
        str(parent_obj["full_name"])
        if isinstance(parent_obj, dict) and parent_obj.get("full_name")
        else None
    )

    return RepositoryRecord(
        full_name=full_name,
        owner=owner,
        name=name,
        default_branch=raw.get("default_branch"),
        description=sanitize_optional_text(raw.get("description")),
        stars=int(raw.get("stargazers_count") or 0),
        forks=int(raw.get("forks_count") or 0),
        open_issues_count=int(raw.get("open_issues_count") or 0),
        language=raw.get("language"),
        license_spdx=license_spdx,
        is_fork=bool(raw.get("fork", False)),
        parent_full_name=parent_full_name,
        has_issues=bool(raw.get("has_issues", True)),
        contributing_text=sanitize_optional_text(contributing_text),
        contributing_url=contributing_url,
        source_url=source_url,
        observed_at=fetched_at,
        raw_json=_canonical_json(raw),
        fetched_at=fetched_at,
    )


def parse_issue(
    raw: dict[str, Any],
    *,
    repo_full_name: str,
    source_url: str,
    fetched_at: str,
    timeline_status: TimelineStatus = "pending",
) -> IssueRecord:
    """Convert raw GitHub issue JSON into `IssueRecord`."""
    return IssueRecord(
        repo_full_name=repo_full_name,
        issue_number=int(raw["number"]),
        issue_id=int(raw["id"]),
        node_id=raw.get("node_id"),
        title=sanitize_text(str(raw.get("title") or ""), max_length=2048),
        body=sanitize_optional_text(raw.get("body")),
        state=str(raw.get("state") or "open"),
        state_reason=raw.get("state_reason"),
        author_login=_extract_login(raw.get("user"), default="[ghost]"),
        author_association=raw.get("author_association"),
        assignees=_extract_assignee_logins(raw.get("assignees")),
        labels=_extract_label_names(raw.get("labels")),
        comments_count=int(raw.get("comments") or 0),
        created_at=raw.get("created_at"),
        updated_at=raw.get("updated_at"),
        closed_at=raw.get("closed_at"),
        html_url=raw.get("html_url"),
        source_url=source_url,
        observed_at=fetched_at,
        timeline_status=timeline_status,
        raw_json=_canonical_json(raw),
        fetched_at=fetched_at,
    )


def parse_comment(
    raw: dict[str, Any],
    *,
    repo_full_name: str,
    issue_number: int,
    source_url: str,
    fetched_at: str,
) -> IssueCommentRecord:
    """Convert raw GitHub issue comment JSON into `IssueCommentRecord`."""
    return IssueCommentRecord(
        repo_full_name=repo_full_name,
        comment_id=int(raw["id"]),
        issue_number=issue_number,
        author_login=_extract_login(raw.get("user"), default="[ghost]"),
        author_association=raw.get("author_association"),
        body=sanitize_optional_text(raw.get("body")),
        created_at=raw.get("created_at"),
        updated_at=raw.get("updated_at"),
        html_url=raw.get("html_url"),
        source_url=source_url,
        observed_at=fetched_at,
        raw_json=_canonical_json(raw),
        fetched_at=fetched_at,
    )


def _extract_repo_from_url(url: str | None) -> str | None:
    if not url:
        return None
    # Match .../repos/{owner}/{repo}/... or https://github.com/{owner}/{repo}/...
    parts = [part for part in url.split("/") if part]
    if "repos" in parts:
        idx = parts.index("repos")
        if idx + 2 < len(parts):
            return f"{parts[idx + 1]}/{parts[idx + 2]}"
    return None


def parse_timeline_event(
    raw: dict[str, Any],
    *,
    repo_full_name: str,
    issue_number: int,
    source_url: str,
    fetched_at: str,
) -> TimelineEventRecord:
    """Convert raw GitHub timeline event JSON into `TimelineEventRecord`."""
    event_type = str(raw.get("event") or "unknown")
    actor_login = _extract_login(raw.get("actor"), default="[ghost]") if "actor" in raw else None
    commit_id = raw.get("commit_id")
    if isinstance(commit_id, str) and not commit_id:
        commit_id = None

    source_type: str | None = None
    source_number: int | None = None
    source_repo: str | None = None

    source_obj = raw.get("source")
    if isinstance(source_obj, dict):
        src_type = source_obj.get("type")
        if isinstance(src_type, str):
            source_type = src_type
        src_issue = source_obj.get("issue")
        if isinstance(src_issue, dict):
            if "pull_request" in src_issue:
                source_type = "pull_request"
            elif source_type is None:
                source_type = "issue"
            raw_num = src_issue.get("number")
            if isinstance(raw_num, int):
                source_number = raw_num
            repo_obj = src_issue.get("repository")
            if isinstance(repo_obj, dict) and repo_obj.get("full_name"):
                source_repo = str(repo_obj["full_name"])
            else:
                source_repo = _extract_repo_from_url(
                    src_issue.get("repository_url") or src_issue.get("url")
                )

    # Some events carry a commit_url pointing to a PR/commit or a subject
    if source_number is None and event_type in {"connected", "disconnected"}:
        # GitHub REST timeline may expose subject/commit info depending on version
        subject_obj = raw.get("subject")
        if isinstance(subject_obj, dict) and isinstance(subject_obj.get("number"), int):
            source_number = subject_obj["number"]
            source_type = "pull_request" if "pull_request" in subject_obj else "issue"
            source_repo = _extract_repo_from_url(
                subject_obj.get("repository_url") or subject_obj.get("url")
            )

    raw_id = raw.get("id")
    canonical = _canonical_json(raw)
    if raw_id is not None:
        event_key = f"id:{raw_id}"
    else:
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
        event_key = f"hash:{digest}"

    return TimelineEventRecord(
        repo_full_name=repo_full_name,
        issue_number=issue_number,
        event_key=event_key,
        event_type=event_type,
        actor_login=actor_login,
        commit_id=commit_id if isinstance(commit_id, str) else None,
        source_type=source_type,
        source_number=source_number,
        source_repo=source_repo,
        created_at=raw.get("created_at"),
        source_url=source_url,
        observed_at=fetched_at,
        raw_json=canonical,
        fetched_at=fetched_at,
    )


def parse_pull_request(
    raw: dict[str, Any],
    *,
    repo_full_name: str,
    source_url: str,
    fetched_at: str,
    closing_issue_numbers: list[int] | None = None,
) -> PullRequestRecord:
    """Convert raw GitHub pull request JSON into `PullRequestRecord`."""
    head_obj = raw.get("head")
    base_obj = raw.get("base")
    head_ref = head_obj.get("ref") if isinstance(head_obj, dict) else None
    base_ref = base_obj.get("ref") if isinstance(base_obj, dict) else None

    merged_at = raw.get("merged_at")
    merged = bool(raw.get("merged", False) or merged_at is not None)
    changed_files_raw = raw.get("changed_files")
    changed_files = int(changed_files_raw) if isinstance(changed_files_raw, int) else None

    return PullRequestRecord(
        repo_full_name=repo_full_name,
        pr_number=int(raw["number"]),
        pr_id=int(raw["id"]),
        node_id=raw.get("node_id"),
        title=sanitize_text(str(raw.get("title") or ""), max_length=2048),
        body=sanitize_optional_text(raw.get("body")),
        state=str(raw.get("state") or "open"),
        draft=bool(raw.get("draft", False)),
        merged=merged,
        merged_at=merged_at,
        author_login=_extract_login(raw.get("user"), default="[ghost]"),
        author_association=raw.get("author_association"),
        labels=_extract_label_names(raw.get("labels")),
        head_ref=head_ref if isinstance(head_ref, str) else None,
        base_ref=base_ref if isinstance(base_ref, str) else None,
        closing_issue_numbers=sorted(set(closing_issue_numbers or [])),
        changed_files=changed_files,
        created_at=raw.get("created_at"),
        updated_at=raw.get("updated_at"),
        closed_at=raw.get("closed_at"),
        html_url=raw.get("html_url"),
        source_url=source_url,
        observed_at=fetched_at,
        raw_json=_canonical_json(raw),
        fetched_at=fetched_at,
    )
