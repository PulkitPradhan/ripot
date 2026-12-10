"""SQLite persistence and HTTP cache store for collected GitHub evidence."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ripot.github.models import (
    CollectionRunRecord,
    IssueCommentRecord,
    IssueRecord,
    IssueStateFilter,
    PullRequestRecord,
    RepositoryRecord,
    TimelineEventRecord,
    TimelineStatus,
    utc_now_iso,
)
from ripot.github.sanitizer import (
    sanitize_optional_text,
    sanitize_text,
    scrub_json,
    scrub_raw_json,
    scrub_secrets,
)

SCHEMA_VERSION = 2


def _safe_cache_value(value: str | None) -> str | None:
    """Drop sensitive or altered validators and continuation URLs."""
    return value if value is not None and scrub_secrets(value) == value else None


def _scrub_evidence_record[T: BaseModel](record: T) -> T:
    fields = record.model_dump()
    raw_json = fields.pop("raw_json")
    clean_fields = scrub_json(fields)
    clean_fields["raw_json"] = scrub_raw_json(raw_json)
    return record.model_copy(update=clean_fields)


_MIGRATIONS: tuple[tuple[int, str], ...] = (
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS http_cache (
            cache_key TEXT PRIMARY KEY,
            url TEXT NOT NULL,
            etag TEXT,
            last_modified TEXT,
            status_code INTEGER NOT NULL,
            body_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS repositories (
            full_name TEXT PRIMARY KEY,
            owner TEXT NOT NULL,
            name TEXT NOT NULL,
            default_branch TEXT,
            description TEXT,
            stars INTEGER NOT NULL DEFAULT 0,
            forks INTEGER NOT NULL DEFAULT 0,
            open_issues_count INTEGER NOT NULL DEFAULT 0,
            language TEXT,
            license_spdx TEXT,
            is_fork INTEGER NOT NULL DEFAULT 0,
            parent_full_name TEXT,
            has_issues INTEGER NOT NULL DEFAULT 1,
            contributing_text TEXT,
            contributing_url TEXT,
            source_url TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS issues (
            repo_full_name TEXT NOT NULL,
            issue_number INTEGER NOT NULL,
            issue_id INTEGER NOT NULL,
            node_id TEXT,
            title TEXT NOT NULL,
            body TEXT,
            state TEXT NOT NULL,
            state_reason TEXT,
            author_login TEXT,
            author_association TEXT,
            assignees_json TEXT NOT NULL DEFAULT '[]',
            labels_json TEXT NOT NULL DEFAULT '[]',
            comments_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT,
            updated_at TEXT,
            closed_at TEXT,
            html_url TEXT,
            source_url TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            timeline_status TEXT NOT NULL DEFAULT 'pending',
            raw_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (repo_full_name, issue_number),
            FOREIGN KEY (repo_full_name) REFERENCES repositories(full_name) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_issues_repo_state
            ON issues (repo_full_name, state, updated_at);

        CREATE TABLE IF NOT EXISTS issue_comments (
            repo_full_name TEXT NOT NULL,
            comment_id INTEGER NOT NULL,
            issue_number INTEGER NOT NULL,
            author_login TEXT,
            author_association TEXT,
            body TEXT,
            created_at TEXT,
            updated_at TEXT,
            html_url TEXT,
            source_url TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (repo_full_name, comment_id),
            FOREIGN KEY (repo_full_name, issue_number)
                REFERENCES issues(repo_full_name, issue_number) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_comments_issue
            ON issue_comments (repo_full_name, issue_number, created_at);

        CREATE TABLE IF NOT EXISTS timeline_events (
            repo_full_name TEXT NOT NULL,
            issue_number INTEGER NOT NULL,
            event_key TEXT NOT NULL,
            event_type TEXT NOT NULL,
            actor_login TEXT,
            commit_id TEXT,
            source_type TEXT,
            source_number INTEGER,
            source_repo TEXT,
            created_at TEXT,
            source_url TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (repo_full_name, issue_number, event_key),
            FOREIGN KEY (repo_full_name, issue_number)
                REFERENCES issues(repo_full_name, issue_number) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_timeline_issue
            ON timeline_events (repo_full_name, issue_number, created_at);

        CREATE TABLE IF NOT EXISTS pull_requests (
            repo_full_name TEXT NOT NULL,
            pr_number INTEGER NOT NULL,
            pr_id INTEGER NOT NULL,
            node_id TEXT,
            title TEXT NOT NULL,
            body TEXT,
            state TEXT NOT NULL,
            draft INTEGER NOT NULL DEFAULT 0,
            merged INTEGER NOT NULL DEFAULT 0,
            merged_at TEXT,
            author_login TEXT,
            author_association TEXT,
            labels_json TEXT NOT NULL DEFAULT '[]',
            head_ref TEXT,
            base_ref TEXT,
            closing_issue_numbers_json TEXT NOT NULL DEFAULT '[]',
            changed_files INTEGER,
            created_at TEXT,
            updated_at TEXT,
            closed_at TEXT,
            html_url TEXT,
            source_url TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            raw_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (repo_full_name, pr_number)
        );

        CREATE TABLE IF NOT EXISTS collection_runs (
            run_id TEXT PRIMARY KEY,
            repo_full_name TEXT NOT NULL,
            state_filter TEXT NOT NULL,
            status TEXT NOT NULL,
            last_page INTEGER NOT NULL DEFAULT 0,
            issues_collected INTEGER NOT NULL DEFAULT 0,
            started_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT,
            error_message TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_collection_runs_lookup
            ON collection_runs (repo_full_name, state_filter, updated_at);
        """,
    ),
)


@dataclass(frozen=True)
class CachedHTTPResponse:
    """Cached HTTP response row retrieved from `http_cache`."""

    cache_key: str
    url: str
    etag: str | None
    last_modified: str | None
    status_code: int
    body_json: str
    fetched_at: str
    next_url: str | None = None


@dataclass(frozen=True)
class StoredIssueBundle:
    """Typed issue bundle joined from SQLite tables for dataset extraction."""

    repository: RepositoryRecord | None
    issue: IssueRecord
    comments: list[IssueCommentRecord]
    timeline_events: list[TimelineEventRecord]
    related_pull_requests: list[PullRequestRecord]


class SQLiteStore:
    """SQLite persistence manager with WAL mode, migrations, and JSONL export."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path
        self._conn: sqlite3.Connection | None = None
        self.initialize()

    @property
    def connection(self) -> sqlite3.Connection:
        """Return an open SQLite connection, creating it if needed."""
        if self._conn is None:
            if isinstance(self.db_path, Path):
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                target = str(self.db_path)
            else:
                target = self.db_path
            conn = sqlite3.connect(target, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            self._conn = conn
        return self._conn

    @staticmethod
    def _ensure_column(
        conn: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        cols = {str(row["name"]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def initialize(self) -> None:
        """Apply pending schema migrations idempotently."""
        conn = self.connection
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            applied = {
                int(row["version"])
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for version, ddl in _MIGRATIONS:
                if version not in applied:
                    conn.executescript(ddl)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                        (version, utc_now_iso()),
                    )
            if 2 not in applied:
                self._ensure_column(conn, "http_cache", "next_url", "TEXT")
                self._ensure_column(
                    conn,
                    "collection_runs",
                    "per_page",
                    "INTEGER NOT NULL DEFAULT 0",
                )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (2, utc_now_iso()),
                )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> SQLiteStore:
        self.initialize()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # HTTP Conditional Cache
    # ------------------------------------------------------------------

    def get_http_cache(self, cache_key: str) -> CachedHTTPResponse | None:
        """Look up a cached HTTP response by `cache_key`."""
        row = self.connection.execute(
            """
            SELECT cache_key, url, etag, last_modified, status_code, body_json, fetched_at, next_url
            FROM http_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        return CachedHTTPResponse(
            cache_key=str(row["cache_key"]),
            url=scrub_secrets(str(row["url"])),
            etag=_safe_cache_value(row["etag"]),
            last_modified=_safe_cache_value(row["last_modified"]),
            status_code=int(row["status_code"]),
            body_json=scrub_raw_json(str(row["body_json"])),
            fetched_at=str(row["fetched_at"]),
            next_url=_safe_cache_value(row["next_url"]),
        )

    def put_http_cache(
        self,
        *,
        cache_key: str,
        url: str,
        etag: str | None,
        last_modified: str | None,
        status_code: int,
        body_json: str,
        fetched_at: str | None = None,
        next_url: str | None = None,
    ) -> None:
        """Persist a cacheable HTTP response without storing any auth headers."""
        clean_url = scrub_secrets(url)
        clean_next_url = _safe_cache_value(next_url)
        ts = fetched_at or utc_now_iso()
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO http_cache (
                    cache_key, url, etag, last_modified, status_code,
                    body_json, fetched_at, next_url
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    url = excluded.url,
                    etag = COALESCE(excluded.etag, http_cache.etag),
                    last_modified = COALESCE(excluded.last_modified, http_cache.last_modified),
                    status_code = excluded.status_code,
                    body_json = excluded.body_json,
                    fetched_at = excluded.fetched_at,
                    next_url = excluded.next_url
                """,
                (
                    cache_key,
                    clean_url,
                    _safe_cache_value(etag),
                    _safe_cache_value(last_modified),
                    status_code,
                    scrub_raw_json(body_json),
                    ts,
                    clean_next_url,
                ),
            )

    def touch_http_cache(
        self,
        cache_key: str,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
        fetched_at: str | None = None,
        next_url: str | None = None,
    ) -> None:
        """Refresh timestamp and validator headers after a `304 Not Modified` hit."""
        ts = fetched_at or utc_now_iso()
        clean_next_url = _safe_cache_value(next_url)
        with self.connection:
            self.connection.execute(
                """
                UPDATE http_cache
                SET fetched_at = ?,
                    etag = COALESCE(?, etag),
                    last_modified = COALESCE(?, last_modified),
                    next_url = COALESCE(?, next_url)
                WHERE cache_key = ?
                """,
                (
                    ts,
                    _safe_cache_value(etag),
                    _safe_cache_value(last_modified),
                    clean_next_url,
                    cache_key,
                ),
            )

    # ------------------------------------------------------------------
    # Entity Upserts
    # ------------------------------------------------------------------

    def upsert_repository(self, repo: RepositoryRecord) -> None:
        """Insert or update a repository metadata record idempotently."""
        repo = _scrub_evidence_record(repo)
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO repositories (
                    full_name, owner, name, default_branch, description,
                    stars, forks, open_issues_count, language, license_spdx,
                    is_fork, parent_full_name, has_issues, contributing_text,
                    contributing_url, source_url, observed_at, raw_json, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(full_name) DO UPDATE SET
                    owner = excluded.owner,
                    name = excluded.name,
                    default_branch = excluded.default_branch,
                    description = excluded.description,
                    stars = excluded.stars,
                    forks = excluded.forks,
                    open_issues_count = excluded.open_issues_count,
                    language = excluded.language,
                    license_spdx = excluded.license_spdx,
                    is_fork = excluded.is_fork,
                    parent_full_name = excluded.parent_full_name,
                    has_issues = excluded.has_issues,
                    contributing_text = COALESCE(
                        excluded.contributing_text, repositories.contributing_text
                    ),
                    contributing_url = COALESCE(
                        excluded.contributing_url, repositories.contributing_url
                    ),
                    source_url = excluded.source_url,
                    observed_at = excluded.observed_at,
                    raw_json = excluded.raw_json,
                    fetched_at = excluded.fetched_at
                """,
                (
                    repo.full_name,
                    repo.owner,
                    repo.name,
                    repo.default_branch,
                    repo.description,
                    repo.stars,
                    repo.forks,
                    repo.open_issues_count,
                    repo.language,
                    repo.license_spdx,
                    int(repo.is_fork),
                    repo.parent_full_name,
                    int(repo.has_issues),
                    repo.contributing_text,
                    repo.contributing_url,
                    repo.source_url,
                    repo.observed_at,
                    repo.raw_json,
                    repo.fetched_at,
                ),
            )

    def upsert_issue(self, issue: IssueRecord) -> None:
        """Insert or update an issue record idempotently."""
        issue = _scrub_evidence_record(issue)
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO issues (
                    repo_full_name, issue_number, issue_id, node_id, title, body,
                    state, state_reason, author_login, author_association,
                    assignees_json, labels_json, comments_count,
                    created_at, updated_at, closed_at, html_url,
                    source_url, observed_at, timeline_status, raw_json, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repo_full_name, issue_number) DO UPDATE SET
                    issue_id = excluded.issue_id,
                    node_id = excluded.node_id,
                    title = excluded.title,
                    body = excluded.body,
                    state = excluded.state,
                    state_reason = excluded.state_reason,
                    author_login = excluded.author_login,
                    author_association = excluded.author_association,
                    assignees_json = excluded.assignees_json,
                    labels_json = excluded.labels_json,
                    comments_count = excluded.comments_count,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at,
                    closed_at = excluded.closed_at,
                    html_url = excluded.html_url,
                    source_url = excluded.source_url,
                    observed_at = excluded.observed_at,
                    timeline_status = CASE
                        WHEN excluded.timeline_status = 'pending'
                            THEN issues.timeline_status
                        ELSE excluded.timeline_status
                    END,
                    raw_json = excluded.raw_json,
                    fetched_at = excluded.fetched_at
                """,
                (
                    issue.repo_full_name,
                    issue.issue_number,
                    issue.issue_id,
                    issue.node_id,
                    issue.title,
                    issue.body,
                    issue.state,
                    issue.state_reason,
                    issue.author_login,
                    issue.author_association,
                    json.dumps(issue.assignees, ensure_ascii=False),
                    json.dumps(issue.labels, ensure_ascii=False),
                    issue.comments_count,
                    issue.created_at,
                    issue.updated_at,
                    issue.closed_at,
                    issue.html_url,
                    issue.source_url,
                    issue.observed_at,
                    issue.timeline_status,
                    issue.raw_json,
                    issue.fetched_at,
                ),
            )

    def update_issue_timeline_status(
        self,
        repo_full_name: str,
        issue_number: int,
        status: TimelineStatus,
    ) -> None:
        """Update `timeline_status` for an existing issue."""
        with self.connection:
            self.connection.execute(
                """
                UPDATE issues
                SET timeline_status = ?
                WHERE repo_full_name = ? AND issue_number = ?
                """,
                (status, repo_full_name, issue_number),
            )

    def upsert_issue_comment(self, comment: IssueCommentRecord) -> None:
        """Insert or update an issue comment idempotently."""
        comment = _scrub_evidence_record(comment)
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO issue_comments (
                    repo_full_name, comment_id, issue_number,
                    author_login, author_association, body,
                    created_at, updated_at, html_url,
                    source_url, observed_at, raw_json, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repo_full_name, comment_id) DO UPDATE SET
                    issue_number = excluded.issue_number,
                    author_login = excluded.author_login,
                    author_association = excluded.author_association,
                    body = excluded.body,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at,
                    html_url = excluded.html_url,
                    source_url = excluded.source_url,
                    observed_at = excluded.observed_at,
                    raw_json = excluded.raw_json,
                    fetched_at = excluded.fetched_at
                """,
                (
                    comment.repo_full_name,
                    comment.comment_id,
                    comment.issue_number,
                    comment.author_login,
                    comment.author_association,
                    comment.body,
                    comment.created_at,
                    comment.updated_at,
                    comment.html_url,
                    comment.source_url,
                    comment.observed_at,
                    comment.raw_json,
                    comment.fetched_at,
                ),
            )

    def upsert_timeline_event(self, event: TimelineEventRecord) -> None:
        """Insert or update a timeline event idempotently."""
        event = _scrub_evidence_record(event)
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO timeline_events (
                    repo_full_name, issue_number, event_key, event_type,
                    actor_login, commit_id, source_type, source_number,
                    source_repo, created_at, source_url, observed_at,
                    raw_json, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repo_full_name, issue_number, event_key) DO UPDATE SET
                    event_type = excluded.event_type,
                    actor_login = excluded.actor_login,
                    commit_id = excluded.commit_id,
                    source_type = excluded.source_type,
                    source_number = excluded.source_number,
                    source_repo = excluded.source_repo,
                    created_at = excluded.created_at,
                    source_url = excluded.source_url,
                    observed_at = excluded.observed_at,
                    raw_json = excluded.raw_json,
                    fetched_at = excluded.fetched_at
                """,
                (
                    event.repo_full_name,
                    event.issue_number,
                    event.event_key,
                    event.event_type,
                    event.actor_login,
                    event.commit_id,
                    event.source_type,
                    event.source_number,
                    event.source_repo,
                    event.created_at,
                    event.source_url,
                    event.observed_at,
                    event.raw_json,
                    event.fetched_at,
                ),
            )

    def upsert_pull_request(self, pr: PullRequestRecord) -> None:
        """Insert or update a pull request while preserving linked issue numbers."""
        pr = _scrub_evidence_record(pr)
        with self.connection:
            existing = self.connection.execute(
                """
                SELECT closing_issue_numbers_json
                FROM pull_requests
                WHERE repo_full_name = ? AND pr_number = ?
                """,
                (pr.repo_full_name, pr.pr_number),
            ).fetchone()

            merged_issues: set[int] = set(pr.closing_issue_numbers)
            if existing is not None and existing["closing_issue_numbers_json"]:
                try:
                    prev = json.loads(str(existing["closing_issue_numbers_json"]))
                    if isinstance(prev, list):
                        merged_issues.update(int(x) for x in prev if isinstance(x, int))
                except (ValueError, TypeError):
                    pass

            closing_json = json.dumps(sorted(merged_issues))

            self.connection.execute(
                """
                INSERT INTO pull_requests (
                    repo_full_name, pr_number, pr_id, node_id, title, body,
                    state, draft, merged, merged_at, author_login, author_association,
                    labels_json, head_ref, base_ref, closing_issue_numbers_json,
                    changed_files, created_at, updated_at, closed_at, html_url,
                    source_url, observed_at, raw_json, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repo_full_name, pr_number) DO UPDATE SET
                    pr_id = excluded.pr_id,
                    node_id = excluded.node_id,
                    title = excluded.title,
                    body = excluded.body,
                    state = excluded.state,
                    draft = excluded.draft,
                    merged = excluded.merged,
                    merged_at = excluded.merged_at,
                    author_login = excluded.author_login,
                    author_association = excluded.author_association,
                    labels_json = excluded.labels_json,
                    head_ref = excluded.head_ref,
                    base_ref = excluded.base_ref,
                    closing_issue_numbers_json = excluded.closing_issue_numbers_json,
                    changed_files = COALESCE(excluded.changed_files, pull_requests.changed_files),
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at,
                    closed_at = excluded.closed_at,
                    html_url = excluded.html_url,
                    source_url = excluded.source_url,
                    observed_at = excluded.observed_at,
                    raw_json = excluded.raw_json,
                    fetched_at = excluded.fetched_at
                """,
                (
                    pr.repo_full_name,
                    pr.pr_number,
                    pr.pr_id,
                    pr.node_id,
                    pr.title,
                    pr.body,
                    pr.state,
                    int(pr.draft),
                    int(pr.merged),
                    pr.merged_at,
                    pr.author_login,
                    pr.author_association,
                    json.dumps(pr.labels, ensure_ascii=False),
                    pr.head_ref,
                    pr.base_ref,
                    closing_json,
                    pr.changed_files,
                    pr.created_at,
                    pr.updated_at,
                    pr.closed_at,
                    pr.html_url,
                    pr.source_url,
                    pr.observed_at,
                    pr.raw_json,
                    pr.fetched_at,
                ),
            )

    # ------------------------------------------------------------------
    # Collection Runs (Resumability & Auditability)
    # ------------------------------------------------------------------

    def create_collection_run(
        self,
        *,
        repo_full_name: str,
        state_filter: IssueStateFilter,
        per_page: int = 0,
        run_id: str | None = None,
    ) -> CollectionRunRecord:
        """Create a new `running` collection run entry."""
        now = utc_now_iso()
        record = CollectionRunRecord(
            run_id=run_id or str(uuid.uuid4()),
            repo_full_name=repo_full_name,
            state_filter=state_filter,
            status="running",
            last_page=0,
            per_page=per_page,
            issues_collected=0,
            started_at=now,
            updated_at=now,
        )
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO collection_runs (
                    run_id, repo_full_name, state_filter, status,
                    last_page, per_page, issues_collected, started_at, updated_at,
                    completed_at, error_message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.repo_full_name,
                    record.state_filter,
                    record.status,
                    record.last_page,
                    record.per_page,
                    record.issues_collected,
                    record.started_at,
                    record.updated_at,
                    record.completed_at,
                    record.error_message,
                ),
            )
        return record

    def get_latest_incomplete_run(
        self,
        *,
        repo_full_name: str,
        state_filter: IssueStateFilter,
    ) -> CollectionRunRecord | None:
        """Return the latest non-completed run for `(repo_full_name, state_filter)`."""
        row = self.connection.execute(
            """
            SELECT run_id, repo_full_name, state_filter, status, last_page, per_page,
                   issues_collected, started_at, updated_at, completed_at, error_message
            FROM collection_runs
            WHERE repo_full_name = ? AND state_filter = ? AND status IN ('running', 'failed')
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (repo_full_name, state_filter),
        ).fetchone()
        if row is None:
            return None
        return CollectionRunRecord(
            run_id=str(row["run_id"]),
            repo_full_name=str(row["repo_full_name"]),
            state_filter=row["state_filter"],
            status=row["status"],
            last_page=int(row["last_page"]),
            per_page=int(row["per_page"]),
            issues_collected=int(row["issues_collected"]),
            started_at=str(row["started_at"]),
            updated_at=str(row["updated_at"]),
            completed_at=row["completed_at"],
            error_message=row["error_message"],
        )

    def update_collection_run_progress(
        self,
        run_id: str,
        *,
        last_page: int,
        issues_collected: int,
        per_page: int | None = None,
        status: str = "running",
    ) -> None:
        """Persist page and count progress for an active collection run."""
        with self.connection:
            self.connection.execute(
                """
                UPDATE collection_runs
                SET status = ?,
                    last_page = ?,
                    issues_collected = ?,
                    per_page = COALESCE(?, per_page),
                    updated_at = ?,
                    error_message = NULL
                WHERE run_id = ?
                """,
                (status, last_page, issues_collected, per_page, utc_now_iso(), run_id),
            )

    def complete_collection_run(
        self,
        run_id: str,
        *,
        last_page: int,
        issues_collected: int,
    ) -> None:
        """Mark a collection run as `completed`."""
        now = utc_now_iso()
        with self.connection:
            self.connection.execute(
                """
                UPDATE collection_runs
                SET status = 'completed',
                    last_page = ?,
                    issues_collected = ?,
                    updated_at = ?,
                    completed_at = ?,
                    error_message = NULL
                WHERE run_id = ?
                """,
                (last_page, issues_collected, now, now, run_id),
            )

    def fail_collection_run(self, run_id: str, *, error_message: str) -> None:
        """Mark a collection run as `failed` with a scrubbed error message."""
        with self.connection:
            self.connection.execute(
                """
                UPDATE collection_runs
                SET status = 'failed',
                    updated_at = ?,
                    error_message = ?
                WHERE run_id = ?
                """,
                (utc_now_iso(), scrub_secrets(error_message)[:2000], run_id),
            )

    # ------------------------------------------------------------------
    # Query & Export Helpers
    # ------------------------------------------------------------------

    def get_known_issue_states(self, repo_full_name: str) -> dict[int, tuple[str | None, str]]:
        """Return `{issue_number: (updated_at, timeline_status)}` for resume checks."""
        rows = self.connection.execute(
            """
            SELECT issue_number, updated_at, timeline_status
            FROM issues
            WHERE repo_full_name = ?
            """,
            (repo_full_name,),
        ).fetchall()
        return {
            int(row["issue_number"]): (row["updated_at"], str(row["timeline_status"]))
            for row in rows
        }

    def get_discovered_pr_refs_from_timeline(
        self,
        repo_full_name: str,
        *,
        only_missing_prs: bool = True,
    ) -> dict[tuple[str, int], set[int]]:
        """Return `{(pr_repo, pr_number): {issue_numbers}}` discovered in `timeline_events`."""
        query = """
            SELECT
                COALESCE(te.source_repo, te.repo_full_name) AS pr_repo,
                te.source_number AS pr_number,
                te.issue_number AS issue_number
            FROM timeline_events te
            WHERE te.repo_full_name = ?
              AND te.source_number IS NOT NULL
              AND (te.source_type = 'pull_request' OR te.event_type = 'connected')
        """
        if only_missing_prs:
            query += """
              AND NOT EXISTS (
                  SELECT 1
                  FROM pull_requests pr
                  WHERE pr.repo_full_name = COALESCE(te.source_repo, te.repo_full_name)
                    AND pr.pr_number = te.source_number
              )
            """
        rows = self.connection.execute(query, (repo_full_name,)).fetchall()
        refs: dict[tuple[str, int], set[int]] = {}
        for row in rows:
            key = (str(row["pr_repo"]), int(row["pr_number"]))
            refs.setdefault(key, set()).add(int(row["issue_number"]))
        return refs

    def count_rows(self, table_name: str) -> int:
        """Return row count for an allowlisted table."""
        allowed = {
            "http_cache",
            "repositories",
            "issues",
            "issue_comments",
            "timeline_events",
            "pull_requests",
            "collection_runs",
        }
        if table_name not in allowed:
            msg = f"Unsupported table name: {table_name}"
            raise ValueError(msg)
        row = self.connection.execute(f"SELECT COUNT(*) AS cnt FROM {table_name}").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def iter_issue_bundles(
        self,
        repo_full_name: str | None = None,
    ) -> Iterator[StoredIssueBundle]:
        """Yield typed joined issue bundles ordered deterministically."""
        conn = self.connection
        if repo_full_name is not None:
            issue_rows = conn.execute(
                """
                SELECT * FROM issues
                WHERE repo_full_name = ?
                ORDER BY repo_full_name, issue_number
                """,
                (repo_full_name,),
            ).fetchall()
        else:
            issue_rows = conn.execute(
                """
                SELECT * FROM issues
                ORDER BY repo_full_name, issue_number
                """
            ).fetchall()

        repo_cache: dict[str, RepositoryRecord | None] = {}
        all_prs: list[PullRequestRecord] | None = None

        for issue_row in issue_rows:
            rname = str(issue_row["repo_full_name"])
            issue_num = int(issue_row["issue_number"])

            if rname not in repo_cache:
                repo_row = conn.execute(
                    "SELECT * FROM repositories WHERE full_name = ?",
                    (rname,),
                ).fetchone()
                repo_cache[rname] = (
                    _row_to_repository_record(repo_row) if repo_row is not None else None
                )

            if all_prs is None:
                pr_rows = conn.execute(
                    "SELECT * FROM pull_requests ORDER BY repo_full_name, pr_number"
                ).fetchall()
                all_prs = [_row_to_pr_record(row) for row in pr_rows]

            comment_rows = conn.execute(
                """
                SELECT * FROM issue_comments
                WHERE repo_full_name = ? AND issue_number = ?
                ORDER BY created_at, comment_id
                """,
                (rname, issue_num),
            ).fetchall()
            timeline_rows = conn.execute(
                """
                SELECT * FROM timeline_events
                WHERE repo_full_name = ? AND issue_number = ?
                ORDER BY created_at, event_key
                """,
                (rname, issue_num),
            ).fetchall()

            comments = [_row_to_comment_record(row) for row in comment_rows]
            timeline_events = [_row_to_timeline_record(row) for row in timeline_rows]

            timeline_pr_refs: set[tuple[str, int]] = set()
            for ev in timeline_events:
                if ev.source_number is not None and (
                    ev.source_type == "pull_request" or ev.event_type == "connected"
                ):
                    timeline_pr_refs.add((ev.source_repo or rname, ev.source_number))

            related_prs = [
                pr
                for pr in all_prs
                if (pr.repo_full_name == rname and issue_num in pr.closing_issue_numbers)
                or ((pr.repo_full_name, pr.pr_number) in timeline_pr_refs)
            ]

            yield StoredIssueBundle(
                repository=repo_cache[rname],
                issue=_row_to_issue_record(issue_row),
                comments=comments,
                timeline_events=timeline_events,
                related_pull_requests=related_prs,
            )

    def export_jsonl(self, output_path: Path, repo_full_name: str | None = None) -> int:
        """Export joined issue bundles (repo + issue + comments + timeline + PRs) to JSONL."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self.connection

        if repo_full_name is not None:
            issue_rows = conn.execute(
                """
                SELECT * FROM issues
                WHERE repo_full_name = ?
                ORDER BY repo_full_name, issue_number
                """,
                (repo_full_name,),
            ).fetchall()
        else:
            issue_rows = conn.execute(
                """
                SELECT * FROM issues
                ORDER BY repo_full_name, issue_number
                """
            ).fetchall()

        repo_cache: dict[str, dict[str, Any]] = {}
        pr_cache: dict[str, list[sqlite3.Row]] = {}
        exported_at = utc_now_iso()
        count = 0

        with output_path.open("w", encoding="utf-8") as handle:
            for issue_row in issue_rows:
                rname = str(issue_row["repo_full_name"])
                issue_num = int(issue_row["issue_number"])

                if rname not in repo_cache:
                    repo_row = conn.execute(
                        "SELECT * FROM repositories WHERE full_name = ?",
                        (rname,),
                    ).fetchone()
                    repo_cache[rname] = (
                        _serialize_repo_row(repo_row) if repo_row else {"full_name": rname}
                    )

                if rname not in pr_cache:
                    pr_cache[rname] = conn.execute(
                        "SELECT * FROM pull_requests ORDER BY repo_full_name, pr_number"
                    ).fetchall()

                comment_rows = conn.execute(
                    """
                    SELECT * FROM issue_comments
                    WHERE repo_full_name = ? AND issue_number = ?
                    ORDER BY created_at, comment_id
                    """,
                    (rname, issue_num),
                ).fetchall()

                timeline_rows = conn.execute(
                    """
                    SELECT * FROM timeline_events
                    WHERE repo_full_name = ? AND issue_number = ?
                    ORDER BY created_at, event_key
                    """,
                    (rname, issue_num),
                ).fetchall()

                timeline_pr_refs: set[tuple[str, int]] = set()
                for ev in timeline_rows:
                    src_num = ev["source_number"]
                    src_type = ev["source_type"]
                    src_repo = ev["source_repo"] or rname
                    if isinstance(src_num, int) and (
                        src_type == "pull_request" or ev["event_type"] == "connected"
                    ):
                        timeline_pr_refs.add((str(src_repo), src_num))

                related_prs: list[dict[str, Any]] = []
                for pr_row in pr_cache[rname]:
                    pr_repo = str(pr_row["repo_full_name"])
                    pr_num = int(pr_row["pr_number"])
                    closing_nums = _safe_json_int_list(pr_row["closing_issue_numbers_json"])
                    if (pr_repo == rname and issue_num in closing_nums) or (
                        (pr_repo, pr_num) in timeline_pr_refs
                    ):
                        related_prs.append(_serialize_pr_row(pr_row))

                timeline_status = str(issue_row["timeline_status"])
                missing_evidence: list[str] = []
                if timeline_status != "ok":
                    missing_evidence.append(f"timeline:{timeline_status}")
                if not repo_cache[rname].get("contributing_text"):
                    missing_evidence.append("contributing_guidelines:missing")

                bundle = {
                    "schema_version": "1.0",
                    "exported_at": exported_at,
                    "repository": repo_cache[rname],
                    "issue": _serialize_issue_row(issue_row),
                    "comments": [_serialize_comment_row(c) for c in comment_rows],
                    "timeline_events": [_serialize_timeline_row(e) for e in timeline_rows],
                    "related_pull_requests": related_prs,
                    "provenance": {
                        "repo_full_name": rname,
                        "issue_number": issue_num,
                        "source_url": issue_row["source_url"],
                        "fetched_at": issue_row["fetched_at"],
                        "observed_at": issue_row["observed_at"],
                        "timeline_status": timeline_status,
                        "missing_evidence": missing_evidence,
                    },
                }
                handle.write(json.dumps(scrub_json(bundle), ensure_ascii=False) + "\n")
                count += 1

        return count


def _safe_json_str_list(raw: Any) -> list[str]:
    if not isinstance(raw, str) or not raw:
        return []
    try:
        parsed = json.loads(raw)
    except ValueError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]


def _safe_json_int_list(raw: Any) -> list[int]:
    if not isinstance(raw, str) or not raw:
        return []
    try:
        parsed = json.loads(raw)
    except ValueError:
        return []
    if not isinstance(parsed, list):
        return []
    return [int(item) for item in parsed if isinstance(item, int)]


def _serialize_repo_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "full_name": row["full_name"],
        "owner": row["owner"],
        "name": row["name"],
        "default_branch": row["default_branch"],
        "description": sanitize_optional_text(row["description"]),
        "stars": int(row["stars"]),
        "forks": int(row["forks"]),
        "open_issues_count": int(row["open_issues_count"]),
        "language": row["language"],
        "license_spdx": row["license_spdx"],
        "is_fork": bool(row["is_fork"]),
        "parent_full_name": row["parent_full_name"],
        "has_issues": bool(row["has_issues"]),
        "contributing_text": sanitize_optional_text(row["contributing_text"]),
        "contributing_url": row["contributing_url"],
        "source_url": row["source_url"],
        "observed_at": row["observed_at"],
        "fetched_at": row["fetched_at"],
    }


def _serialize_issue_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "repo_full_name": row["repo_full_name"],
        "issue_number": int(row["issue_number"]),
        "issue_id": int(row["issue_id"]),
        "node_id": row["node_id"],
        "title": sanitize_text(str(row["title"]), max_length=2048),
        "body": sanitize_optional_text(row["body"]),
        "state": row["state"],
        "state_reason": row["state_reason"],
        "author_login": row["author_login"],
        "author_association": row["author_association"],
        "assignees": _safe_json_str_list(row["assignees_json"]),
        "labels": _safe_json_str_list(row["labels_json"]),
        "comments_count": int(row["comments_count"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "closed_at": row["closed_at"],
        "html_url": row["html_url"],
        "timeline_status": row["timeline_status"],
        "source_url": row["source_url"],
        "observed_at": row["observed_at"],
        "fetched_at": row["fetched_at"],
    }


def _serialize_comment_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "comment_id": int(row["comment_id"]),
        "issue_number": int(row["issue_number"]),
        "author_login": row["author_login"],
        "author_association": row["author_association"],
        "body": sanitize_optional_text(row["body"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "html_url": row["html_url"],
        "source_url": row["source_url"],
        "observed_at": row["observed_at"],
        "fetched_at": row["fetched_at"],
    }


def _serialize_timeline_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "event_key": row["event_key"],
        "event_type": row["event_type"],
        "actor_login": row["actor_login"],
        "commit_id": row["commit_id"],
        "source_type": row["source_type"],
        "source_number": row["source_number"],
        "source_repo": row["source_repo"],
        "created_at": row["created_at"],
        "source_url": row["source_url"],
        "observed_at": row["observed_at"],
        "fetched_at": row["fetched_at"],
    }


def _serialize_pr_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "repo_full_name": row["repo_full_name"],
        "pr_number": int(row["pr_number"]),
        "pr_id": int(row["pr_id"]),
        "node_id": row["node_id"],
        "title": sanitize_text(str(row["title"]), max_length=2048),
        "body": sanitize_optional_text(row["body"]),
        "state": row["state"],
        "draft": bool(row["draft"]),
        "merged": bool(row["merged"]),
        "merged_at": row["merged_at"],
        "author_login": row["author_login"],
        "author_association": row["author_association"],
        "labels": _safe_json_str_list(row["labels_json"]),
        "head_ref": row["head_ref"],
        "base_ref": row["base_ref"],
        "closing_issue_numbers": _safe_json_int_list(row["closing_issue_numbers_json"]),
        "changed_files": row["changed_files"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "closed_at": row["closed_at"],
        "html_url": row["html_url"],
        "source_url": row["source_url"],
        "observed_at": row["observed_at"],
        "fetched_at": row["fetched_at"],
    }


def _coerce_timeline_status(value: object) -> TimelineStatus:
    raw = str(value)
    if raw == "ok":
        return "ok"
    if raw == "missing":
        return "missing"
    if raw == "forbidden":
        return "forbidden"
    if raw == "error":
        return "error"
    return "pending"


def _row_to_repository_record(row: sqlite3.Row) -> RepositoryRecord:
    return RepositoryRecord(
        full_name=str(row["full_name"]),
        owner=str(row["owner"]),
        name=str(row["name"]),
        default_branch=row["default_branch"],
        description=sanitize_optional_text(row["description"]),
        stars=int(row["stars"]),
        forks=int(row["forks"]),
        open_issues_count=int(row["open_issues_count"]),
        language=row["language"],
        license_spdx=row["license_spdx"],
        is_fork=bool(row["is_fork"]),
        parent_full_name=row["parent_full_name"],
        has_issues=bool(row["has_issues"]),
        contributing_text=sanitize_optional_text(row["contributing_text"]),
        contributing_url=row["contributing_url"],
        source_url=str(row["source_url"]),
        observed_at=str(row["observed_at"]),
        raw_json=str(row["raw_json"]),
        fetched_at=str(row["fetched_at"]),
    )


def _row_to_issue_record(row: sqlite3.Row) -> IssueRecord:
    return IssueRecord(
        repo_full_name=str(row["repo_full_name"]),
        issue_number=int(row["issue_number"]),
        issue_id=int(row["issue_id"]),
        node_id=row["node_id"],
        title=sanitize_text(str(row["title"]), max_length=2048),
        body=sanitize_optional_text(row["body"]),
        state=str(row["state"]),
        state_reason=row["state_reason"],
        author_login=row["author_login"],
        author_association=row["author_association"],
        assignees=_safe_json_str_list(row["assignees_json"]),
        labels=_safe_json_str_list(row["labels_json"]),
        comments_count=int(row["comments_count"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        closed_at=row["closed_at"],
        html_url=row["html_url"],
        source_url=str(row["source_url"]),
        observed_at=str(row["observed_at"]),
        timeline_status=_coerce_timeline_status(row["timeline_status"]),
        raw_json=str(row["raw_json"]),
        fetched_at=str(row["fetched_at"]),
    )


def _row_to_comment_record(row: sqlite3.Row) -> IssueCommentRecord:
    return IssueCommentRecord(
        repo_full_name=str(row["repo_full_name"]),
        comment_id=int(row["comment_id"]),
        issue_number=int(row["issue_number"]),
        author_login=row["author_login"],
        author_association=row["author_association"],
        body=sanitize_optional_text(row["body"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        html_url=row["html_url"],
        source_url=str(row["source_url"]),
        observed_at=str(row["observed_at"]),
        raw_json=str(row["raw_json"]),
        fetched_at=str(row["fetched_at"]),
    )


def _row_to_timeline_record(row: sqlite3.Row) -> TimelineEventRecord:
    return TimelineEventRecord(
        repo_full_name=str(row["repo_full_name"]),
        issue_number=int(row["issue_number"]),
        event_key=str(row["event_key"]),
        event_type=str(row["event_type"]),
        actor_login=row["actor_login"],
        commit_id=row["commit_id"],
        source_type=row["source_type"],
        source_number=int(row["source_number"]) if row["source_number"] is not None else None,
        source_repo=row["source_repo"],
        created_at=row["created_at"],
        source_url=str(row["source_url"]),
        observed_at=str(row["observed_at"]),
        raw_json=str(row["raw_json"]),
        fetched_at=str(row["fetched_at"]),
    )


def _row_to_pr_record(row: sqlite3.Row) -> PullRequestRecord:
    return PullRequestRecord(
        repo_full_name=str(row["repo_full_name"]),
        pr_number=int(row["pr_number"]),
        pr_id=int(row["pr_id"]),
        node_id=row["node_id"],
        title=sanitize_text(str(row["title"]), max_length=2048),
        body=sanitize_optional_text(row["body"]),
        state=str(row["state"]),
        draft=bool(row["draft"]),
        merged=bool(row["merged"]),
        merged_at=row["merged_at"],
        author_login=row["author_login"],
        author_association=row["author_association"],
        labels=_safe_json_str_list(row["labels_json"]),
        head_ref=row["head_ref"],
        base_ref=row["base_ref"],
        closing_issue_numbers=_safe_json_int_list(row["closing_issue_numbers_json"]),
        changed_files=int(row["changed_files"]) if row["changed_files"] is not None else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        closed_at=row["closed_at"],
        html_url=row["html_url"],
        source_url=str(row["source_url"]),
        observed_at=str(row["observed_at"]),
        raw_json=str(row["raw_json"]),
        fetched_at=str(row["fetched_at"]),
    )
