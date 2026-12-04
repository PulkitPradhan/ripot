"""Unit tests for `SQLiteStore` persistence, caching, and JSONL export."""

from __future__ import annotations

import json
from pathlib import Path

from ripot.github.models import (
    IssueCommentRecord,
    IssueRecord,
    PullRequestRecord,
    RepositoryRecord,
    TimelineEventRecord,
    parse_timeline_event,
)
from ripot.storage.sqlite import SQLiteStore


def _make_repo(full_name: str = "acme/widget") -> RepositoryRecord:
    owner, name = full_name.split("/", 1)
    return RepositoryRecord(
        full_name=full_name,
        owner=owner,
        name=name,
        default_branch="main",
        description="Widget library",
        stars=42,
        forks=5,
        open_issues_count=3,
        language="Python",
        license_spdx="MIT",
        contributing_text="Please run pytest.",
        contributing_url=f"https://github.com/{full_name}/blob/main/CONTRIBUTING.md",
        source_url=f"https://api.github.com/repos/{full_name}",
        observed_at="2026-01-01T00:00:00+00:00",
        raw_json='{"full_name":"acme/widget"}',
        fetched_at="2026-01-01T00:00:00+00:00",
    )


def test_sqlite_wal_foreign_keys_and_migrations(tmp_path: Path) -> None:
    """SQLiteStore enables WAL mode, foreign keys, and idempotent schema migrations."""
    db_path = tmp_path / "nested" / "ripot.sqlite3"
    with SQLiteStore(db_path) as store:
        journal = store.connection.execute("PRAGMA journal_mode;").fetchone()[0]
        fk = store.connection.execute("PRAGMA foreign_keys;").fetchone()[0]
        versions = store.connection.execute("SELECT version FROM schema_migrations").fetchall()
        assert str(journal).lower() == "wal"
        assert int(fk) == 1
        assert [int(r["version"]) for r in versions] == [1, 2]

        # Re-initializing must be a clean no-op
        store.initialize()
        versions_after = store.connection.execute(
            "SELECT version FROM schema_migrations"
        ).fetchall()
        assert [int(r["version"]) for r in versions_after] == [1, 2]


def test_http_cache_roundtrip_and_scrubbing(tmp_path: Path) -> None:
    """`http_cache` stores metadata cleanly and scrubs any accidental secret in URL."""
    with SQLiteStore(tmp_path / "cache.sqlite3") as store:
        store.put_http_cache(
            cache_key="k1",
            url="https://api.github.com/repos/acme/widget?token=ghp_1234567890abcdef",
            etag='"abc"',
            last_modified="Wed, 01 Jan 2026 00:00:00 GMT",
            status_code=200,
            body_json='{"ok": true}',
            fetched_at="2026-01-01T00:00:00+00:00",
        )
        cached = store.get_http_cache("k1")
        assert cached is not None
        assert cached.etag == '"abc"'
        assert cached.status_code == 200
        assert "ghp_1234567890abcdef" not in cached.url

        store.touch_http_cache(
            "k1",
            etag='"def"',
            fetched_at="2026-01-02T00:00:00+00:00",
        )
        updated = store.get_http_cache("k1")
        assert updated is not None
        assert updated.etag == '"def"'
        assert updated.last_modified == "Wed, 01 Jan 2026 00:00:00 GMT"
        assert updated.fetched_at == "2026-01-02T00:00:00+00:00"


def test_idempotent_upserts_and_jsonl_export(tmp_path: Path) -> None:
    """Upserts deduplicate cleanly and `export_jsonl` produces joined issue bundles."""
    db_path = tmp_path / "store.sqlite3"
    export_path = tmp_path / "exports" / "issues.jsonl"

    with SQLiteStore(db_path) as store:
        store.upsert_repository(_make_repo("acme/widget"))
        store.upsert_repository(_make_repo("acme/widget"))
        assert store.count_rows("repositories") == 1

        issue = IssueRecord(
            repo_full_name="acme/widget",
            issue_number=10,
            issue_id=10010,
            title="Bug\x00 report",
            body="Steps\x07 to reproduce",
            state="closed",
            state_reason="completed",
            author_login="[ghost]",
            labels=["bug"],
            comments_count=1,
            created_at="2026-01-01T10:00:00Z",
            updated_at="2026-01-02T10:00:00Z",
            closed_at="2026-01-02T10:00:00Z",
            html_url="https://github.com/acme/widget/issues/10",
            source_url="https://api.github.com/repos/acme/widget/issues",
            observed_at="2026-01-02T12:00:00+00:00",
            timeline_status="ok",
            raw_json='{"number":10}',
            fetched_at="2026-01-02T12:00:00+00:00",
        )
        store.upsert_issue(issue)
        store.upsert_issue(issue)
        assert store.count_rows("issues") == 1

        comment = IssueCommentRecord(
            repo_full_name="acme/widget",
            comment_id=501,
            issue_number=10,
            author_login="alice",
            body="Confirmed\x00!",
            created_at="2026-01-01T11:00:00Z",
            source_url="https://api.github.com/repos/acme/widget/issues/10/comments",
            observed_at="2026-01-02T12:00:00+00:00",
            raw_json='{"id":501}',
            fetched_at="2026-01-02T12:00:00+00:00",
        )
        store.upsert_issue_comment(comment)
        store.upsert_issue_comment(comment)
        assert store.count_rows("issue_comments") == 1

        # Timeline event without `id` uses deterministic hash key and deduplicates
        ev = parse_timeline_event(
            {
                "event": "cross-referenced",
                "actor": {"login": "bob"},
                "created_at": "2026-01-01T12:00:00Z",
                "source": {
                    "type": "issue",
                    "issue": {
                        "number": 25,
                        "pull_request": {
                            "url": "https://api.github.com/repos/acme/widget/pulls/25"
                        },
                        "repository": {"full_name": "acme/widget"},
                    },
                },
            },
            repo_full_name="acme/widget",
            issue_number=10,
            source_url="https://api.github.com/repos/acme/widget/issues/10/timeline",
            fetched_at="2026-01-02T12:00:00+00:00",
        )
        store.upsert_timeline_event(ev)
        store.upsert_timeline_event(ev)
        assert store.count_rows("timeline_events") == 1

        # Upsert PR twice with different closing issue numbers -> merged cleanly
        pr1 = PullRequestRecord(
            repo_full_name="acme/widget",
            pr_number=25,
            pr_id=2025,
            title="Fix bug",
            state="closed",
            merged=True,
            author_login="bob",
            closing_issue_numbers=[10],
            changed_files=2,
            source_url="https://api.github.com/repos/acme/widget/pulls/25",
            observed_at="2026-01-02T12:00:00+00:00",
            raw_json='{"number":25}',
            fetched_at="2026-01-02T12:00:00+00:00",
        )
        store.upsert_pull_request(pr1)
        pr2 = pr1.model_copy(update={"closing_issue_numbers": [11]})
        store.upsert_pull_request(pr2)
        assert store.count_rows("pull_requests") == 1

        exported = store.export_jsonl(export_path, repo_full_name="acme/widget")
        assert exported == 1

    lines = export_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    bundle = json.loads(lines[0])
    assert bundle["repository"]["full_name"] == "acme/widget"
    assert bundle["issue"]["issue_number"] == 10
    assert bundle["issue"]["author_login"] == "[ghost]"
    assert "\x00" not in bundle["issue"]["title"]
    assert "\x07" not in bundle["issue"]["body"]
    assert len(bundle["comments"]) == 1
    assert len(bundle["timeline_events"]) == 1
    assert len(bundle["related_pull_requests"]) == 1
    assert bundle["related_pull_requests"][0]["closing_issue_numbers"] == [10, 11]
    assert bundle["provenance"]["missing_evidence"] == []


def test_collection_runs_audit_and_secret_scrubbing(tmp_path: Path) -> None:
    """`collection_runs` tracks progress and scrubs secrets from failure messages."""
    with SQLiteStore(tmp_path / "runs.sqlite3") as store:
        run = store.create_collection_run(repo_full_name="acme/widget", state_filter="open")
        assert (
            store.get_latest_incomplete_run(repo_full_name="acme/widget", state_filter="open")
            is not None
        )

        store.update_collection_run_progress(run.run_id, last_page=2, issues_collected=20)
        store.fail_collection_run(
            run.run_id,
            error_message="Request failed Authorization: Bearer ghp_secret1234567890",
        )
        failed = store.get_latest_incomplete_run(repo_full_name="acme/widget", state_filter="open")
        assert failed is not None
        assert failed.status == "failed"
        assert failed.last_page == 2
        assert failed.error_message is not None
        assert "ghp_secret1234567890" not in failed.error_message

        store.complete_collection_run(run.run_id, last_page=3, issues_collected=25)
        assert (
            store.get_latest_incomplete_run(repo_full_name="acme/widget", state_filter="open")
            is None
        )


def test_timeline_event_record_validation(tmp_path: Path) -> None:
    """Direct TimelineEventRecord insertion works with composite primary key."""
    with SQLiteStore(tmp_path / "tl.sqlite3") as store:
        store.upsert_repository(_make_repo("acme/widget"))
        store.upsert_issue(
            IssueRecord(
                repo_full_name="acme/widget",
                issue_number=1,
                issue_id=1,
                title="Issue 1",
                state="open",
                source_url="https://api.github.com/repos/acme/widget/issues",
                observed_at="2026-01-01T00:00:00Z",
                raw_json="{}",
                fetched_at="2026-01-01T00:00:00Z",
            )
        )
        store.upsert_timeline_event(
            TimelineEventRecord(
                repo_full_name="acme/widget",
                issue_number=1,
                event_key="id:99",
                event_type="closed",
                actor_login="[ghost]",
                commit_id="deadbeef",
                source_url="https://api.github.com/repos/acme/widget/issues/1/timeline",
                observed_at="2026-01-01T00:00:00Z",
                raw_json="{}",
                fetched_at="2026-01-01T00:00:00Z",
            )
        )
        assert store.count_rows("timeline_events") == 1


def test_persistence_redacts_nested_credentials_and_preserves_references(tmp_path: Path) -> None:
    source = "https://github.com/acme/widget/issues/10"
    with SQLiteStore(tmp_path / "data.sqlite3") as store:
        store.upsert_repository(
            _make_repo().model_copy(
                update={
                    "raw_json": json.dumps(
                        {"nested": [{"Authorization": "fictional credential", "source": source}]}
                    ),
                    "contributing_text": 'Password: "fictional credential"',
                }
            )
        )
        row = store.connection.execute("SELECT * FROM repositories").fetchone()
        assert "fictional credential" not in row["contributing_text"]
        assert json.loads(row["raw_json"]) == {
            "nested": [{"Authorization": "[REDACTED]", "source": source}]
        }


def test_cache_minimizes_profile_fields_and_redacts_validator(tmp_path: Path) -> None:
    secret = "ghp_" + "FictionalPlaceholder123456789"
    with SQLiteStore(tmp_path / "data.sqlite3") as store:
        store.put_http_cache(
            cache_key="test",
            url="https://api.github.com/repos/acme/widget/issues",
            etag=f'"{secret}"',
            last_modified=None,
            status_code=200,
            body_json=json.dumps([{"user": {"login": "alice", "email": "alice@example.invalid"}}]),
        )
        cached = store.get_http_cache("test")
        assert cached is not None
        assert cached.etag is None
        assert json.loads(cached.body_json) == [{"user": {"login": "alice"}}]
