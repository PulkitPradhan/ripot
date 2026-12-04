"""Integration tests for `GitHubCollector` using `respx` mocks and SQLite."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr

from ripot.github.client import GitHubAPIError, GitHubClient, GitHubClientError
from ripot.github.collector import GitHubCollector, parse_repo_slug
from ripot.storage.sqlite import SQLiteStore


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def test_parse_repo_slug_validation() -> None:
    """`parse_repo_slug` validates `OWNER/REPO` and rejects traversal/malformed inputs."""
    assert parse_repo_slug("acme/widget") == ("acme", "widget")
    assert parse_repo_slug(" org_1/my.repo-2 ") == ("org_1", "my.repo-2")
    for bad in ("", "acme", "acme/widget/extra", "../secret", "acme/..", ". /repo"):
        with pytest.raises(ValueError):
            parse_repo_slug(bad)


@pytest.mark.asyncio
async def test_collector_pagination_pr_filtering_missing_evidence_and_idempotency(
    tmp_path: Path,
) -> None:
    """End-to-end collection handles pagination, PR filtering, missing evidence, and re-runs."""
    db_path = tmp_path / "collector.sqlite3"
    jsonl_path = tmp_path / "bundle.jsonl"

    repo_payload = {
        "full_name": "acme/widget",
        "private": False,
        "id": 2323,
        "name": "widget",
        "owner": {"login": "acme"},
        "default_branch": "main",
        "description": "Test\x00 repo",
        "stargazers_count": 120,
        "forks_count": 12,
        "open_issues_count": 4,
        "language": "Python",
        "license": {"spdx_id": "Apache-2.0"},
        "fork": False,
        "has_issues": True,
    }

    page1_items = [
        # PR returned on /issues endpoint -> MUST be skipped
        {
            "id": 9001,
            "number": 50,
            "title": "PR disguised as issue",
            "state": "open",
            "pull_request": {"url": "https://api.github.com/repos/acme/widget/pulls/50"},
        },
        # Issue #1 with null author ([ghost]), normal timeline + cross-referenced PR
        {
            "id": 1001,
            "number": 1,
            "node_id": "I_1",
            "title": "Crash on\x00 startup",
            "body": "Logs\x07 attached",
            "state": "closed",
            "state_reason": "completed",
            "user": None,
            "author_association": "NONE",
            "assignees": [{"login": "maintainer"}],
            "labels": [{"name": "bug"}],
            "comments": 1,
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-02T00:00:00Z",
            "closed_at": "2026-01-02T00:00:00Z",
            "html_url": "https://github.com/acme/widget/issues/1",
        },
    ]

    page2_items = [
        # Issue #2 whose timeline returns 410 Gone and cross-repo PR returns 404
        {
            "id": 1002,
            "number": 2,
            "node_id": "I_2",
            "title": "Feature request",
            "body": "Please support X",
            "state": "open",
            "user": {"login": "reporter"},
            "author_association": "CONTRIBUTOR",
            "assignees": [],
            "labels": [{"name": "enhancement"}],
            "comments": 0,
            "created_at": "2026-01-03T00:00:00Z",
            "updated_at": "2026-01-03T00:00:00Z",
            "html_url": "https://github.com/acme/widget/issues/2",
        }
    ]

    issue1_comments = [
        {
            "id": 3001,
            "user": None,
            "author_association": "NONE",
            "body": "Me too!\x00",
            "created_at": "2026-01-01T01:00:00Z",
            "updated_at": "2026-01-01T01:00:00Z",
            "html_url": "https://github.com/acme/widget/issues/1#issuecomment-3001",
        }
    ]

    issue1_timeline = [
        {
            "event": "cross-referenced",
            "actor": {"login": "dev1"},
            "created_at": "2026-01-01T02:00:00Z",
            "source": {
                "type": "issue",
                "issue": {
                    "number": 55,
                    "pull_request": {"url": "https://api.github.com/repos/acme/widget/pulls/55"},
                    "repository": {"full_name": "acme/widget"},
                },
            },
        },
        {
            "event": "cross-referenced",
            "actor": None,
            "created_at": "2026-01-01T03:00:00Z",
            "source": {
                "type": "issue",
                "issue": {
                    "number": 99,
                    "pull_request": {"url": "https://api.github.com/repos/other/fork/pulls/99"},
                    "repository": {"full_name": "other/fork"},
                },
            },
        },
        {
            "id": 888,
            "event": "closed",
            "actor": {"login": "maintainer"},
            "commit_id": "abc123",
            "created_at": "2026-01-02T00:00:00Z",
        },
    ]

    pr55_payload = {
        "id": 5500,
        "number": 55,
        "node_id": "PR_55",
        "title": "Fix startup crash",
        "body": "Fixes #1",
        "state": "closed",
        "draft": False,
        "merged": True,
        "merged_at": "2026-01-02T00:00:00Z",
        "user": {"login": "dev1"},
        "author_association": "MEMBER",
        "labels": [{"name": "fix"}],
        "head": {"ref": "fix-startup"},
        "base": {"ref": "main", "repo": {"full_name": "acme/widget", "private": False}},
        "changed_files": 3,
        "created_at": "2026-01-01T02:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
        "closed_at": "2026-01-02T00:00:00Z",
        "html_url": "https://github.com/acme/widget/pull/55",
    }

    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/widget").mock(
            return_value=httpx.Response(200, json=repo_payload)
        )
        # CONTRIBUTING.md -> 404, .github/CONTRIBUTING.md -> 200
        mock_router.get("https://api.github.com/repos/acme/widget/contents/CONTRIBUTING.md").mock(
            return_value=httpx.Response(404)
        )
        mock_router.get(
            "https://api.github.com/repos/acme/widget/contents/.github/CONTRIBUTING.md"
        ).mock(
            return_value=httpx.Response(
                200,
                json={
                    "encoding": "base64",
                    "content": _b64("Run pytest\x00 before PR."),
                    "html_url": "https://github.com/acme/widget/blob/main/.github/CONTRIBUTING.md",
                },
            )
        )

        # Issues pagination
        mock_router.get(
            "https://api.github.com/repos/acme/widget/issues",
            params__contains={"state": "all"},
        ).mock(
            return_value=httpx.Response(
                200,
                json=page1_items,
                headers={
                    "Link": '<https://api.github.com/repositories/2323/issues?page=2>; rel="next"'
                },
            )
        )
        mock_router.get("https://api.github.com/repositories/2323/issues?page=2").mock(
            return_value=httpx.Response(200, json=page2_items)
        )

        # Issue #1 comments & timeline
        def comment_handler(request: httpx.Request) -> httpx.Response:
            if request.headers.get("If-None-Match") == '"comments-v1"':
                return httpx.Response(304)
            return httpx.Response(200, json=issue1_comments, headers={"ETag": '"comments-v1"'})

        mock_router.get("https://api.github.com/repos/acme/widget/issues/1/comments").mock(
            side_effect=comment_handler
        )
        mock_router.get("https://api.github.com/repos/acme/widget/issues/1/timeline").mock(
            return_value=httpx.Response(200, json=issue1_timeline)
        )

        # Issue #2 comments (empty) & timeline (410 Gone)
        mock_router.get("https://api.github.com/repos/acme/widget/issues/2/comments").mock(
            return_value=httpx.Response(200, json=[])
        )
        mock_router.get("https://api.github.com/repos/acme/widget/issues/2/timeline").mock(
            return_value=httpx.Response(410, text="Gone")
        )

        # The valid PR stays available, but the external private issue is discarded.
        mock_router.get("https://api.github.com/repos/acme/widget/pulls/55").mock(
            return_value=httpx.Response(200, json=pr55_payload)
        )
        mock_router.get("https://api.github.com/repos/other/fork").mock(
            return_value=httpx.Response(200, json={"full_name": "other/fork", "private": True})
        )
        private_pr = mock_router.get("https://api.github.com/repos/other/fork/pulls/99").mock(
            return_value=httpx.Response(200, json={"body": "SYNTHETIC PRIVATE PR"})
        )

        with SQLiteStore(db_path) as store:
            async with GitHubClient(
                token=SecretStr("ghp_test_token_123456"),
                cache_store=store,
                concurrency=3,
            ) as client:
                collector = GitHubCollector(client=client, store=store, concurrency=3)
                summary1 = await collector.collect_repository("acme/widget", limit=5, state="all")

                assert summary1.issues_saved == 2
                assert summary1.prs_skipped_from_issues_endpoint == 1
                assert summary1.comments_saved == 1
                assert summary1.timeline_events_saved == 2
                assert summary1.related_prs_saved == 1
                assert not private_pr.called
                # Issue #2 timeline 410 and one restricted cross-reference.
                assert summary1.errors_handled == 2

                # Re-run collection (idempotent deduplication + ETag 304 cache hit on comments)
                summary2 = await collector.collect_repository(
                    "acme/widget", limit=5, state="all", resume=False
                )
                assert summary2.issues_saved == 2
                assert summary2.cache_hits >= 1

            assert store.count_rows("repositories") == 1
            assert store.count_rows("issues") == 2
            assert store.count_rows("issue_comments") == 1
            assert store.count_rows("timeline_events") == 2
            assert store.count_rows("pull_requests") == 1

            exported = store.export_jsonl(jsonl_path, repo_full_name="acme/widget")
            assert exported == 2

    bundles = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(bundles) == 2

    b1, b2 = bundles[0], bundles[1]
    assert b1["repository"]["contributing_text"] == "Run pytest before PR."
    assert b1["issue"]["issue_number"] == 1
    assert b1["issue"]["author_login"] == "[ghost]"
    assert "\x00" not in b1["issue"]["title"]
    assert "\x07" not in b1["issue"]["body"]
    assert b1["comments"][0]["author_login"] == "[ghost]"
    assert len(b1["related_pull_requests"]) == 1
    assert b1["related_pull_requests"][0]["pr_number"] == 55
    assert b1["provenance"]["missing_evidence"] == []

    assert b2["issue"]["issue_number"] == 2
    assert b2["provenance"]["timeline_status"] == "missing"
    assert "timeline:missing" in b2["provenance"]["missing_evidence"]


@pytest.mark.asyncio
async def test_collector_resumable_runs_and_missing_contributing(tmp_path: Path) -> None:
    """Interrupted runs resume from `last_page + 1` unless `resume=False`."""
    db_path = tmp_path / "resume.sqlite3"
    repo_payload = {
        "full_name": "acme/resume-repo",
        "private": False,
        "name": "resume-repo",
        "owner": {"login": "acme"},
        "default_branch": "main",
    }
    issue1 = {
        "id": 11,
        "number": 1,
        "title": "Issue 1",
        "state": "open",
        "user": {"login": "u1"},
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
    }
    issue2 = {
        "id": 12,
        "number": 2,
        "title": "Issue 2",
        "state": "open",
        "user": {"login": "u2"},
        "created_at": "2026-01-02T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
    }

    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/resume-repo").mock(
            return_value=httpx.Response(200, json=repo_payload)
        )
        # All 3 CONTRIBUTING candidates return 404
        for cpath in ("CONTRIBUTING.md", ".github/CONTRIBUTING.md", "docs/CONTRIBUTING.md"):
            mock_router.get(f"https://api.github.com/repos/acme/resume-repo/contents/{cpath}").mock(
                return_value=httpx.Response(404)
            )

        page2_attempts = 0

        def resume_issues_handler(request: httpx.Request) -> httpx.Response:
            nonlocal page2_attempts
            if request.url.params.get("page") == "2":
                page2_attempts += 1
                if page2_attempts == 1:
                    return httpx.Response(401, text="Unauthorized")
                return httpx.Response(200, json=[issue2])
            return httpx.Response(
                200,
                json=[issue1],
                headers={
                    "Link": (
                        '<https://api.github.com/repos/acme/resume-repo/issues?page=2>; rel="next"'
                    )
                },
            )

        mock_router.get("https://api.github.com/repos/acme/resume-repo/issues").mock(
            side_effect=resume_issues_handler
        )

        for num in (1, 2):
            mock_router.get(
                f"https://api.github.com/repos/acme/resume-repo/issues/{num}/comments"
            ).mock(return_value=httpx.Response(200, json=[]))
            mock_router.get(
                f"https://api.github.com/repos/acme/resume-repo/issues/{num}/timeline"
            ).mock(return_value=httpx.Response(403, text="Forbidden"))

        with SQLiteStore(db_path) as store:
            async with GitHubClient(max_attempts=1) as client:
                collector = GitHubCollector(client=client, store=store)
                with pytest.raises(GitHubAPIError):
                    await collector.collect_repository("acme/resume-repo", limit=5, state="open")

                incomplete = store.get_latest_incomplete_run(
                    repo_full_name="acme/resume-repo", state_filter="open"
                )
                assert incomplete is not None
                assert incomplete.status == "failed"
                assert incomplete.last_page == 1
                assert incomplete.issues_collected == 1

                # Resume run: starts at page 2 and completes cleanly
                resumed = await collector.collect_repository(
                    "acme/resume-repo", limit=5, state="open", resume=True
                )
                assert resumed.run_id == incomplete.run_id
                assert resumed.resumed_from_page == 2
                assert resumed.issues_saved == 1
                assert store.count_rows("issues") == 2
                assert (
                    store.get_latest_incomplete_run(
                        repo_full_name="acme/resume-repo", state_filter="open"
                    )
                    is None
                )


@pytest.mark.asyncio
async def test_collector_optional_graphql_closing_issues(tmp_path: Path) -> None:
    """`include_graphql=True` discovers linked PRs via `closingIssuesReferences`."""
    db_path = tmp_path / "gql_collect.sqlite3"

    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/gql").mock(
            return_value=httpx.Response(
                200,
                json={
                    "full_name": "acme/gql",
                    "private": False,
                    "name": "gql",
                    "owner": {"login": "acme"},
                },
            )
        )
        for cpath in ("CONTRIBUTING.md", ".github/CONTRIBUTING.md", "docs/CONTRIBUTING.md"):
            mock_router.get(f"https://api.github.com/repos/acme/gql/contents/{cpath}").mock(
                return_value=httpx.Response(404)
            )
        mock_router.get("https://api.github.com/repos/acme/gql/issues").mock(
            return_value=httpx.Response(
                200,
                json=[{"id": 7, "number": 7, "title": "Issue 7", "state": "closed"}],
            )
        )
        mock_router.get("https://api.github.com/repos/acme/gql/issues/7/comments").mock(
            return_value=httpx.Response(200, json=[])
        )
        mock_router.get("https://api.github.com/repos/acme/gql/issues/7/timeline").mock(
            return_value=httpx.Response(200, json=[])
        )
        mock_router.post("https://api.github.com/graphql").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": {
                        "repository": {
                            "nameWithOwner": "acme/gql",
                            "visibility": "PUBLIC",
                            "pullRequests": {
                                "pageInfo": {"hasNextPage": False, "endCursor": None},
                                "nodes": [
                                    {
                                        "number": 70,
                                        "databaseId": 7000,
                                        "id": "PR_70",
                                        "url": "https://github.com/acme/gql/pull/70",
                                        "state": "MERGED",
                                        "isDraft": False,
                                        "merged": True,
                                        "mergedAt": "2026-01-05T00:00:00Z",
                                        "title": "Close #7",
                                        "body": "Closes #7",
                                        "author": {"login": "gql_dev"},
                                        "authorAssociation": "MEMBER",
                                        "headRefName": "fix-7",
                                        "baseRefName": "main",
                                        "changedFiles": 1,
                                        "createdAt": "2026-01-04T00:00:00Z",
                                        "updatedAt": "2026-01-05T00:00:00Z",
                                        "closedAt": "2026-01-05T00:00:00Z",
                                        "labels": {"nodes": [{"name": "bugfix"}]},
                                        "closingIssuesReferences": {
                                            "nodes": [
                                                {
                                                    "number": 7,
                                                    "repository": {
                                                        "nameWithOwner": "acme/gql",
                                                        "visibility": "PUBLIC",
                                                    },
                                                },
                                                {
                                                    "number": 123,
                                                    "repository": {
                                                        "nameWithOwner": "other/restricted",
                                                        "visibility": "PRIVATE",
                                                    },
                                                },
                                            ]
                                        },
                                    }
                                ],
                            },
                        }
                    }
                },
            )
        )

        with SQLiteStore(db_path) as store:
            async with GitHubClient() as client:
                collector = GitHubCollector(client=client, store=store, include_graphql=True)
                summary = await collector.collect_repository("acme/gql", limit=5)
                assert summary.issues_saved == 1
                assert summary.related_prs_saved == 1
                assert store.count_rows("pull_requests") == 1


@pytest.mark.asyncio
async def test_collector_resume_preserves_per_page_and_recovers_timeline_prs(
    tmp_path: Path,
) -> None:
    """Resume keeps `per_page` constant for `limit=25` and fetches PRs discovered in Run 1."""
    db_path = tmp_path / "resume_per_page.sqlite3"
    observed_per_pages: list[tuple[str | None, str | None]] = []
    page2_attempts = 0

    def _make_issue(num: int) -> dict[str, object]:
        return {
            "id": 1000 + num,
            "number": num,
            "title": f"Issue {num}",
            "state": "open",
            "user": {"login": f"user{num}"},
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        }

    page1_issues = [_make_issue(n) for n in range(1, 16)]  # 15 issues on page 1
    page2_issues = [_make_issue(n) for n in range(16, 30)]  # 14 issues on page 2

    def issues_handler(request: httpx.Request) -> httpx.Response:
        nonlocal page2_attempts
        observed_per_pages.append(
            (request.url.params.get("page"), request.url.params.get("per_page"))
        )
        if request.url.params.get("page") == "2":
            page2_attempts += 1
            if page2_attempts == 1:
                return httpx.Response(401, text="Interrupted on page 2")
            return httpx.Response(200, json=page2_issues)
        return httpx.Response(
            200,
            json=page1_issues,
            headers={
                "Link": (
                    '<https://api.github.com/repos/acme/big/issues?page=2&per_page=25>; rel="next"'
                )
            },
        )

    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/big").mock(
            return_value=httpx.Response(
                200,
                json={
                    "full_name": "acme/big",
                    "private": False,
                    "name": "big",
                    "owner": {"login": "acme"},
                },
            )
        )
        for cpath in ("CONTRIBUTING.md", ".github/CONTRIBUTING.md", "docs/CONTRIBUTING.md"):
            mock_router.get(f"https://api.github.com/repos/acme/big/contents/{cpath}").mock(
                return_value=httpx.Response(404)
            )
        mock_router.get("https://api.github.com/repos/acme/big/issues").mock(
            side_effect=issues_handler
        )

        for num in range(1, 30):
            mock_router.get(f"https://api.github.com/repos/acme/big/issues/{num}/comments").mock(
                return_value=httpx.Response(200, json=[])
            )
            if num == 1:
                # Issue #1 on page 1 discovers PR #500
                mock_router.get("https://api.github.com/repos/acme/big/issues/1/timeline").mock(
                    return_value=httpx.Response(
                        200,
                        json=[
                            {
                                "event": "cross-referenced",
                                "actor": {"login": "dev"},
                                "created_at": "2026-01-01T01:00:00Z",
                                "source": {
                                    "type": "issue",
                                    "issue": {
                                        "number": 500,
                                        "pull_request": {
                                            "url": "https://api.github.com/repos/acme/big/pulls/500"
                                        },
                                        "repository": {"full_name": "acme/big"},
                                    },
                                },
                            }
                        ],
                    )
                )
            else:
                mock_router.get(
                    f"https://api.github.com/repos/acme/big/issues/{num}/timeline"
                ).mock(return_value=httpx.Response(200, json=[]))

        mock_router.get("https://api.github.com/repos/acme/big/pulls/500").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": 5000,
                    "number": 500,
                    "base": {"repo": {"full_name": "acme/big", "private": False}},
                    "title": "Fix #1",
                    "state": "closed",
                    "merged": True,
                    "user": {"login": "dev"},
                },
            )
        )

        with SQLiteStore(db_path) as store:
            async with GitHubClient(max_attempts=1) as client:
                collector = GitHubCollector(client=client, store=store)
                with pytest.raises(GitHubAPIError):
                    await collector.collect_repository("acme/big", limit=25, state="open")

                assert store.count_rows("issues") == 15
                assert store.count_rows("pull_requests") == 0

                resumed = await collector.collect_repository(
                    "acme/big", limit=25, state="open", resume=True
                )
                assert resumed.resumed_from_page == 2
                assert resumed.issues_saved == 10
                assert resumed.related_prs_saved == 1
                assert store.count_rows("issues") == 25
                assert store.count_rows("pull_requests") == 1

    # Both Run 1 page 1 and Run 2 page 2 used per_page=25
    assert observed_per_pages[0] == (None, "25")
    assert observed_per_pages[1][0] == "2"
    assert observed_per_pages[2] == ("2", "25")


@pytest.mark.asyncio
async def test_collector_renamed_repo_updates_summary_and_export(tmp_path: Path) -> None:
    """Renamed-repo responses update `summary.repo`, `collection_runs`, and JSONL export."""
    db_path = tmp_path / "renamed.sqlite3"
    export_path = tmp_path / "renamed.jsonl"

    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get("https://api.github.com/repos/old-org/old-name").mock(
            return_value=httpx.Response(
                200,
                json={
                    "full_name": "new-org/new-name",
                    "private": False,
                    "name": "new-name",
                    "owner": {"login": "new-org"},
                },
            )
        )
        for cpath in ("CONTRIBUTING.md", ".github/CONTRIBUTING.md", "docs/CONTRIBUTING.md"):
            mock_router.get(f"https://api.github.com/repos/new-org/new-name/contents/{cpath}").mock(
                return_value=httpx.Response(404)
            )
        mock_router.get("https://api.github.com/repos/new-org/new-name/issues").mock(
            return_value=httpx.Response(
                200,
                json=[{"id": 1, "number": 1, "title": "Moved repo issue", "state": "open"}],
            )
        )
        mock_router.get("https://api.github.com/repos/new-org/new-name/issues/1/comments").mock(
            return_value=httpx.Response(200, json=[])
        )
        mock_router.get("https://api.github.com/repos/new-org/new-name/issues/1/timeline").mock(
            return_value=httpx.Response(200, json=[])
        )

        with SQLiteStore(db_path) as store:
            async with GitHubClient() as client:
                collector = GitHubCollector(client=client, store=store)
                summary = await collector.collect_repository("old-org/old-name", limit=5)
                assert summary.repo == "new-org/new-name"

            run_row = store.connection.execute(
                "SELECT repo_full_name FROM collection_runs WHERE run_id = ?",
                (summary.run_id,),
            ).fetchone()
            assert run_row is not None
            assert run_row["repo_full_name"] == "new-org/new-name"

            exported = store.export_jsonl(export_path, repo_full_name=summary.repo)
            assert exported == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "visibility", [{"private": True}, {"private": False, "visibility": "internal"}, {}]
)
async def test_nonpublic_repo_cannot_create_collection_records(
    tmp_path: Path, visibility: dict[str, object]
) -> None:
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/unavailable").mock(
            return_value=httpx.Response(200, json={"full_name": "acme/unavailable", **visibility})
        )
        with SQLiteStore(tmp_path / "public.sqlite3") as store:
            async with GitHubClient(cache_store=store) as client:
                collector = GitHubCollector(client=client, store=store)
                with pytest.raises(GitHubClientError, match="public repositories"):
                    await collector.collect_repository("acme/unavailable")
            for table in ("repositories", "issues", "collection_runs", "http_cache"):
                assert store.count_rows(table) == 0
