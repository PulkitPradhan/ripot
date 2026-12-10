"""Unit tests for bounded GH Archive streaming and SWE-bench semantic adapter."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import httpx
import pytest
import respx

from ripot.datasets.schema import ClassificationLabel
from ripot.discovery.sources import (
    GHARCHIVE_BASE_URL,
    GHArchiveEventSample,
    GHArchiveFetchError,
    SWEBenchSemanticPair,
    fetch_gharchive_sample,
    parse_swebench_record,
    validate_gharchive_hour_slug,
)


def test_validate_gharchive_hour_slug() -> None:
    """Hour slug validator accepts valid `YYYY-MM-DD-H` and rejects invalid/padded inputs."""
    assert validate_gharchive_hour_slug("2026-01-15-0") == "2026-01-15-0"
    assert validate_gharchive_hour_slug("2026-01-15-23") == "2026-01-15-23"

    for bad in ("2026-01-15-24", "2026-01-15-09", "2026-02-30-5", "../etc/passwd"):
        with pytest.raises(ValueError):
            validate_gharchive_hour_slug(bad)


def test_fetch_gharchive_sample_streams_filters_and_caps_at_limit(tmp_path: Path) -> None:
    """Streaming GH Archive adapter filters event types, sanitizes text, and caps at `limit`."""
    ndjson_lines = [
        json.dumps(
            {
                "id": "e1",
                "type": "WatchEvent",
                "repo": {"name": "acme/ignored"},
                "actor": {"login": "watcher"},
                "created_at": "2026-01-15T09:00:00Z",
                "payload": {"action": "started"},
            }
        ),
        json.dumps(
            {
                "id": "e2",
                "type": "IssuesEvent",
                "repo": {"name": "acme/demo"},
                "actor": {"login": "alice"},
                "created_at": "2026-01-15T09:01:00Z",
                "payload": {
                    "action": "opened",
                    "issue": {
                        "number": 42,
                        "title": "Bug\x00 title",
                        "body": "Crash\x07 details",
                        "html_url": "https://github.com/acme/demo/issues/42",
                    },
                },
            }
        ),
        json.dumps(
            {
                "id": "e3",
                "type": "IssueCommentEvent",
                "repo": {"name": "acme/demo"},
                "actor": {"login": "bob"},
                "created_at": "2026-01-15T09:02:00Z",
                "payload": {
                    "action": "created",
                    "issue": {"number": 42, "title": "Bug title"},
                    "comment": {
                        "body": "Reproduced!",
                        "html_url": "https://github.com/acme/demo/issues/42?access_token=fictional#issuecomment-1",
                    },
                },
            }
        ),
        json.dumps(
            {
                "id": "e4",
                "type": "PullRequestEvent",
                "repo": {"name": "acme/demo"},
                "actor": {"login": "carol"},
                "created_at": "2026-01-15T09:03:00Z",
                "payload": {
                    "action": "opened",
                    "number": 99,
                    "pull_request": {
                        "number": 99,
                        "title": "Fix bug",
                        "body": "Fixes #42",
                        "html_url": "https://github.com/acme/demo/pull/99",
                    },
                },
            }
        ),
    ]
    gz_bytes = gzip.compress(("\n".join(ndjson_lines) + "\n").encode("utf-8"))
    output_path = tmp_path / "gharchive_sample.jsonl"

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(f"{GHARCHIVE_BASE_URL}/2026-01-15-9.json.gz").mock(
            return_value=httpx.Response(200, content=gz_bytes)
        )
        summary = fetch_gharchive_sample("2026-01-15-9", output_path, limit=2)

    assert summary.events_saved == 2
    assert summary.limit == 2
    assert summary.counts_by_type == {"IssueCommentEvent": 1, "IssuesEvent": 1}

    rows = [
        GHArchiveEventSample.model_validate_json(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    assert rows[0].event_id == "e2"
    assert rows[0].actor_login is None
    assert rows[0].title == "Bug title"
    assert rows[0].body == "Crash details"
    assert rows[0].requires_api_enrichment is True
    assert rows[1].event_id == "e3"
    assert rows[1].issue_number == 42
    assert rows[1].html_url is not None
    assert rows[1].html_url.endswith("#issuecomment-1")
    assert "fictional" not in rows[1].html_url


def test_fetch_gharchive_sample_rejects_corrupt_truncated_and_http_errors(tmp_path: Path) -> None:
    """Corrupt gzip, truncated gzip, and HTTP 404/500 fail cleanly without partial output."""
    corrupt_path = tmp_path / "corrupt.jsonl"
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(f"{GHARCHIVE_BASE_URL}/2026-01-15-9.json.gz").mock(
            return_value=httpx.Response(200, content=b"not-gzip-data")
        )
        with pytest.raises(GHArchiveFetchError, match="Corrupt gzip"):
            fetch_gharchive_sample("2026-01-15-9", corrupt_path, limit=50)
    assert not corrupt_path.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    valid_gz = gzip.compress(
        (
            json.dumps(
                {
                    "id": "e1",
                    "type": "IssuesEvent",
                    "repo": {"name": "acme/demo"},
                    "actor": {"login": "alice"},
                    "created_at": "2026-01-15T09:00:00Z",
                    "payload": {"action": "opened", "issue": {"number": 1, "title": "One"}},
                }
            )
            + "\n"
        ).encode("utf-8")
    )
    truncated_path = tmp_path / "truncated.jsonl"
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(f"{GHARCHIVE_BASE_URL}/2026-01-15-9.json.gz").mock(
            return_value=httpx.Response(200, content=valid_gz[:-8])
        )
        with pytest.raises(GHArchiveFetchError, match="Truncated gzip"):
            fetch_gharchive_sample("2026-01-15-9", truncated_path, limit=50)
    assert not truncated_path.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    for status_code in (404, 500):
        err_path = tmp_path / f"http_{status_code}.jsonl"
        with respx.mock(assert_all_called=True) as mock_router:
            mock_router.get(f"{GHARCHIVE_BASE_URL}/2026-01-15-9.json.gz").mock(
                return_value=httpx.Response(status_code)
            )
            with pytest.raises(httpx.HTTPStatusError):
                fetch_gharchive_sample("2026-01-15-9", err_path, limit=50)
        assert not err_path.exists()
        assert list(tmp_path.glob("*.tmp")) == []


def test_swebench_semantic_adapter_never_emits_actionable() -> None:
    """SWE-bench adapter marks `semantic_matching_only=True` and forbids `ACTIONABLE`."""
    pair = parse_swebench_record(
        {
            "instance_id": "django__django-12345",
            "repo": "django/django",
            "base_commit": "abc123",
            "problem_statement": "QuerySet crashes\x00 on empty filter.",
            "patch": "diff --git a/x.py b/x.py\n",
            "created_at": "2023-01-01T00:00:00Z",
        }
    )
    assert pair.semantic_matching_only is True
    assert pair.contribution_label is None
    assert pair.patch_present is True
    assert "\x00" not in pair.issue_text

    with pytest.raises(ValueError, match="cannot emit ACTIONABLE"):
        SWEBenchSemanticPair(
            instance_id="x__y-1",
            repo_full_name="x/y",
            issue_text="Some issue",
            patch_present=True,
            contribution_label=ClassificationLabel.ACTIONABLE,
        )
