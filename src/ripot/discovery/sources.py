"""Bounded supplementary dataset adapters (GH Archive streaming & SWE-bench semantic pairs)."""

from __future__ import annotations

import json
import os
import re
import tempfile
import zlib
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ripot.datasets.schema import ClassificationLabel
from ripot.github.sanitizer import sanitize_optional_text, sanitize_text

GHARCHIVE_BASE_URL = "https://data.gharchive.org"
ALLOWED_GHARCHIVE_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "IssuesEvent",
        "IssueCommentEvent",
        "PullRequestEvent",
        "PullRequestReviewCommentEvent",
    }
)
GHArchiveEventType = Literal[
    "IssuesEvent",
    "IssueCommentEvent",
    "PullRequestEvent",
    "PullRequestReviewCommentEvent",
]

_HOUR_SLUG_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-(\d{1,2})$")


def validate_gharchive_hour_slug(hour_slug: str) -> str:
    """Validate GH Archive `YYYY-MM-DD-H` hour slug (H in 0..23) and calendar date."""
    trimmed = hour_slug.strip()
    match = _HOUR_SLUG_RE.match(trimmed)
    if match is None:
        msg = f"Invalid GH Archive hour slug {hour_slug!r}; expected YYYY-MM-DD-H (H in 0..23)"
        raise ValueError(msg)

    date_part, hour_part = match.group(1), match.group(2)
    try:
        datetime.strptime(date_part, "%Y-%m-%d")
    except ValueError as exc:
        msg = f"Invalid calendar date in GH Archive hour slug {hour_slug!r}"
        raise ValueError(msg) from exc

    hour = int(hour_part)
    if hour < 0 or hour > 23 or (len(hour_part) > 1 and hour_part.startswith("0")):
        msg = (
            f"Invalid hour in GH Archive slug {hour_slug!r}; "
            "expected unpadded hour 0..23 (e.g. 2026-01-01-9)"
        )
        raise ValueError(msg)
    return trimmed


class GHArchiveEventSample(BaseModel):
    """Sanitized, bounded GH Archive event record requiring GitHub API enrichment."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1)
    event_type: GHArchiveEventType
    repo_full_name: str = Field(min_length=1)
    actor_login: str | None = None
    created_at: str | None = None
    action: str | None = None
    issue_number: int | None = None
    pr_number: int | None = None
    title: str | None = None
    body: str | None = None
    html_url: str | None = None
    requires_api_enrichment: Literal[True] = True

    @field_validator("title", mode="before")
    @classmethod
    def _sanitize_title(cls, value: object) -> str | None:
        if value is None:
            return None
        return sanitize_optional_text(str(value), max_length=2048)

    @field_validator("body", mode="before")
    @classmethod
    def _sanitize_body(cls, value: object) -> str | None:
        if value is None:
            return None
        return sanitize_optional_text(str(value))


class GHArchiveFetchSummary(BaseModel):
    """Summary metadata returned by `fetch_gharchive_sample`."""

    model_config = ConfigDict(extra="forbid")

    hour_slug: str
    source_url: str
    output_path: str
    limit: int
    lines_scanned: int
    events_saved: int
    counts_by_type: dict[str, int] = Field(default_factory=dict)


def _parse_gharchive_event(raw: Mapping[str, Any], line_index: int) -> GHArchiveEventSample | None:
    event_type = raw.get("type")
    if not isinstance(event_type, str) or event_type not in ALLOWED_GHARCHIVE_EVENT_TYPES:
        return None

    repo_obj = raw.get("repo")
    repo_name = repo_obj.get("name") if isinstance(repo_obj, Mapping) else None
    if not isinstance(repo_name, str) or not repo_name.strip():
        return None

    actor_obj = raw.get("actor")
    actor_login: str | None = None
    if isinstance(actor_obj, Mapping) and isinstance(actor_obj.get("login"), str):
        actor_login = sanitize_text(actor_obj["login"].strip(), max_length=256) or None

    payload = raw.get("payload")
    payload_map: Mapping[str, Any] = payload if isinstance(payload, Mapping) else {}
    action = str(payload_map["action"]) if isinstance(payload_map.get("action"), str) else None

    issue_obj = payload_map.get("issue")
    issue_map: Mapping[str, Any] = issue_obj if isinstance(issue_obj, Mapping) else {}
    pr_obj = payload_map.get("pull_request")
    pr_map: Mapping[str, Any] = pr_obj if isinstance(pr_obj, Mapping) else {}
    comment_obj = payload_map.get("comment")
    comment_map: Mapping[str, Any] = comment_obj if isinstance(comment_obj, Mapping) else {}

    raw_issue_num = issue_map.get("number")
    issue_number = int(raw_issue_num) if isinstance(raw_issue_num, int) else None

    raw_pr_num = pr_map.get("number")
    if not isinstance(raw_pr_num, int) and event_type == "PullRequestEvent":
        raw_pr_num = payload_map.get("number")
    pr_number = int(raw_pr_num) if isinstance(raw_pr_num, int) else None

    title_raw = issue_map.get("title") or pr_map.get("title")
    title = str(title_raw) if isinstance(title_raw, str) else None

    body_raw = comment_map.get("body") or issue_map.get("body") or pr_map.get("body")
    body = str(body_raw) if isinstance(body_raw, str) else None

    html_url_raw = (
        comment_map.get("html_url") or issue_map.get("html_url") or pr_map.get("html_url")
    )
    html_url = str(html_url_raw) if isinstance(html_url_raw, str) else None

    raw_id = raw.get("id")
    event_id = str(raw_id) if raw_id is not None and str(raw_id).strip() else f"line:{line_index}"
    created_at = str(raw["created_at"]) if isinstance(raw.get("created_at"), str) else None

    typed_event: GHArchiveEventType
    if event_type == "IssuesEvent":
        typed_event = "IssuesEvent"
    elif event_type == "IssueCommentEvent":
        typed_event = "IssueCommentEvent"
    elif event_type == "PullRequestEvent":
        typed_event = "PullRequestEvent"
    else:
        typed_event = "PullRequestReviewCommentEvent"

    return GHArchiveEventSample(
        event_id=event_id,
        event_type=typed_event,
        repo_full_name=sanitize_text(repo_name.strip(), max_length=256),
        actor_login=actor_login,
        created_at=created_at,
        action=action,
        issue_number=issue_number,
        pr_number=pr_number,
        title=title,
        body=body,
        html_url=html_url,
    )


class GHArchiveFetchError(RuntimeError):
    """Raised when streaming or decompressing a GH Archive `.json.gz` feed fails."""


def fetch_gharchive_sample(
    hour_slug: str,
    output_path: Path,
    limit: int = 200,
    client: httpx.Client | None = None,
) -> GHArchiveFetchSummary:
    """Stream a bounded sample of GitHub events from GH Archive's hourly `.json.gz` feed.

    Streams compressed bytes incrementally and stops reading as soon as ``limit``
    matching events are written, preventing unbounded archive downloads.
    """
    validated_slug = validate_gharchive_hour_slug(hour_slug)
    if limit < 1:
        msg = "limit must be >= 1"
        raise ValueError(msg)

    url = f"{GHARCHIVE_BASE_URL}/{validated_slug}.json.gz"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    owns_client = client is None
    http_client = (
        client if client is not None else httpx.Client(timeout=30.0, follow_redirects=True)
    )

    lines_scanned = 0
    saved_count = 0
    counts: Counter[str] = Counter()
    tmp_path: Path | None = None

    try:
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        text_buffer = ""

        with http_client.stream("GET", url) as response:
            response.raise_for_status()

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)

                def _process_line(raw_line: str) -> bool:
                    nonlocal lines_scanned, saved_count
                    stripped = raw_line.strip()
                    if not stripped:
                        return False
                    lines_scanned += 1
                    try:
                        parsed = json.loads(stripped)
                    except ValueError:
                        return False
                    if not isinstance(parsed, Mapping):
                        return False
                    sample = _parse_gharchive_event(parsed, lines_scanned)
                    if sample is None:
                        return False
                    handle.write(sample.model_dump_json() + "\n")
                    saved_count += 1
                    counts[sample.event_type] += 1
                    return saved_count >= limit

                reached_limit = False
                compressed_bytes_read = 0
                for compressed_chunk in response.iter_bytes(chunk_size=16_384):
                    if not compressed_chunk:
                        continue
                    compressed_bytes_read += len(compressed_chunk)
                    try:
                        decompressed = decompressor.decompress(compressed_chunk)
                    except zlib.error as exc:
                        msg = f"Corrupt gzip stream from {url}: {exc}"
                        raise GHArchiveFetchError(msg) from exc
                    if not decompressed:
                        continue
                    text_buffer += decompressed.decode("utf-8", errors="replace")
                    while "\n" in text_buffer:
                        line, text_buffer = text_buffer.split("\n", 1)
                        if _process_line(line):
                            reached_limit = True
                            break
                    if reached_limit:
                        break

                if not reached_limit:
                    try:
                        tail = decompressor.flush()
                    except zlib.error as exc:
                        msg = f"Corrupt gzip trailer from {url}: {exc}"
                        raise GHArchiveFetchError(msg) from exc
                    if compressed_bytes_read > 0 and not decompressor.eof:
                        msg = f"Truncated gzip stream from {url}: unexpected EOF"
                        raise GHArchiveFetchError(msg)
                    if tail:
                        text_buffer += tail.decode("utf-8", errors="replace")
                    for line in text_buffer.splitlines():
                        if _process_line(line):
                            break

        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if owns_client:
            http_client.close()

    return GHArchiveFetchSummary(
        hour_slug=validated_slug,
        source_url=url,
        output_path=str(output_path),
        limit=limit,
        lines_scanned=lines_scanned,
        events_saved=saved_count,
        counts_by_type=dict(sorted(counts.items())),
    )


class SWEBenchSemanticPair(BaseModel):
    """Semantic issue-PR pair adapted from SWE-bench (never emits `ACTIONABLE`)."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str = Field(min_length=1)
    repo_full_name: str = Field(min_length=1)
    base_commit: str | None = None
    issue_text: str
    patch_present: bool
    created_at: str | None = None
    semantic_matching_only: Literal[True] = True
    contribution_label: ClassificationLabel | None = None

    @field_validator("issue_text", mode="before")
    @classmethod
    def _sanitize_issue_text(cls, value: object) -> str:
        return sanitize_text("" if value is None else str(value))

    @field_validator("contribution_label")
    @classmethod
    def _forbid_actionable_label(
        cls, value: ClassificationLabel | None
    ) -> ClassificationLabel | None:
        if value == ClassificationLabel.ACTIONABLE:
            msg = "SWEBenchSemanticPair is semantic-matching only and cannot emit ACTIONABLE"
            raise ValueError(msg)
        return value


def parse_swebench_record(raw: Mapping[str, Any]) -> SWEBenchSemanticPair:
    """Adapt a raw `princeton-nlp/SWE-bench` row for semantic issue-PR matching only.

    SWE-bench rows represent historical resolved bugs and do not reflect live
    contribution availability; therefore ``semantic_matching_only=True`` and
    ``contribution_label=None`` (never ``ACTIONABLE``).
    """
    instance_id = str(raw["instance_id"]).strip()
    repo = str(raw["repo"]).strip()
    problem_statement = raw.get("problem_statement")
    issue_text = sanitize_text("" if problem_statement is None else str(problem_statement))
    base_commit = str(raw["base_commit"]).strip() if raw.get("base_commit") else None
    patch_raw = raw.get("patch")
    patch_present = isinstance(patch_raw, str) and bool(patch_raw.strip())
    created_at = str(raw["created_at"]) if raw.get("created_at") else None

    return SWEBenchSemanticPair(
        instance_id=instance_id,
        repo_full_name=repo,
        base_commit=base_commit,
        issue_text=issue_text,
        patch_present=patch_present,
        created_at=created_at,
        semantic_matching_only=True,
        contribution_label=None,
    )
