"""Orchestrated read-only GitHub repository and issue evidence collector."""

from __future__ import annotations

import asyncio
import base64
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from ripot.github.client import (
    FetchResult,
    GitHubAPIError,
    GitHubClient,
    GitHubClientError,
    GitHubNotFoundError,
)
from ripot.github.graphql import CLOSING_ISSUE_PRS_QUERY, GitHubGraphQLClient
from ripot.github.models import (
    CollectionRunRecord,
    CollectionSummary,
    IssueRecord,
    IssueStateFilter,
    PullRequestRecord,
    TimelineEventRecord,
    TimelineStatus,
    parse_comment,
    parse_issue,
    parse_pull_request,
    parse_repository,
    parse_timeline_event,
)
from ripot.github.sanitizer import sanitize_optional_text, sanitize_text
from ripot.storage.sqlite import SQLiteStore

_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_CONTRIBUTING_CANDIDATES: tuple[str, ...] = (
    "CONTRIBUTING.md",
    ".github/CONTRIBUTING.md",
    "docs/CONTRIBUTING.md",
)


def parse_repo_slug(repo: str) -> tuple[str, str]:
    """Validate and split an ``OWNER/REPO`` slug into ``(owner, repo_name)``."""
    trimmed = repo.strip()
    if not _REPO_SLUG_RE.match(trimmed):
        msg = "Invalid repository slug; expected OWNER/REPO format"
        raise ValueError(msg)
    owner, name = trimmed.split("/", 1)
    if owner in {".", ".."} or name in {".", ".."} or ".." in owner or ".." in name:
        msg = "Invalid repository slug; path traversal segments are not allowed"
        raise ValueError(msg)
    return owner, name


class PublicRepositoryRequired(GitHubClientError):
    """The API did not confirm that a repository is public."""


def _is_public(data: object) -> bool:
    return (
        isinstance(data, dict)
        and data.get("private") is False
        and data.get("visibility", "public") == "public"
    )


def _explicitly_restricted_reference(event: dict[str, Any]) -> bool:
    source = event.get("source")
    issue = source.get("issue") if isinstance(source, dict) else event.get("subject")
    repository = issue.get("repository") if isinstance(issue, dict) else None
    if not isinstance(repository, dict):
        return False
    return bool(
        repository.get("private") is True or repository.get("visibility", "public") != "public"
    )


@dataclass(frozen=True)
class _RepositoryScope:
    slug: str
    repository_id: int | None

    def paths(self, resource: str) -> tuple[str, ...]:
        canonical = f"/repos/{self.slug}/{resource}"
        if self.repository_id is None:
            return (canonical,)
        return canonical, f"/repositories/{self.repository_id}/{resource}"


@dataclass
class _IssueEnrichmentResult:
    comments_saved: int = 0
    timeline_events_saved: int = 0
    errors_handled: int = 0
    discovered_prs: list[tuple[str, int, int]] | None = None


class GitHubCollector:
    """Collect repository metadata, issues, comments, timelines, and linked PRs."""

    def __init__(
        self,
        *,
        client: GitHubClient,
        store: SQLiteStore,
        concurrency: int = 5,
        include_graphql: bool = False,
    ) -> None:
        if concurrency < 1:
            msg = "concurrency must be >= 1"
            raise ValueError(msg)
        self._client = client
        self._store = store
        self._concurrency = concurrency
        self._include_graphql = include_graphql
        self._semaphore = asyncio.Semaphore(concurrency)

    async def _public_repository(self, slug: str) -> tuple[_RepositoryScope, FetchResult]:
        owner, name = parse_repo_slug(slug)
        result = await self._client.get_json(f"/repos/{owner}/{name}", use_cache=False)
        if not _is_public(result.data):
            msg = "Collection is limited to confirmed public repositories"
            raise PublicRepositoryRequired(msg)
        full_name = result.data.get("full_name")
        if not isinstance(full_name, str):
            msg = "GitHub did not provide a canonical public repository name"
            raise PublicRepositoryRequired(msg)
        scope_owner, scope_name = parse_repo_slug(full_name)
        candidate_id = result.data.get("id")
        repo_id = candidate_id if type(candidate_id) is int and candidate_id > 0 else None
        return _RepositoryScope(f"{scope_owner}/{scope_name}", repo_id), result

    async def _scope_or_none(self, slug: str) -> _RepositoryScope | None:
        try:
            scope, _ = await self._public_repository(slug)
        except (GitHubNotFoundError, PublicRepositoryRequired, ValueError):
            return None
        except GitHubAPIError as exc:
            if exc.status_code == 403:
                return None
            raise
        # External references can identify a stale name. Verify the canonical name
        # before associating issue/PR numbers with it.
        return scope if scope.slug.lower() == slug.lower() else None

    async def _fetch_contributing(
        self, scope: _RepositoryScope
    ) -> tuple[str | None, str | None, int]:
        """Try common contributing guideline paths, handling missing paths gracefully."""
        errors = 0
        for path in _CONTRIBUTING_CANDIDATES:
            try:
                paths = scope.paths(f"contents/{path}")
                res = await self._client.get_json(paths[0], allowed_paths=paths, use_cache=False)
            except GitHubNotFoundError:
                continue
            except GitHubAPIError as exc:
                if exc.status_code in {403, 404, 410}:
                    errors += 1
                    continue
                raise

            if not isinstance(res.data, dict):
                continue

            raw_content = res.data.get("content")
            encoding = res.data.get("encoding")
            decoded: str | None = None
            if isinstance(raw_content, str):
                if encoding == "base64":
                    try:
                        decoded_bytes = base64.b64decode(raw_content, validate=False)
                        decoded = decoded_bytes.decode("utf-8", errors="replace")
                    except ValueError:
                        decoded = None
                else:
                    decoded = raw_content
            if decoded is not None:
                url = str(res.data.get("html_url") or res.url)
                return sanitize_text(self._client.redact_text(decoded)), url, errors
        return None, None, errors

    async def _enrich_issue(
        self,
        *,
        scope: _RepositoryScope,
        reference_scopes: dict[str, asyncio.Task[_RepositoryScope | None]],
        issue: IssueRecord,
    ) -> _IssueEnrichmentResult:
        """Fetch comments and timeline events for a single issue under semaphore."""
        result = _IssueEnrichmentResult(discovered_prs=[])
        assert result.discovered_prs is not None

        repo_slug = scope.slug
        async with self._semaphore:
            # 1. Fetch issue comments
            try:
                comment_paths = scope.paths(f"issues/{issue.issue_number}/comments")
                async for page in self._client.paginate_get(
                    comment_paths[0], params={"per_page": 100}, allowed_paths=comment_paths
                ):
                    for raw_comment in page.items:
                        comment_rec = parse_comment(
                            raw_comment,
                            repo_full_name=repo_slug,
                            issue_number=issue.issue_number,
                            source_url=page.url,
                            fetched_at=page.fetched_at,
                        )
                        self._store.upsert_issue_comment(comment_rec)
                        result.comments_saved += 1
            except GitHubNotFoundError:
                result.errors_handled += 1
            except GitHubAPIError as exc:
                if exc.status_code in {403, 404, 410}:
                    result.errors_handled += 1
                else:
                    raise

            # 2. Fetch timeline events
            timeline_status: TimelineStatus = "ok"
            events: list[TimelineEventRecord] = []
            try:
                timeline_paths = scope.paths(f"issues/{issue.issue_number}/timeline")
                async for page in self._client.paginate_get(
                    timeline_paths[0],
                    params={"per_page": 100},
                    allowed_paths=timeline_paths,
                    use_cache=False,
                ):
                    for raw_event in page.items:
                        ev = parse_timeline_event(
                            raw_event,
                            repo_full_name=repo_slug,
                            issue_number=issue.issue_number,
                            source_url=page.url,
                            fetched_at=page.fetched_at,
                        )
                        external = ev.source_repo
                        if _explicitly_restricted_reference(raw_event) or (
                            external is None and {"source", "subject"} & raw_event.keys()
                        ):
                            result.errors_handled += 1
                            continue
                        if external and external.lower() != scope.slug.lower():
                            task = reference_scopes.get(external.lower())
                            if task is None:
                                task = asyncio.create_task(self._scope_or_none(external))
                                reference_scopes[external.lower()] = task
                            if await task is None:
                                result.errors_handled += 1
                                continue
                        events.append(ev)
            except GitHubNotFoundError:
                timeline_status = "missing"
                result.errors_handled += 1
            except GitHubAPIError as exc:
                timeline_status = "forbidden" if exc.status_code == 403 else "error"
                result.errors_handled += 1

            for ev in events:
                self._store.upsert_timeline_event(ev)
                result.timeline_events_saved += 1
                if ev.source_number is not None and (
                    ev.source_type == "pull_request" or ev.event_type == "connected"
                ):
                    pr_repo = ev.source_repo or repo_slug
                    result.discovered_prs.append((pr_repo, ev.source_number, issue.issue_number))

            self._store.update_issue_timeline_status(
                repo_slug,
                issue.issue_number,
                timeline_status,
            )

        return result

    async def _fetch_pr_detail(
        self,
        *,
        scope: _RepositoryScope,
        pr_number: int,
        linked_issue_numbers: list[int],
    ) -> tuple[bool, int]:
        """Fetch and persist a single PR, returning ``(saved, errors_handled)``."""
        async with self._semaphore:
            paths = scope.paths(f"pulls/{pr_number}")
            try:
                res = await self._client.get_json(paths[0], use_cache=False, allowed_paths=paths)
            except GitHubNotFoundError:
                return False, 1
            except GitHubAPIError as exc:
                if exc.status_code in {403, 404, 410}:
                    return False, 1
                raise

        if not isinstance(res.data, dict):
            return False, 1

        base = res.data.get("base")
        base_repo = base.get("repo") if isinstance(base, dict) else None
        if (
            not isinstance(base_repo, dict)
            or not _is_public(base_repo)
            or str(base_repo.get("full_name")).lower() != scope.slug.lower()
        ):
            return False, 1

        head = res.data.get("head")
        if not isinstance(head, dict) or not _is_public(head.get("repo")):
            res.data.pop("head", None)

        pr_record = parse_pull_request(
            res.data,
            repo_full_name=scope.slug,
            source_url=res.url,
            fetched_at=res.fetched_at,
            closing_issue_numbers=linked_issue_numbers,
        )
        self._store.upsert_pull_request(pr_record)
        return True, 0

    async def _enrich_via_graphql(
        self,
        *,
        owner: str,
        name: str,
        repo_slug: str,
        collected_issue_numbers: set[int],
    ) -> tuple[int, int]:
        """Optionally discover PRs with `closingIssuesReferences` via GraphQL."""
        if not collected_issue_numbers:
            return 0, 0
        gql = GitHubGraphQLClient(self._client)
        prs_saved = 0
        errors_handled = 0

        try:
            async for data in gql.paginate_connection(
                CLOSING_ISSUE_PRS_QUERY,
                connection_path=("repository", "pullRequests"),
                variables={"owner": owner, "name": name},
                max_pages=5,
            ):
                repo_node = data.get("repository")
                if (
                    not isinstance(repo_node, dict)
                    or repo_node.get("visibility") != "PUBLIC"
                    or str(repo_node.get("nameWithOwner")).lower() != repo_slug.lower()
                ):
                    errors_handled += 1
                    continue
                prs_conn = repo_node.get("pullRequests")
                if not isinstance(prs_conn, dict):
                    continue
                nodes = prs_conn.get("nodes")
                if not isinstance(nodes, list):
                    continue

                for node in nodes:
                    if not isinstance(node, dict):
                        continue
                    closing_conn = node.get("closingIssuesReferences")
                    closing_nodes = (
                        closing_conn.get("nodes") if isinstance(closing_conn, dict) else None
                    )
                    closing_nums = [
                        int(ref["number"])
                        for ref in (closing_nodes or [])
                        if isinstance(ref, dict)
                        and isinstance(ref.get("number"), int)
                        and isinstance(ref.get("repository"), dict)
                        and ref["repository"].get("visibility") == "PUBLIC"
                        and str(ref["repository"].get("nameWithOwner")).lower() == repo_slug.lower()
                    ]
                    matched = [num for num in closing_nums if num in collected_issue_numbers]
                    if not matched:
                        continue

                    pr_num = node.get("number")
                    db_id = node.get("databaseId")
                    if not isinstance(pr_num, int):
                        continue

                    head_repo = node.get("headRepository")
                    if not isinstance(head_repo, dict) or head_repo.get("visibility") != "PUBLIC":
                        node.pop("headRefName", None)
                        node.pop("headRepository", None)
                    node.pop("closingIssuesReferences", None)
                    pr_record = _graphql_node_to_pull_request(
                        node=node,
                        repo_full_name=repo_slug,
                        pr_number=pr_num,
                        pr_id=int(db_id) if isinstance(db_id, int) else pr_num,
                        closing_issue_numbers=closing_nums,
                    )
                    self._store.upsert_pull_request(pr_record)
                    prs_saved += 1
        except GitHubClientError:
            errors_handled += 1

        return prs_saved, errors_handled

    async def collect_repository(
        self,
        repo: str,
        *,
        limit: int = 20,
        state: IssueStateFilter = "all",
        resume: bool = True,
    ) -> CollectionSummary:
        """Collect metadata, issues, comments, timelines, and linked PRs for `OWNER/REPO`."""
        if limit < 1:
            msg = "limit must be >= 1"
            raise ValueError(msg)

        owner, name = parse_repo_slug(repo)
        input_slug = f"{owner}/{name}"
        initial_cache_hits = self._client.cache_hits
        errors_handled = 0
        run: CollectionRunRecord | None = None

        try:
            # Establish the canonical public boundary before evidence or cache writes.
            scope, repo_res = await self._public_repository(input_slug)
            owner, name = parse_repo_slug(scope.slug)
            reference_scopes: dict[str, asyncio.Task[_RepositoryScope | None]] = {}
            for key in ("parent", "source"):
                if not _is_public(repo_res.data.get(key)):
                    repo_res.data.pop(key, None)
            contributing_text, contributing_url, contrib_errors = await self._fetch_contributing(
                scope
            )
            errors_handled += contrib_errors

            repo_record = parse_repository(
                repo_res.data,
                source_url=repo_res.url,
                fetched_at=repo_res.fetched_at,
                contributing_text=contributing_text,
                contributing_url=contributing_url,
            )
            repo_slug = repo_record.full_name
            self._store.upsert_repository(repo_record)

            # Resume logic keyed by canonical repository full_name
            existing_run = (
                self._store.get_latest_incomplete_run(repo_full_name=repo_slug, state_filter=state)
                if resume
                else None
            )
            per_page = (
                existing_run.per_page
                if existing_run is not None and existing_run.per_page > 0
                else min(100, max(10, limit))
            )
            if existing_run is not None:
                run = existing_run
                start_page = (
                    max(1, existing_run.last_page + 1) if existing_run.last_page >= 1 else 1
                )
                prior_collected = existing_run.issues_collected
            else:
                run = self._store.create_collection_run(
                    repo_full_name=repo_slug,
                    state_filter=state,
                    per_page=per_page,
                )
                start_page = 1
                prior_collected = 0

            summary = CollectionSummary(
                repo=repo_slug,
                run_id=run.run_id,
                state_filter=state,
                resumed_from_page=start_page,
            )

            known_issues = self._store.get_known_issue_states(repo_slug) if resume else {}
            target_remaining = max(0, limit - prior_collected) if existing_run else limit
            last_completed_page = existing_run.last_page if existing_run else 0
            total_collected_for_run = prior_collected

            all_discovered_prs: dict[tuple[str, int], set[int]] = defaultdict(set)
            if existing_run is not None:
                for pr_key, issue_nums in self._store.get_discovered_pr_refs_from_timeline(
                    repo_slug,
                    only_missing_prs=True,
                ).items():
                    all_discovered_prs[pr_key].update(issue_nums)

            collected_issue_numbers: set[int] = (
                set(known_issues.keys()) if existing_run is not None else set()
            )

            if target_remaining > 0:
                issue_paths = scope.paths("issues")
                async for page in self._client.paginate_get(
                    issue_paths[0],
                    allowed_paths=issue_paths,
                    params={
                        "state": state,
                        "per_page": per_page,
                        "sort": "created",
                        "direction": "desc",
                    },
                    start_page=start_page,
                ):
                    page_issues_to_enrich: list[IssueRecord] = []

                    for item in page.items:
                        if summary.issues_saved >= target_remaining:
                            break
                        # CRITICAL: GitHub /issues returns PRs with `"pull_request"` key
                        if "pull_request" in item:
                            summary.prs_skipped_from_issues_endpoint += 1
                            continue

                        issue_rec = parse_issue(
                            item,
                            repo_full_name=repo_slug,
                            source_url=page.url,
                            fetched_at=page.fetched_at,
                        )
                        self._store.upsert_issue(issue_rec)
                        summary.issues_saved += 1
                        total_collected_for_run += 1
                        collected_issue_numbers.add(issue_rec.issue_number)

                        known = known_issues.get(issue_rec.issue_number)
                        if (
                            resume
                            and known is not None
                            and known[0] == issue_rec.updated_at
                            and known[1] == "ok"
                        ):
                            # Already collected & enriched at this updated_at timestamp
                            continue
                        page_issues_to_enrich.append(issue_rec)

                    if page_issues_to_enrich:
                        enrich_tasks = [
                            self._enrich_issue(
                                scope=scope,
                                reference_scopes=reference_scopes,
                                issue=iss,
                            )
                            for iss in page_issues_to_enrich
                        ]
                        enrich_results = await asyncio.gather(*enrich_tasks)
                        for er in enrich_results:
                            summary.comments_saved += er.comments_saved
                            summary.timeline_events_saved += er.timeline_events_saved
                            errors_handled += er.errors_handled
                            for pr_repo, pr_num, issue_num in er.discovered_prs or ():
                                all_discovered_prs[(pr_repo, pr_num)].add(issue_num)

                    last_completed_page = page.page
                    self._store.update_collection_run_progress(
                        run.run_id,
                        last_page=last_completed_page,
                        issues_collected=total_collected_for_run,
                        per_page=per_page,
                    )

                    if summary.issues_saved >= target_remaining:
                        break

            # 3. Fetch discovered cross-referenced / linked PRs
            if all_discovered_prs:
                pr_tasks = []
                for (pr_repo, pr_num), linked_issues in sorted(all_discovered_prs.items()):
                    if pr_repo.lower() == scope.slug.lower():
                        pr_scope: _RepositoryScope | None = scope
                    else:
                        ref = reference_scopes.get(pr_repo.lower())
                        if ref is None:
                            ref = asyncio.create_task(self._scope_or_none(pr_repo))
                            reference_scopes[pr_repo.lower()] = ref
                        pr_scope = await ref
                    if pr_scope is None:
                        errors_handled += 1
                        continue
                    pr_tasks.append(
                        self._fetch_pr_detail(
                            scope=pr_scope,
                            pr_number=pr_num,
                            linked_issue_numbers=sorted(linked_issues),
                        )
                    )
                pr_results = await asyncio.gather(*pr_tasks)
                for saved, err_count in pr_results:
                    if saved:
                        summary.related_prs_saved += 1
                    errors_handled += err_count

            # 4. Optional GraphQL PR closing-issues enrichment
            if self._include_graphql and collected_issue_numbers:
                gql_prs, gql_errors = await self._enrich_via_graphql(
                    owner=owner,
                    name=name,
                    repo_slug=repo_slug,
                    collected_issue_numbers=collected_issue_numbers,
                )
                summary.related_prs_saved += gql_prs
                errors_handled += gql_errors

            self._store.complete_collection_run(
                run.run_id,
                last_page=last_completed_page,
                issues_collected=total_collected_for_run,
            )
        except PublicRepositoryRequired:
            raise
        except Exception as exc:
            if run is None:
                run = self._store.create_collection_run(
                    repo_full_name=input_slug,
                    state_filter=state,
                    per_page=min(100, max(10, limit)),
                )
            self._store.fail_collection_run(
                run.run_id, error_message=self._client.redact_text(str(exc))
            )
            raise

        summary.errors_handled = errors_handled
        summary.cache_hits = self._client.cache_hits - initial_cache_hits
        return summary


def _graphql_node_to_pull_request(
    *,
    node: dict[str, Any],
    repo_full_name: str,
    pr_number: int,
    pr_id: int,
    closing_issue_numbers: list[int],
) -> PullRequestRecord:
    import json

    from ripot.github.models import utc_now_iso

    fetched_at = utc_now_iso()
    author_obj = node.get("author")
    author_login = (
        sanitize_text(str(author_obj["login"]), max_length=256)
        if isinstance(author_obj, dict) and author_obj.get("login")
        else "[ghost]"
    )
    labels_conn = node.get("labels")
    label_nodes = labels_conn.get("nodes") if isinstance(labels_conn, dict) else []
    labels = [
        sanitize_text(str(lbl["name"]), max_length=256)
        for lbl in (label_nodes or [])
        if isinstance(lbl, dict) and lbl.get("name")
    ]
    state_raw = str(node.get("state") or "OPEN").lower()
    rest_state = "open" if state_raw == "open" else "closed"
    url = str(node.get("url") or f"https://github.com/{repo_full_name}/pull/{pr_number}")
    changed = node.get("changedFiles")

    raw_body = node.get("body")
    return PullRequestRecord(
        repo_full_name=repo_full_name,
        pr_number=pr_number,
        pr_id=pr_id,
        node_id=node.get("id") if isinstance(node.get("id"), str) else None,
        title=sanitize_text(str(node.get("title") or ""), max_length=2048),
        body=sanitize_optional_text(raw_body if isinstance(raw_body, str) else None),
        state=rest_state,
        draft=bool(node.get("isDraft", False)),
        merged=bool(node.get("merged", False)),
        merged_at=node.get("mergedAt") if isinstance(node.get("mergedAt"), str) else None,
        author_login=author_login,
        author_association=(
            str(node["authorAssociation"])
            if isinstance(node.get("authorAssociation"), str)
            else None
        ),
        labels=labels,
        head_ref=node.get("headRefName") if isinstance(node.get("headRefName"), str) else None,
        base_ref=node.get("baseRefName") if isinstance(node.get("baseRefName"), str) else None,
        closing_issue_numbers=sorted(set(closing_issue_numbers)),
        changed_files=int(changed) if isinstance(changed, int) else None,
        created_at=node.get("createdAt") if isinstance(node.get("createdAt"), str) else None,
        updated_at=node.get("updatedAt") if isinstance(node.get("updatedAt"), str) else None,
        closed_at=node.get("closedAt") if isinstance(node.get("closedAt"), str) else None,
        html_url=url,
        source_url="https://api.github.com/graphql",
        observed_at=fetched_at,
        raw_json=json.dumps(node, sort_keys=True, ensure_ascii=False),
        fetched_at=fetched_at,
    )
