"""Read-only GitHub GraphQL adapter with cursor pagination."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from ripot.github.client import GitHubClient, GitHubClientError
from ripot.github.sanitizer import scrub_secrets


class GraphQLReadOnlyError(GitHubClientError):
    """Raised when a non-query GraphQL operation (`mutation`/`subscription`) is attempted."""


class GraphQLResponseError(GitHubClientError):
    """Raised when GraphQL returns top-level errors without usable data."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        self.errors = errors
        messages = [str(err.get("message", "Unknown GraphQL error")) for err in errors]
        super().__init__(scrub_secrets("; ".join(messages)))


class PageInfo(BaseModel):
    """Standard GraphQL Relay `pageInfo` structure."""

    has_next_page: bool = False
    end_cursor: str | None = None


_FORBIDDEN_OPS = frozenset({"mutation", "subscription"})
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

CLOSING_ISSUE_PRS_QUERY = """
query RepoPullRequestClosingRefs($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    nameWithOwner
    visibility
    pullRequests(first: 50, after: $cursor, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        number
        databaseId
        id
        url
        state
        isDraft
        merged
        mergedAt
        title
        body
        author {
          login
        }
        authorAssociation
        headRefName
        headRepository { visibility }
        baseRefName
        changedFiles
        createdAt
        updatedAt
        closedAt
        labels(first: 20) {
          nodes {
            name
          }
        }
        closingIssuesReferences(first: 25) {
          nodes {
            number
            repository { nameWithOwner visibility }
          }
        }
      }
    }
  }
}
"""


def _strip_comments_and_strings(document: str) -> str:
    """Replace GraphQL string literals and comments with spaces for structural inspection."""
    out: list[str] = []
    i = 0
    n = len(document)
    while i < n:
        ch = document[i]
        # Comment until newline
        if ch == "#":
            while i < n and document[i] not in ("\n", "\r"):
                i += 1
            out.append(" ")
            continue
        # Block string """..."""
        if document[i : i + 3] == '"""':
            i += 3
            while i < n:
                if document[i : i + 3] == '"""':
                    i += 3
                    break
                if document[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
            out.append(" ")
            continue
        # Regular string "..."
        if ch == '"':
            i += 1
            while i < n:
                if document[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if document[i] == '"':
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def validate_readonly_graphql(document: str) -> None:
    """Validate that a GraphQL document contains only read-only query operations."""
    if not document or not document.strip():
        msg = "GraphQL document must not be empty"
        raise GraphQLReadOnlyError(msg)

    stripped = _strip_comments_and_strings(document)
    brace_depth = 0
    paren_depth = 0
    has_selection_set = False

    i = 0
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if ch == "{":
            brace_depth += 1
            has_selection_set = True
            i += 1
            continue
        if ch == "}":
            brace_depth = max(0, brace_depth - 1)
            i += 1
            continue
        if ch == "(":
            paren_depth += 1
            i += 1
            continue
        if ch == ")":
            paren_depth = max(0, paren_depth - 1)
            i += 1
            continue

        if brace_depth == 0 and paren_depth == 0:
            match = _IDENT_RE.match(stripped, i)
            if match:
                ident = match.group(0).lower()
                if ident in _FORBIDDEN_OPS:
                    msg = f"Read-only GraphQL client rejects {ident!r} operations"
                    raise GraphQLReadOnlyError(msg)
                i = match.end()
                continue
        i += 1

    if not has_selection_set:
        msg = "GraphQL query must include a selection set"
        raise GraphQLReadOnlyError(msg)


def extract_page_info(data: Mapping[str, Any], connection_path: Sequence[str]) -> PageInfo:
    """Extract `PageInfo` from a nested GraphQL connection object."""
    current: Any = data
    for key in connection_path:
        if not isinstance(current, Mapping):
            return PageInfo()
        current = current.get(key)
    if not isinstance(current, Mapping):
        return PageInfo()
    raw_pi = current.get("pageInfo")
    if not isinstance(raw_pi, Mapping):
        return PageInfo()
    return PageInfo(
        has_next_page=bool(raw_pi.get("hasNextPage", False)),
        end_cursor=raw_pi.get("endCursor") if isinstance(raw_pi.get("endCursor"), str) else None,
    )


class GitHubGraphQLClient:
    """Read-only GitHub GraphQL adapter sharing `GitHubClient` auth and rate limits."""

    def __init__(self, rest_client: GitHubClient) -> None:
        self._client = rest_client

    async def query(
        self,
        document: str,
        *,
        variables: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a validated read-only GraphQL `query`."""
        validate_readonly_graphql(document)
        payload: dict[str, Any] = {"query": document}
        if variables:
            payload["variables"] = dict(variables)

        body = await self._client._post_validated_graphql(payload)
        raw_errors = body.get("errors")
        if isinstance(raw_errors, list) and raw_errors:
            errors = [err for err in raw_errors if isinstance(err, dict)]
            if not body.get("data"):
                safe_errors = [
                    {"message": self._client.redact_text(str(err.get("message", "Unknown error")))}
                    for err in errors
                ]
                raise GraphQLResponseError(safe_errors)
        data = body.get("data")
        return data if isinstance(data, dict) else {}

    async def paginate_connection(
        self,
        document: str,
        connection_path: Sequence[str],
        *,
        variables: Mapping[str, Any] | None = None,
        cursor_var: str = "cursor",
        max_pages: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Iterate pages of a cursor-paginated GraphQL connection."""
        validate_readonly_graphql(document)
        cursor: str | None = None
        pages = 0

        while True:
            page_vars = dict(variables) if variables else {}
            if cursor is not None:
                page_vars[cursor_var] = cursor

            data = await self.query(document, variables=page_vars)
            yield data

            pages += 1
            if max_pages is not None and pages >= max_pages:
                break

            page_info = extract_page_info(data, connection_path)
            if not page_info.has_next_page or not page_info.end_cursor:
                break
            cursor = page_info.end_cursor
