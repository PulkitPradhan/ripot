"""Async read-only, rate-limit-aware GitHub REST client with conditional caching."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import subprocess
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlencode, urljoin

import httpx
from pydantic import SecretStr
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception, stop_after_attempt

from ripot.config import Settings, get_settings
from ripot.github.models import RateLimitState, utc_now_iso
from ripot.github.sanitizer import scrub_secrets
from ripot.storage.sqlite import CachedHTTPResponse, SQLiteStore

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.github.com"
_LINK_NEXT_RE = re.compile(r'<([^>]+)>\s*;\s*[^,]*\brel\s*=\s*"?next"?', re.IGNORECASE)
_RATE_LIMIT_BODY_MARKERS = (
    "rate limit",
    "secondary rate limit",
    "abuse detection",
    "temporarily blocked",
)


class GitHubClientError(Exception):
    """Base exception for GitHub client errors."""


class ReadOnlyViolationError(GitHubClientError):
    """Raised when a mutating HTTP method is attempted via the REST client."""


class GitHubAPIError(GitHubClientError):
    """Raised when GitHub returns an error HTTP status."""

    def __init__(self, status_code: int, url: str, message: str) -> None:
        self.status_code = status_code
        self.url = scrub_secrets(url)
        super().__init__(f"GitHub API error {status_code} for {self.url}: {scrub_secrets(message)}")


class GitHubNotFoundError(GitHubAPIError):
    """Raised on HTTP 404 or 410 responses."""


class GitHubRateLimitError(GitHubAPIError):
    """Raised when rate-limit retries are exhausted."""


class _RetryableGitHubError(Exception):
    """Internal retriable error carrying optional server wait hints."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        url: str = "",
        wait_hint_seconds: float | None = None,
        is_rate_limit: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url
        self.wait_hint_seconds = wait_hint_seconds
        self.is_rate_limit = is_rate_limit


@dataclass(frozen=True)
class FetchResult:
    """Result of a single GitHub API fetch."""

    data: Any
    status_code: int
    url: str
    fetched_at: str
    from_cache: bool
    next_url: str | None = None


@dataclass(frozen=True)
class PageResult:
    """Single page yielded during REST pagination."""

    items: list[dict[str, Any]]
    page: int
    url: str
    fetched_at: str
    from_cache: bool


def resolve_github_token(
    settings: Settings | None = None,
    *,
    use_gh_cli: bool = True,
) -> SecretStr | None:
    """Resolve a GitHub token from `Settings` first, with optional `gh auth token` fallback.

    Never prints, logs, or persists the resolved token value.
    """
    cfg = settings or get_settings()
    if cfg.has_github_token and cfg.github_token is not None:
        return SecretStr(cfg.github_token.get_secret_value().strip())

    if not use_gh_cli or shutil.which("gh") is None:
        return None

    try:
        proc = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode != 0:
        return None

    token = proc.stdout.strip()
    return SecretStr(token) if token else None


def parse_next_link(link_header: str | None) -> str | None:
    """Extract the `rel="next"` URL from a GitHub `Link` header."""
    if not link_header:
        return None
    for part in link_header.split(","):
        match = _LINK_NEXT_RE.search(part)
        if match:
            return match.group(1).strip()
    return None


def build_cache_key(
    method: str,
    url: str,
    params: Mapping[str, Any] | None = None,
) -> str:
    """Build a deterministic SHA-256 cache key for `(method, url, params)`."""
    canonical_params = ""
    if params:
        pairs = sorted((str(k), str(v)) for k, v in params.items() if v is not None)
        canonical_params = urlencode(pairs)
    raw_key = (
        f"{method.upper()}:{url}?{canonical_params}"
        if canonical_params
        else (f"{method.upper()}:{url}")
    )
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _parse_int_header(headers: httpx.Headers, name: str) -> int | None:
    raw = headers.get(name)
    if raw is None:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _parse_retry_after(headers: httpx.Headers, now_ts: float) -> float | None:
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped.isdigit():
        return max(0.0, float(int(stripped)))
    try:
        dt = parsedate_to_datetime(stripped)
        return max(0.0, dt.timestamp() - now_ts)
    except (TypeError, ValueError):
        return None


def _is_rate_limit_403(response: httpx.Response) -> bool:
    if response.status_code != 403:
        return False
    if response.headers.get("Retry-After") is not None:
        return True
    remaining = _parse_int_header(response.headers, "X-RateLimit-Remaining")
    if remaining == 0:
        return True
    lowered = response.text.lower()
    return any(marker in lowered for marker in _RATE_LIMIT_BODY_MARKERS)


def _is_retryable_exc(exc: BaseException) -> bool:
    return isinstance(exc, (_RetryableGitHubError, httpx.TransportError))


class GitHubClient:
    """Async read-only GitHub REST client with rate-limit backoff and HTTP caching."""

    def __init__(
        self,
        *,
        token: SecretStr | None = None,
        base_url: str = DEFAULT_BASE_URL,
        cache_store: SQLiteStore | None = None,
        concurrency: int = 5,
        max_attempts: int = 5,
        base_backoff_seconds: float = 1.0,
        max_wait_seconds: float = 120.0,
        timeout_seconds: float = 30.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock_fn: Callable[[], float] = time.time,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if concurrency < 1:
            msg = "concurrency must be >= 1"
            raise ValueError(msg)
        if max_attempts < 1:
            msg = "max_attempts must be >= 1"
            raise ValueError(msg)

        self._token = token
        self._base_url = base_url.rstrip("/")
        self._cache_store = cache_store
        self._semaphore = asyncio.Semaphore(concurrency)
        self._rate_limit_lock = asyncio.Lock()
        self._max_attempts = max_attempts
        self._base_backoff_seconds = base_backoff_seconds
        self._max_wait_seconds = max_wait_seconds
        self._timeout_seconds = timeout_seconds
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        self._external_http_client = http_client
        self._http_client: httpx.AsyncClient | None = http_client
        self._owns_http_client = http_client is None

        self.cache_hits = 0
        self.rate_limit_state = RateLimitState()

    def __repr__(self) -> str:
        return f"GitHubClient(base_url={self._base_url!r}, authenticated={self._token is not None})"

    async def __aenter__(self) -> GitHubClient:
        self._get_client()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def _build_default_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ripot/0.1.0",
        }
        if self._token is not None:
            secret = self._token.get_secret_value().strip()
            if secret:
                headers["Authorization"] = f"Bearer {secret}"
        return headers

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout_seconds,
                headers=self._build_default_headers(),
                follow_redirects=True,
            )
            self._owns_http_client = True
        return self._http_client

    def _secret_values(self) -> tuple[str, ...]:
        if self._token is None:
            return ()
        val = self._token.get_secret_value().strip()
        return (val,) if val else ()

    def _scrub(self, text: str) -> str:
        return scrub_secrets(text, self._secret_values())

    def _resolve_url(self, path_or_url: str) -> str:
        if path_or_url.startswith(("http://", "https://")):
            return path_or_url
        return urljoin(f"{self._base_url}/", path_or_url.lstrip("/"))

    def _update_rate_limit(self, headers: httpx.Headers) -> None:
        limit = _parse_int_header(headers, "X-RateLimit-Limit")
        remaining = _parse_int_header(headers, "X-RateLimit-Remaining")
        reset_raw = _parse_int_header(headers, "X-RateLimit-Reset")
        resource = headers.get("X-RateLimit-Resource")

        self.rate_limit_state = RateLimitState(
            limit=limit if limit is not None else self.rate_limit_state.limit,
            remaining=remaining if remaining is not None else self.rate_limit_state.remaining,
            reset_at=float(reset_raw) if reset_raw is not None else self.rate_limit_state.reset_at,
            resource=resource or self.rate_limit_state.resource,
        )

    def _compute_wait_seconds(self, retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exc, _RetryableGitHubError) and exc.wait_hint_seconds is not None:
            return min(max(0.0, exc.wait_hint_seconds), self._max_wait_seconds)
        attempt = max(1, retry_state.attempt_number)
        backoff = self._base_backoff_seconds * float(2 ** (attempt - 1))
        return min(backoff, self._max_wait_seconds)

    async def _wait_if_rate_limit_exhausted(self) -> None:
        async with self._rate_limit_lock:
            state = self.rate_limit_state
            if state.remaining is not None and state.remaining <= 0 and state.reset_at is not None:
                now = self._clock_fn()
                wait_for = state.reset_at - now
                if wait_for > 0:
                    bounded = min(wait_for + 0.5, self._max_wait_seconds)
                    logger.debug("Rate limit exhausted; waiting %.2fs before next request", bounded)
                    await self._sleep_fn(bounded)
                # Mark this reset window as waited so a fixed clock cannot double-sleep.
                self.rate_limit_state = RateLimitState(
                    limit=state.limit,
                    remaining=None,
                    reset_at=None,
                    resource=state.resource,
                )

    async def _send_with_retries(
        self,
        send_once: Callable[[httpx.AsyncClient], Awaitable[httpx.Response]],
        *,
        clean_url: str,
        respect_rate_limit_before_send: bool = True,
    ) -> httpx.Response:
        if respect_rate_limit_before_send:
            await self._wait_if_rate_limit_exhausted()

        async def _attempt() -> httpx.Response:
            async with self._semaphore:
                client = self._get_client()
                try:
                    response = await send_once(client)
                except httpx.TransportError as exc:
                    raise httpx.TransportError(self._scrub(str(exc))) from exc

            self._update_rate_limit(response.headers)
            now = self._clock_fn()

            if response.status_code == 429 or _is_rate_limit_403(response):
                retry_after = _parse_retry_after(response.headers, now)
                reset_at = _parse_int_header(response.headers, "X-RateLimit-Reset")
                wait_hint = retry_after
                if wait_hint is None and reset_at is not None:
                    wait_hint = max(0.0, float(reset_at) - now) + 0.5
                raise _RetryableGitHubError(
                    self._scrub(response.text[:300]),
                    status_code=response.status_code,
                    url=clean_url,
                    wait_hint_seconds=wait_hint,
                    is_rate_limit=True,
                )

            if response.status_code in {500, 502, 503, 504}:
                retry_after = _parse_retry_after(response.headers, now)
                raise _RetryableGitHubError(
                    self._scrub(response.text[:300]),
                    status_code=response.status_code,
                    url=clean_url,
                    wait_hint_seconds=retry_after,
                    is_rate_limit=False,
                )

            return response

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self._max_attempts),
                wait=self._compute_wait_seconds,
                retry=retry_if_exception(_is_retryable_exc),
                sleep=self._sleep_fn,
                reraise=True,
            ):
                with attempt:
                    return await _attempt()
        except _RetryableGitHubError as exc:
            status = exc.status_code or 503
            if exc.is_rate_limit:
                raise GitHubRateLimitError(status, clean_url, str(exc)) from exc
            raise GitHubAPIError(status, clean_url, str(exc)) from exc
        except httpx.TransportError as exc:
            raise GitHubAPIError(0, clean_url, self._scrub(str(exc))) from exc

        raise GitHubAPIError(0, clean_url, "Unexpected retry termination")  # pragma: no cover

    async def request(
        self,
        method: str,
        path_or_url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        use_cache: bool = True,
    ) -> FetchResult:
        """Execute a strictly read-only ``GET`` request with conditional caching."""
        if method.upper() != "GET":
            msg = f"Read-only GitHubClient only permits GET requests, got {method.upper()!r}"
            raise ReadOnlyViolationError(msg)

        resolved_url = self._resolve_url(path_or_url)
        clean_url = self._scrub(resolved_url)
        cache_key = build_cache_key("GET", resolved_url, params)

        cached: CachedHTTPResponse | None = None
        if use_cache and self._cache_store is not None:
            cached = self._cache_store.get_http_cache(cache_key)

        req_headers = self._build_default_headers()
        if headers:
            req_headers.update(headers)
        if cached is not None:
            if cached.etag:
                req_headers["If-None-Match"] = cached.etag
            if cached.last_modified:
                req_headers["If-Modified-Since"] = cached.last_modified

        async def _send(client: httpx.AsyncClient) -> httpx.Response:
            return await client.get(resolved_url, params=params, headers=req_headers)

        response = await self._send_with_retries(
            _send,
            clean_url=clean_url,
            respect_rate_limit_before_send=(cached is None),
        )
        fetched_at = utc_now_iso()
        next_url = parse_next_link(response.headers.get("Link"))

        if response.status_code == 304 and cached is not None:
            effective_next_url = next_url or cached.next_url
            if self._cache_store is not None:
                self._cache_store.touch_http_cache(
                    cache_key,
                    etag=response.headers.get("ETag"),
                    last_modified=response.headers.get("Last-Modified"),
                    fetched_at=fetched_at,
                    next_url=next_url,
                )
            self.cache_hits += 1
            return FetchResult(
                data=json.loads(cached.body_json),
                status_code=cached.status_code,
                url=clean_url,
                fetched_at=fetched_at,
                from_cache=True,
                next_url=effective_next_url,
            )

        if response.status_code in {404, 410}:
            raise GitHubNotFoundError(
                response.status_code,
                clean_url,
                self._scrub(response.text[:300]),
            )

        if response.status_code >= 400:
            raise GitHubAPIError(
                response.status_code,
                clean_url,
                self._scrub(response.text[:300]),
            )

        body_text = response.text
        try:
            parsed = response.json()
        except ValueError as exc:
            raise GitHubAPIError(
                response.status_code,
                clean_url,
                f"Invalid JSON response: {exc}",
            ) from exc

        if use_cache and self._cache_store is not None:
            self._cache_store.put_http_cache(
                cache_key=cache_key,
                url=clean_url,
                etag=response.headers.get("ETag"),
                last_modified=response.headers.get("Last-Modified"),
                status_code=response.status_code,
                body_json=body_text,
                fetched_at=fetched_at,
                next_url=next_url,
            )

        return FetchResult(
            data=parsed,
            status_code=response.status_code,
            url=clean_url,
            fetched_at=fetched_at,
            from_cache=False,
            next_url=next_url,
        )

    async def get_json(
        self,
        path_or_url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        use_cache: bool = True,
    ) -> FetchResult:
        """Issue a read-only ``GET`` request and return `FetchResult`."""
        return await self.request(
            "GET",
            path_or_url,
            params=params,
            headers=headers,
            use_cache=use_cache,
        )

    async def paginate_get(
        self,
        path_or_url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        start_page: int = 1,
        max_pages: int | None = None,
        use_cache: bool = True,
    ) -> AsyncIterator[PageResult]:
        """Iterate paginated GitHub REST list endpoints following `Link: rel=\"next\"`."""
        current_url = path_or_url
        req_params: dict[str, Any] | None = dict(params) if params else {}
        if start_page > 1 and req_params is not None:
            req_params["page"] = start_page

        page_num = start_page
        pages_fetched = 0

        while True:
            result = await self.get_json(
                current_url,
                params=req_params,
                headers=headers,
                use_cache=use_cache,
            )
            items = result.data if isinstance(result.data, list) else []
            yield PageResult(
                items=[item for item in items if isinstance(item, dict)],
                page=page_num,
                url=result.url,
                fetched_at=result.fetched_at,
                from_cache=result.from_cache,
            )

            pages_fetched += 1
            if max_pages is not None and pages_fetched >= max_pages:
                break
            if not result.next_url:
                break

            current_url = result.next_url
            req_params = None
            page_num += 1

    async def _post_validated_graphql(
        self,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Internal GraphQL POST helper; callers must use `GitHubGraphQLClient`."""
        graphql_url = self._resolve_url("/graphql")
        clean_url = self._scrub(graphql_url)
        headers = self._build_default_headers()

        async def _send(client: httpx.AsyncClient) -> httpx.Response:
            return await client.post(graphql_url, json=dict(payload), headers=headers)

        response = await self._send_with_retries(_send, clean_url=clean_url)
        if response.status_code in {404, 410}:
            raise GitHubNotFoundError(
                response.status_code,
                clean_url,
                self._scrub(response.text[:300]),
            )
        if response.status_code >= 400:
            raise GitHubAPIError(
                response.status_code,
                clean_url,
                self._scrub(response.text[:300]),
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise GitHubAPIError(
                response.status_code,
                clean_url,
                f"Invalid JSON GraphQL response: {exc}",
            ) from exc
        if not isinstance(data, dict):
            raise GitHubAPIError(
                response.status_code,
                clean_url,
                "Expected JSON object in GraphQL response",
            )
        return data
