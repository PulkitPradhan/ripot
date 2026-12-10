"""Unit tests for `GitHubClient`, token resolution, rate-limiting, pagination, and caching."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any, Never

import httpx
import pytest
import respx
from pydantic import SecretStr

from ripot.config import Settings
from ripot.github.client import (
    GitHubAPIError,
    GitHubClient,
    GitHubClientError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    ReadOnlyViolationError,
    parse_next_link,
    resolve_github_token,
)
from ripot.storage.sqlite import SQLiteStore


def test_resolve_github_token_priority_and_gh_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings token takes precedence; `gh auth token` is used only as fallback."""
    called = False

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal called
        called = True
        return subprocess.CompletedProcess(
            args=["gh", "auth", "token"],
            returncode=0,
            stdout="gho_from_cli_12345\n",
            stderr="",
        )

    monkeypatch.setattr("ripot.github.client.shutil.which", lambda _: "/usr/bin/gh")
    monkeypatch.setattr("ripot.github.client.subprocess.run", fake_run)

    # 1. Settings token present -> gh CLI must NOT be called
    with_settings = Settings(github_token=SecretStr("ghp_from_settings_999"))
    resolved = resolve_github_token(with_settings, use_gh_cli=True)
    assert resolved is not None
    assert resolved.get_secret_value() == "ghp_from_settings_999"
    assert called is False

    # 2. Settings token absent & use_gh_cli=False -> None
    without_settings = Settings(github_token=None)
    assert resolve_github_token(without_settings, use_gh_cli=False) is None
    assert called is False

    # 3. Settings token absent & use_gh_cli=True -> gh CLI fallback
    fallback = resolve_github_token(without_settings, use_gh_cli=True)
    assert fallback is not None
    assert fallback.get_secret_value() == "gho_from_cli_12345"
    assert called is True


def test_parse_next_link() -> None:
    """`parse_next_link` extracts `rel="next"` URL across multi-link headers."""
    header = (
        '<https://api.github.com/repositories/1/issues?page=2>; rel="next", '
        '<https://api.github.com/repositories/1/issues?page=5>; rel="last"'
    )
    assert parse_next_link(header) == "https://api.github.com/repositories/1/issues?page=2"
    assert parse_next_link('<https://api.github.com/x?page=1>; rel="prev"') is None
    assert parse_next_link(None) is None


@pytest.mark.asyncio
async def test_client_rejects_mutating_rest_methods_and_masks_token() -> None:
    """REST client must reject non-GET methods and never leak tokens in repr/errors."""
    secret = "ghp_super_secret_token_never_leak_777"
    async with GitHubClient(token=SecretStr(secret)) as client:
        assert secret not in repr(client)
        for bad_method in ("POST", "PUT", "PATCH", "DELETE"):
            with pytest.raises(ReadOnlyViolationError):
                await client.request(bad_method, "/repos/acme/widget")


@pytest.mark.asyncio
async def test_pagination_across_link_next_headers() -> None:
    """`paginate_get` follows `Link: rel="next"` across multiple pages."""

    def issues_handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json=[{"number": 3}])
        return httpx.Response(
            200,
            json=[{"number": 1}, {"number": 2}],
            headers={
                "Link": '<https://api.github.com/repos/acme/widget/issues?page=2>; rel="next"'
            },
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/widget/issues").mock(
            side_effect=issues_handler
        )

        pages: list[tuple[int, list[int]]] = []
        async with GitHubClient() as client:
            async for page in client.paginate_get("/repos/acme/widget/issues"):
                pages.append((page.page, [int(item["number"]) for item in page.items]))

        assert pages == [(1, [1, 2]), (2, [3])]


@pytest.mark.asyncio
async def test_rate_limit_429_403_and_5xx_retries_with_sleep_hook() -> None:
    """Client retries 429 (Retry-After), rate-limit 403, 502/503, and transport errors."""
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.get("https://api.github.com/repos/acme/widget")
        route.side_effect = [
            httpx.Response(429, headers={"Retry-After": "4"}, text="rate limited"),
            httpx.Response(
                403,
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1010"},
                text="API rate limit exceeded",
            ),
            httpx.Response(503, text="bad gateway"),
            httpx.ConnectError("temporary network glitch"),
            httpx.Response(200, json={"full_name": "acme/widget"}),
        ]

        async with GitHubClient(
            token=SecretStr("ghp_secret_retry_token_999"),
            max_attempts=5,
            base_backoff_seconds=1.0,
            max_wait_seconds=60.0,
            sleep_fn=fake_sleep,
            clock_fn=lambda: 1000.0,
        ) as client:
            result = await client.get_json("/repos/acme/widget")
            assert result.data == {"full_name": "acme/widget"}

    assert len(slept) == 4
    assert slept[0] == 4.0  # Retry-After: 4
    assert slept[1] == 10.5  # X-RateLimit-Reset 1010 - 1000 + 0.5 buffer


@pytest.mark.asyncio
async def test_non_rate_limit_403_and_404_do_not_retry_and_scrub_token() -> None:
    """Non-rate-limit 403 and 404 fail immediately without retries or token exposure."""
    secret = "ghp_do_not_leak_in_errors_123"
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/private").mock(
            return_value=httpx.Response(
                403,
                headers={"X-RateLimit-Remaining": "4999"},
                text=f"Forbidden for token {secret}",
            )
        )
        mock_router.get("https://api.github.com/repos/acme/missing").mock(
            return_value=httpx.Response(404, text="Not Found")
        )

        async with GitHubClient(
            token=SecretStr(secret),
            max_attempts=4,
            sleep_fn=fake_sleep,
        ) as client:
            with pytest.raises(GitHubAPIError) as exc_403:
                await client.get_json("/repos/acme/private")
            assert exc_403.value.status_code == 403
            assert secret not in str(exc_403.value)

            with pytest.raises(GitHubNotFoundError) as exc_404:
                await client.get_json("/repos/acme/missing")
            assert exc_404.value.status_code == 404

    assert slept == []


@pytest.mark.asyncio
async def test_exhausted_rate_limit_retries_raise_rate_limit_error() -> None:
    """Exhausting retries on 429 raises `GitHubRateLimitError`."""
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/busy").mock(
            return_value=httpx.Response(429, headers={"Retry-After": "2"}, text="slow down")
        )

        async with GitHubClient(
            max_attempts=3,
            sleep_fn=fake_sleep,
        ) as client:
            with pytest.raises(GitHubRateLimitError) as exc_info:
                await client.get_json("/repos/acme/busy")
            assert exc_info.value.status_code == 429

    assert len(slept) == 2


@pytest.mark.asyncio
async def test_conditional_etag_cache_and_304_not_modified(tmp_path: Path) -> None:
    """Client stores ETag/Last-Modified, sends conditional headers, and handles 304."""
    secret = "fictional-local-credential"
    db_path = tmp_path / "cache.sqlite3"
    seen_if_none_match: list[str | None] = []
    seen_if_modified_since: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_if_none_match.append(request.headers.get("If-None-Match"))
        seen_if_modified_since.append(request.headers.get("If-Modified-Since"))
        if request.headers.get("If-None-Match") == '"etag-v1"':
            return httpx.Response(304, headers={"ETag": '"etag-v1"'})
        return httpx.Response(
            200,
            json={
                "full_name": "acme/widget",
                "stargazers_count": 99,
                "metadata": {"remarks": [f"prefix {secret} suffix"]},
            },
            headers={
                "ETag": '"etag-v1"',
                "Last-Modified": "Thu, 01 Jan 2026 00:00:00 GMT",
            },
        )

    with SQLiteStore(db_path) as store, respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/widget").mock(side_effect=handler)

        async with GitHubClient(token=SecretStr(secret), cache_store=store) as client:
            first = await client.get_json("/repos/acme/widget")
            assert first.from_cache is False
            assert first.data["stargazers_count"] == 99
            assert first.data["metadata"] == {"remarks": ["prefix [REDACTED] suffix"]}

            second = await client.get_json("/repos/acme/widget")
            assert second.from_cache is True
            assert second.status_code == 200
            assert second.data == first.data
            assert client.cache_hits == 1

        # Verify http_cache table has no auth headers or token
        rows: list[Any] = store.connection.execute("SELECT * FROM http_cache").fetchall()
        assert len(rows) == 1
        serialized = json.dumps(dict(rows[0]))
        assert secret not in serialized
        assert "Authorization" not in serialized

    assert seen_if_none_match == [None, '"etag-v1"']
    assert seen_if_modified_since == [None, "Thu, 01 Jan 2026 00:00:00 GMT"]


@pytest.mark.asyncio
async def test_proactive_wait_when_rate_limit_remaining_reaches_zero() -> None:
    """When `X-RateLimit-Remaining: 0` is observed, next request waits until reset."""
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/a").mock(
            return_value=httpx.Response(
                200,
                json={"name": "a"},
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1015"},
            )
        )
        mock_router.get("https://api.github.com/repos/acme/b").mock(
            return_value=httpx.Response(200, json={"name": "b"})
        )

        async with GitHubClient(
            sleep_fn=fake_sleep,
            clock_fn=lambda: 1000.0,
            max_wait_seconds=60.0,
        ) as client:
            await client.get_json("/repos/acme/a")
            assert slept == []
            await client.get_json("/repos/acme/b")
            assert slept == [15.5]


@pytest.mark.asyncio
async def test_304_cache_hit_preserves_next_url_for_pagination(tmp_path: Path) -> None:
    """`paginate_get` still follows cached `next_url` when `304` omits `Link` header."""
    db_path = tmp_path / "paginated_cache.sqlite3"
    page1_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal page1_calls
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json=[{"number": 2}])
        page1_calls += 1
        if request.headers.get("If-None-Match") == '"p1-etag"':
            # Omit Link header on 304 to verify cached next_url is preserved
            return httpx.Response(304, headers={"ETag": '"p1-etag"'})
        return httpx.Response(
            200,
            json=[{"number": 1}],
            headers={
                "ETag": '"p1-etag"',
                "Link": '<https://api.github.com/repos/acme/widget/issues?page=2>; rel="next"',
            },
        )

    with SQLiteStore(db_path) as store, respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/widget/issues").mock(side_effect=handler)

        async with GitHubClient(cache_store=store) as client:
            first_pages = [
                (p.page, [int(i["number"]) for i in p.items], p.from_cache)
                async for p in client.paginate_get("/repos/acme/widget/issues")
            ]
            assert first_pages == [(1, [1], False), (2, [2], False)]

            second_pages = [
                (p.page, [int(i["number"]) for i in p.items], p.from_cache)
                async for p in client.paginate_get("/repos/acme/widget/issues")
            ]
            assert second_pages == [(1, [1], True), (2, [2], False)]
            assert page1_calls == 2


@pytest.mark.asyncio
async def test_concurrent_proactive_rate_limit_wait_uses_lock() -> None:
    """Concurrent tasks wait on the proactive rate-limit lock before proceeding."""
    events: list[str] = []
    sleep_started = asyncio.Event()
    release_sleep = asyncio.Event()

    async def gated_sleep(seconds: float) -> None:
        events.append(f"sleep:{seconds}")
        sleep_started.set()
        await release_sleep.wait()
        events.append("sleep_done")

    def handler(request: httpx.Request) -> httpx.Response:
        events.append(f"req:{request.url.path}")
        return httpx.Response(200, json={"ok": True})

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/a").mock(
            return_value=httpx.Response(
                200,
                json={"ok": True},
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1010"},
            )
        )
        mock_router.get("https://api.github.com/repos/acme/b").mock(side_effect=handler)
        mock_router.get("https://api.github.com/repos/acme/c").mock(side_effect=handler)

        async with GitHubClient(
            concurrency=4,
            sleep_fn=gated_sleep,
            clock_fn=lambda: 1000.0,
            max_wait_seconds=60.0,
        ) as client:
            await client.get_json("/repos/acme/a")
            task_b = asyncio.create_task(client.get_json("/repos/acme/b"))
            await sleep_started.wait()
            task_c = asyncio.create_task(client.get_json("/repos/acme/c"))
            await asyncio.sleep(0)
            # Neither /b nor /c should fire while the proactive rate-limit sleep is active
            assert events == ["sleep:10.5"]

            release_sleep.set()
            await asyncio.gather(task_b, task_c)

    assert events[0] == "sleep:10.5"
    assert events[1] == "sleep_done"
    assert sorted(events[2:]) == ["req:/repos/acme/b", "req:/repos/acme/c"]


@pytest.mark.parametrize(
    "destination",
    [
        "https://other.example/api",
        "https://api.github.com.example/api",
        "http://api.github.com/api",
        "https://api.github.com:8443/api",
        "https://user@api.github.com/api",
        "//api.github.com/api",
        "https://[broken",
        "https:/api.github.com/api",
    ],
)
def test_url_boundary_rejects_unapproved_destinations(destination: str) -> None:
    client = GitHubClient()
    with pytest.raises(GitHubClientError):
        client._resolve_url(destination)


@pytest.mark.asyncio
async def test_same_origin_redirect_keeps_client_auth_and_relative_pagination() -> None:
    visited: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        visited.append(str(request.url))
        assert request.headers.get("Authorization") == "Bearer unit-test-placeholder"
        if request.url.path == "/first":
            return httpx.Response(301, headers={"Location": "/renamed"})
        if not request.url.params.get("page"):
            return httpx.Response(200, json=[{"id": 1}], headers={"Link": '<?page=2>; rel="next"'})
        return httpx.Response(200, json=[{"id": 2}])

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handle)) as transport_client,
        GitHubClient(
            token=SecretStr("unit-test-placeholder"), http_client=transport_client
        ) as client,
    ):
        pages = [page.items async for page in client.paginate_get("/first", max_pages=2)]
    assert pages == [[{"id": 1}], [{"id": 2}]]
    assert visited == [
        "https://api.github.com/first",
        "https://api.github.com/renamed",
        "https://api.github.com/renamed?page=2",
    ]


@pytest.mark.asyncio
async def test_anonymous_requests_ignore_inherited_auth_and_allow_explicit_enterprise() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://enterprise.example:8443/api/v3/repos/acme/widget"
        assert "Authorization" not in request.headers
        assert request.headers["Host"] == "enterprise.example:8443"
        return httpx.Response(200, json={})

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(handle),
            auth=("unused-username", "unused-password"),
        ) as transport_client,
        GitHubClient(
            base_url="https://enterprise.example:8443/api/v3", http_client=transport_client
        ) as client,
    ):
        await client.get_json("/repos/acme/widget")


def test_token_resolution_defaults_to_anonymous(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ripot.github.client.shutil.which", lambda _name: "/mock/gh")

    def unexpected_gh(*args: object, **kwargs: object) -> Never:
        pytest.fail("Default settings must not read GitHub CLI credentials")

    monkeypatch.setattr("ripot.github.client.subprocess.run", unexpected_gh)
    assert resolve_github_token(Settings(github_token=None)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    [
        {"Location": "https://other.example/next"},
        {"Location": "http://api.github.com/next"},
        {"Location": "/repos/other/repo/issues"},
        {"Link": '<https://other.example/next>; rel="next"'},
        {"Link": '<https://api.github.com:9443/next>; rel="next"'},
        {"Link": '</repositories/20/issues>; rel="next"'},
    ],
)
async def test_unapproved_follow_up_stops_at_initial_response(metadata: dict[str, str]) -> None:
    path = "/repos/acme/widget/issues"
    allowed_paths = path, "/repositories/10/issues"
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.path == path
        return httpx.Response(302 if "Location" in metadata else 200, json=[], headers=metadata)

    async with (
        httpx.AsyncClient(
            transport=httpx.MockTransport(handle), follow_redirects=True
        ) as transport_client,
        GitHubClient(http_client=transport_client) as client,
    ):
        with pytest.raises(GitHubClientError):
            async for _ in client.paginate_get(path, allowed_paths=allowed_paths):
                pytest.fail("A page with an unapproved follow-up URL must be rejected")
    assert calls == 1


@pytest.mark.asyncio
async def test_unauthorized_error_excludes_upstream_message() -> None:
    secret = "test-opaque-credential"

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {secret}"
        assert request.headers["Accept"] == "application/vnd.github.raw+json"
        return httpx.Response(401, text=secret)

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(handle)) as transport_client,
        GitHubClient(token=SecretStr(secret), http_client=transport_client) as client,
    ):
        with pytest.raises(GitHubAPIError, match="rejected the credential") as exc:
            await client.get_json(
                "/repos/acme/widget", headers={"Accept": "application/vnd.github.raw+json"}
            )
    assert secret not in str(exc.value)
