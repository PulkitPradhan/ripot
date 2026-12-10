"""Unit tests for the read-only GitHub GraphQL adapter."""

from __future__ import annotations

import httpx
import pytest
import respx
from pydantic import SecretStr

from ripot.github.client import GitHubClient
from ripot.github.graphql import (
    GitHubGraphQLClient,
    GraphQLReadOnlyError,
    GraphQLResponseError,
    extract_page_info,
    validate_readonly_graphql,
)


def test_validate_readonly_graphql_allows_queries_and_blocks_mutations() -> None:
    """GraphQL validator permits read-only queries and rejects mutations/subscriptions."""
    validate_readonly_graphql("query { viewer { login } }")
    validate_readonly_graphql('{ repository(owner: "a", name: "b") { id } }')
    validate_readonly_graphql(
        """
        # Comment mentioning mutation and subscription
        query Search($q: String!) {
          search(query: "mutation subscription", type: ISSUE, first: 5) {
            issueCount
          }
        }
        """
    )

    for forbidden in (
        "",
        "   ",
        "query",
        "mutation { addComment(input: {}) { clientMutationId } }",
        "mutation AddLabel($id: ID!) { addLabelsToLabelable(input: {}) { id } }",
        "subscription { issueUpdated { id } }",
        "query Q { viewer { login } }\nmutation M { deleteIssue(input: {}) { id } }",
    ):
        with pytest.raises(GraphQLReadOnlyError):
            validate_readonly_graphql(forbidden)


@pytest.mark.asyncio
async def test_graphql_client_rejects_mutation_without_network_call() -> None:
    """`GitHubGraphQLClient.query` must reject mutations before making any HTTP call."""
    with respx.mock(assert_all_called=False) as mock_router:
        route = mock_router.post("https://api.github.com/graphql").mock(
            return_value=httpx.Response(200, json={"data": {}})
        )
        async with GitHubClient() as client:
            gql = GitHubGraphQLClient(client)
            with pytest.raises(GraphQLReadOnlyError):
                await gql.query("mutation { createIssue(input: {}) { id } }")
        assert route.call_count == 0


@pytest.mark.asyncio
async def test_graphql_pagination_and_error_handling() -> None:
    """`paginate_connection` follows `pageInfo { hasNextPage endCursor }` across pages."""
    query = """
    query RepoPRs($owner: String!, $name: String!, $cursor: String) {
      repository(owner: $owner, name: $name) {
        pullRequests(first: 2, after: $cursor) {
          pageInfo { hasNextPage endCursor }
          nodes { number }
        }
      }
    }
    """

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post("https://api.github.com/graphql")
        route.side_effect = [
            httpx.Response(
                200,
                json={
                    "data": {
                        "repository": {
                            "pullRequests": {
                                "pageInfo": {"hasNextPage": True, "endCursor": "cursor-1"},
                                "nodes": [{"number": 10}, {"number": 11}],
                            }
                        }
                    }
                },
            ),
            httpx.Response(
                200,
                json={
                    "data": {
                        "repository": {
                            "pullRequests": {
                                "pageInfo": {"hasNextPage": False, "endCursor": "cursor-2"},
                                "nodes": [{"number": 12}],
                            }
                        }
                    }
                },
            ),
        ]

        pr_numbers: list[int] = []
        async with GitHubClient() as client:
            gql = GitHubGraphQLClient(client)
            async for page in gql.paginate_connection(
                query,
                connection_path=("repository", "pullRequests"),
                variables={"owner": "acme", "name": "widget"},
            ):
                pi = extract_page_info(page, ("repository", "pullRequests"))
                nodes = page["repository"]["pullRequests"]["nodes"]
                pr_numbers.extend(int(n["number"]) for n in nodes)
                if not pi.has_next_page:
                    assert pi.end_cursor == "cursor-2"

        assert pr_numbers == [10, 11, 12]


@pytest.mark.asyncio
async def test_graphql_raises_on_top_level_errors_without_data() -> None:
    """GraphQL errors without data raise `GraphQLResponseError`."""
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.github.com/graphql").mock(
            return_value=httpx.Response(
                200,
                json={"errors": [{"message": "Could not resolve to a Repository"}]},
            )
        )
        async with GitHubClient() as client:
            gql = GitHubGraphQLClient(client)
            with pytest.raises(GraphQLResponseError, match="Could not resolve"):
                await gql.query("query { viewer { login } }")


@pytest.mark.asyncio
async def test_graphql_transport_validates_the_operation_at_send_boundary() -> None:
    with respx.mock(assert_all_called=False) as mock_router:
        route = mock_router.post("https://api.github.com/graphql").mock(
            return_value=httpx.Response(200, json={})
        )
        async with GitHubClient() as client:
            with pytest.raises(GraphQLReadOnlyError):
                await client._post_validated_graphql({"query": "subscription { viewer { login } }"})
        assert not route.called


@pytest.mark.asyncio
async def test_graphql_response_redacts_configured_credential() -> None:
    secret = "fictional-local-credential"
    payload = {"data": {"repository": {"description": f"prefix {secret} suffix"}}}
    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.github.com/graphql").mock(
            return_value=httpx.Response(200, json=payload)
        )
        async with GitHubClient(token=SecretStr(secret)) as client:
            result = await GitHubGraphQLClient(client).query(
                'query { repository(owner: "a", name: "b") { description } }'
            )

    assert result == {"repository": {"description": "prefix [REDACTED] suffix"}}
