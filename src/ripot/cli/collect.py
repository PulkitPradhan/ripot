"""CLI command (`ripot collect`) for read-only GitHub issue & evidence collection."""

from __future__ import annotations

import asyncio
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ripot.config import get_settings
from ripot.github.client import GitHubClient, GitHubClientError, resolve_github_token
from ripot.github.collector import GitHubCollector, parse_repo_slug
from ripot.github.models import CollectionSummary, IssueStateFilter
from ripot.github.sanitizer import scrub_secrets
from ripot.storage.sqlite import SQLiteStore


class CliIssueState(StrEnum):
    """Allowed issue state filters for `ripot collect`."""

    ALL = "all"
    OPEN = "open"
    CLOSED = "closed"


_STATE_FILTER_MAP: dict[CliIssueState, IssueStateFilter] = {
    CliIssueState.ALL: "all",
    CliIssueState.OPEN: "open",
    CliIssueState.CLOSED: "closed",
}


async def _run_collection(
    *,
    repo: str,
    limit: int,
    state: IssueStateFilter,
    db_path: Path,
    export_jsonl: Path | None,
    concurrency: int,
    resume: bool,
    use_gh_cli: bool | None,
    include_graphql: bool,
) -> CollectionSummary:
    settings = get_settings()
    token = resolve_github_token(settings, use_gh_cli=use_gh_cli)

    with SQLiteStore(db_path) as store:
        async with GitHubClient(
            token=token,
            cache_store=store,
            concurrency=concurrency,
        ) as client:
            collector = GitHubCollector(
                client=client,
                store=store,
                concurrency=concurrency,
                include_graphql=include_graphql,
            )
            summary = await collector.collect_repository(
                repo,
                limit=limit,
                state=state,
                resume=resume,
            )

        if export_jsonl is not None:
            exported_count = store.export_jsonl(export_jsonl, repo_full_name=summary.repo)
            summary.exported_jsonl_path = str(export_jsonl)
            summary.exported_bundles = exported_count

    return summary


def render_collection_summary(
    summary: CollectionSummary,
    *,
    db_path: Path,
    console: Console,
) -> None:
    """Render a concise Rich summary table for a completed collection run."""
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Metric", style="bold cyan", no_wrap=True)
    table.add_column("Value")

    table.add_row("Repository", summary.repo)
    table.add_row("Run ID", summary.run_id)
    table.add_row("State Filter", summary.state_filter)
    table.add_row("Resumed From Page", str(summary.resumed_from_page))
    table.add_row("Issues Saved", str(summary.issues_saved))
    table.add_row("PRs Skipped (/issues)", str(summary.prs_skipped_from_issues_endpoint))
    table.add_row("Comments Saved", str(summary.comments_saved))
    table.add_row("Timeline Events Saved", str(summary.timeline_events_saved))
    table.add_row("Related PRs Saved", str(summary.related_prs_saved))
    table.add_row("HTTP Cache Hits (304)", str(summary.cache_hits))
    table.add_row("Handled Missing/API Errors", str(summary.errors_handled))
    table.add_row("SQLite DB", str(db_path))
    if summary.exported_jsonl_path is not None:
        table.add_row(
            "JSONL Export",
            f"{summary.exported_jsonl_path} ({summary.exported_bundles} bundles)",
        )

    console.print(Panel(table, title="[bold]ripot collect[/bold]", expand=False))


def collect_command(
    repo: Annotated[
        str,
        typer.Option(
            "--repo",
            "-r",
            help="Target GitHub repository in OWNER/REPO format.",
        ),
    ],
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            "-l",
            min=1,
            help="Maximum number of issues to collect.",
        ),
    ] = 20,
    state: Annotated[
        CliIssueState,
        typer.Option(
            "--state",
            "-s",
            help="Issue state filter (all, open, closed).",
        ),
    ] = CliIssueState.ALL,
    db: Annotated[
        Path | None,
        typer.Option(
            "--db",
            help="Path to the SQLite database file (defaults to Settings.db_path).",
        ),
    ] = None,
    export_jsonl: Annotated[
        Path | None,
        typer.Option(
            "--export-jsonl",
            help="Optional path to export joined issue bundles as JSONL.",
        ),
    ] = None,
    concurrency: Annotated[
        int,
        typer.Option(
            "--concurrency",
            min=1,
            max=20,
            help="Maximum concurrent GitHub API requests.",
        ),
    ] = 5,
    no_resume: Annotated[
        bool,
        typer.Option(
            "--no-resume",
            help="Start a fresh collection run instead of resuming an incomplete run.",
        ),
    ] = False,
    use_gh_cli: Annotated[
        bool | None,
        typer.Option(
            "--use-gh-cli/--no-gh-cli",
            help="Opt in to GitHub CLI credentials when a dedicated token is unset.",
        ),
    ] = None,
    graphql: Annotated[
        bool,
        typer.Option(
            "--graphql/--no-graphql",
            help="Enable optional read-only GraphQL enrichment for closing PR references.",
        ),
    ] = False,
) -> None:
    """Collect read-only repository metadata, issues, comments, timelines, and linked PRs."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        owner, name = parse_repo_slug(repo)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    settings = get_settings()
    db_path = db or settings.db_path
    state_filter = _STATE_FILTER_MAP[state]

    try:
        summary = asyncio.run(
            _run_collection(
                repo=f"{owner}/{name}",
                limit=limit,
                state=state_filter,
                db_path=db_path,
                export_jsonl=export_jsonl,
                concurrency=concurrency,
                resume=not no_resume,
                use_gh_cli=use_gh_cli,
                include_graphql=graphql,
            )
        )
    except GitHubClientError as exc:
        err_console.print(f"[red]GitHub collection failed:[/red] {scrub_secrets(str(exc))}")
        raise typer.Exit(code=1) from exc

    render_collection_summary(summary, db_path=db_path, console=console)
