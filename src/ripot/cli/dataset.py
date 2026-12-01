"""CLI commands (`ripot dataset ...`) for dataset assembly, validation, stats, and export."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ripot.cli.annotate import annotate_command
from ripot.config import get_settings
from ripot.datasets.builder import build_dataset_from_sqlite
from ripot.datasets.schema import ClassificationLabel
from ripot.datasets.store import (
    DatasetStats,
    compute_dataset_stats,
    load_samples_jsonl,
    save_samples_jsonl,
    validate_dataset_file,
    write_manifest,
)
from ripot.discovery.sources import GHArchiveFetchError, fetch_gharchive_sample
from ripot.github.collector import parse_repo_slug
from ripot.github.sanitizer import scrub_secrets

dataset_app = typer.Typer(
    name="dataset",
    help="Build, validate, inspect, export, and sample ripot datasets.",
    no_args_is_help=True,
)


class ExportFormat(StrEnum):
    """Supported output formats for `ripot dataset export`."""

    JSONL = "jsonl"
    MANIFEST = "manifest"


def _render_counts_table(title: str, counts: dict[str, int]) -> Table:
    table = Table(title=title, show_lines=False)
    table.add_column("Key", style="cyan")
    table.add_column("Count", justify="right")
    if not counts:
        table.add_row("-", "0")
        return table
    for key, value in counts.items():
        table.add_row(key, str(value))
    return table


def _render_stats(stats: DatasetStats, console: Console) -> None:
    overview = Table(show_header=False, box=None, padding=(0, 2))
    overview.add_column("Metric", style="bold cyan", no_wrap=True)
    overview.add_column("Value")

    overview.add_row("Total Samples", str(stats.total_samples))
    overview.add_row("Weakly Labelled", str(stats.weak_vs_verified.get("weakly_labelled", 0)))
    overview.add_row("Human Verified", str(stats.weak_vs_verified.get("human_verified", 0)))
    overview.add_row("Unlabelled", str(stats.weak_vs_verified.get("unlabelled", 0)))
    overview.add_row("Disputed", str(stats.weak_vs_verified.get("disputed", 0)))
    overview.add_row(
        "Completeness (mean / min / max)",
        (
            f"{stats.mean_completeness_score:.4f} / "
            f"{stats.min_completeness_score:.4f} / "
            f"{stats.max_completeness_score:.4f}"
        ),
    )

    console.print(Panel(overview, title="[bold]ripot dataset stats[/bold]", expand=False))
    console.print(_render_counts_table("By Review Status", stats.by_review_status))
    console.print(_render_counts_table("By Target Status", stats.by_status))
    console.print(_render_counts_table("By Repository", stats.by_repo))
    console.print(_render_counts_table("By Issue State", stats.by_issue_state))


@dataset_app.command(name="build")
def build_command(
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Destination JSONL path for built dataset samples.",
        ),
    ],
    db: Annotated[
        Path | None,
        typer.Option(
            "--db",
            help="Path to the collected SQLite database (defaults to Settings.db_path).",
        ),
    ] = None,
    repo: Annotated[
        str | None,
        typer.Option(
            "--repo",
            "-r",
            help="Optional OWNER/REPO filter.",
        ),
    ] = None,
    weak_label: Annotated[
        bool,
        typer.Option(
            "--weak-label/--no-weak-label",
            help="Run heuristic weak-labelling pass (never sets human_verified).",
        ),
    ] = False,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Optional path to write a safe JSON dataset manifest.",
        ),
    ] = None,
) -> None:
    """Build versioned `DatasetSample` JSONL records from a collected SQLite store."""
    console = Console()
    err_console = Console(stderr=True)
    settings = get_settings()
    db_path = db or settings.db_path

    if not db_path.is_file():
        err_console.print(f"[red]Error:[/red] SQLite database not found: {db_path}")
        raise typer.Exit(code=2)

    repo_slug: str | None = None
    if repo is not None:
        try:
            owner, name = parse_repo_slug(repo)
            repo_slug = f"{owner}/{name}"
        except ValueError as exc:
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=2) from exc

    samples = build_dataset_from_sqlite(
        db_path,
        repo_full_name=repo_slug,
        weak_label=weak_label,
    )
    written = save_samples_jsonl(samples, output)
    manifest_obj = (
        write_manifest(samples, processed_path=output, manifest_path=manifest)
        if manifest is not None
        else None
    )

    summary = Table(show_header=False, box=None, padding=(0, 2))
    summary.add_column("Metric", style="bold cyan", no_wrap=True)
    summary.add_column("Value")
    summary.add_row("SQLite DB", str(db_path))
    summary.add_row("Repo Filter", repo_slug or "all")
    summary.add_row("Weak Labelling", "enabled (weakly_labelled)" if weak_label else "disabled")
    summary.add_row("Samples Written", str(written))
    summary.add_row("Output JSONL", str(output))
    if manifest_obj is not None and manifest is not None:
        summary.add_row("Manifest", f"{manifest} (sha256={manifest_obj.processed_sha256[:12]}...)")

    console.print(Panel(summary, title="[bold]ripot dataset build[/bold]", expand=False))


@dataset_app.command(name="stats")
def stats_command(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Input JSONL dataset file.",
        ),
    ],
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Emit machine-readable JSON statistics.",
        ),
    ] = False,
) -> None:
    """Compute and display dataset statistics across labels, provenance, and completeness."""
    err_console = Console(stderr=True)
    if not input_path.is_file():
        err_console.print(f"[red]Error:[/red] Dataset file not found: {input_path}")
        raise typer.Exit(code=2)

    try:
        samples = load_samples_jsonl(input_path)
    except ValueError as exc:
        err_console.print(f"[red]Failed to load dataset:[/red] {scrub_secrets(str(exc))}")
        raise typer.Exit(code=1) from exc

    stats = compute_dataset_stats(samples)
    if json_output:
        typer.echo(stats.model_dump_json(indent=2))
        return

    _render_stats(stats, Console())


@dataset_app.command(name="validate")
def validate_command(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Input JSONL dataset file to validate.",
        ),
    ],
) -> None:
    """Validate dataset schema, unique sample IDs, evidence IDs, and provenance invariants."""
    console = Console()
    err_console = Console(stderr=True)
    if not input_path.is_file():
        err_console.print(f"[red]Error:[/red] Dataset file not found: {input_path}")
        raise typer.Exit(code=2)

    report = validate_dataset_file(input_path)

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Metric", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Input File", str(input_path))
    table.add_row("Total Rows", str(report.total_rows))
    table.add_row("Valid Samples", str(report.valid_samples))
    table.add_row("Errors", str(len(report.errors)))
    table.add_row("Status", "[green]VALID[/green]" if report.valid else "[red]INVALID[/red]")

    console.print(Panel(table, title="[bold]ripot dataset validate[/bold]", expand=False))

    if not report.valid:
        for err in report.errors[:20]:
            err_console.print(f"[red]- {scrub_secrets(err)}[/red]")
        if len(report.errors) > 20:
            err_console.print(f"[red]... and {len(report.errors) - 20} more errors[/red]")
        raise typer.Exit(code=1)


@dataset_app.command(name="export")
def export_command(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Source JSONL dataset file.",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Destination path for exported JSONL or manifest.",
        ),
    ],
    verified_only: Annotated[
        bool,
        typer.Option(
            "--verified-only",
            help="Include only samples with `provenance.review_status == 'human_verified'`.",
        ),
    ] = False,
    status: Annotated[
        ClassificationLabel | None,
        typer.Option(
            "--status",
            help="Optional filter on `target.status`.",
        ),
    ] = None,
    export_format: Annotated[
        ExportFormat,
        typer.Option(
            "--format",
            help="Export output format (jsonl or manifest).",
        ),
    ] = ExportFormat.JSONL,
) -> None:
    """Filter and export dataset samples as JSONL or a safe aggregate manifest."""
    console = Console()
    err_console = Console(stderr=True)
    if not input_path.is_file():
        err_console.print(f"[red]Error:[/red] Dataset file not found: {input_path}")
        raise typer.Exit(code=2)

    if export_format == ExportFormat.MANIFEST and (verified_only or status is not None):
        err_console.print(
            "[red]Error:[/red] `--format manifest` cannot be combined with `--verified-only` "
            "or `--status` because the manifest SHA-256 hashes `--input`. "
            "Export filtered JSONL first, then generate a manifest from it."
        )
        raise typer.Exit(code=1)

    try:
        samples = load_samples_jsonl(input_path)
    except ValueError as exc:
        err_console.print(f"[red]Failed to load dataset:[/red] {scrub_secrets(str(exc))}")
        raise typer.Exit(code=1) from exc

    filtered = [
        sample
        for sample in samples
        if (not verified_only or sample.provenance.review_status == "human_verified")
        and (status is None or sample.target.status == status)
    ]

    if export_format == ExportFormat.JSONL:
        written = save_samples_jsonl(filtered, output)
        detail = f"{written} samples written to {output}"
    else:
        manifest = write_manifest(filtered, processed_path=input_path, manifest_path=output)
        detail = f"Manifest written to {output} ({manifest.total_samples} samples)"

    summary = Table(show_header=False, box=None, padding=(0, 2))
    summary.add_column("Metric", style="bold cyan", no_wrap=True)
    summary.add_column("Value")
    summary.add_row("Input File", str(input_path))
    summary.add_row("Total Loaded", str(len(samples)))
    summary.add_row("Filtered Count", str(len(filtered)))
    summary.add_row("Verified Only", str(verified_only))
    summary.add_row("Status Filter", status.value if status is not None else "none")
    summary.add_row("Format", export_format.value)
    summary.add_row("Output", detail)

    console.print(Panel(summary, title="[bold]ripot dataset export[/bold]", expand=False))


@dataset_app.command(name="fetch-gharchive")
def fetch_gharchive_command(
    hour: Annotated[
        str,
        typer.Option(
            "--hour",
            help="GH Archive hour slug in YYYY-MM-DD-H format (H in 0..23).",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Destination JSONL path for bounded sampled events.",
        ),
    ],
    limit: Annotated[
        int,
        typer.Option(
            "--limit",
            min=1,
            help="Maximum number of matching events to retain.",
        ),
    ] = 200,
) -> None:
    """Stream a bounded sample of issue/PR events from GH Archive."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        summary = fetch_gharchive_sample(hour_slug=hour, output_path=output, limit=limit)
    except (GHArchiveFetchError, httpx.HTTPError, ValueError) as exc:
        err_console.print(f"[red]GH Archive fetch failed:[/red] {scrub_secrets(str(exc))}")
        raise typer.Exit(code=1) from exc

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Metric", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Hour Slug", summary.hour_slug)
    table.add_row("Source URL", summary.source_url)
    table.add_row("Lines Scanned", str(summary.lines_scanned))
    table.add_row("Events Saved", str(summary.events_saved))
    table.add_row("Limit", str(summary.limit))
    table.add_row("Output JSONL", summary.output_path)

    console.print(Panel(table, title="[bold]ripot dataset fetch-gharchive[/bold]", expand=False))


dataset_app.command(name="annotate")(annotate_command)
