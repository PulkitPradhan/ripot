"""Interactive terminal annotation workflow (`ripot dataset annotate`)."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ripot.datasets.schema import (
    AnnotationProvenance,
    ClassificationLabel,
    DatasetSample,
    DatasetTarget,
    ReviewStatus,
    validate_sample_invariants,
)
from ripot.datasets.store import load_samples_jsonl, save_samples_jsonl
from ripot.github.models import utc_now_iso
from ripot.github.sanitizer import sanitize_optional_text, sanitize_text, scrub_secrets

DEFAULT_CANDIDATES_PATH = Path("data/processed/candidates.jsonl")
DEFAULT_VERIFIED_PATH = Path("data/processed/human_verified.jsonl")
LABEL_CHOICES: tuple[ClassificationLabel, ...] = tuple(ClassificationLabel)

_BODY_PREVIEW_CHARS = 600
_EVIDENCE_PREVIEW_CHARS = 100


def resolve_annotator(annotator: str | None) -> str:
    """Resolve and validate the annotator identifier from CLI input or `$USER`."""
    if annotator is None:
        raw = (os.environ.get("USER") or "").strip() or "local-annotator"
    else:
        raw = annotator.strip()
        if not raw:
            msg = "--annotator must be a non-empty string."
            raise ValueError(msg)
    cleaned = sanitize_text(raw, max_length=256).strip()
    if not cleaned:
        msg = "--annotator must contain printable characters."
        raise ValueError(msg)
    return cleaned


def _sanitize_display(value: str | None) -> str:
    """Strip control and ANSI/C1 escape sequences before terminal rendering."""
    return sanitize_text(value)


def _safe_text(value: str | None) -> Text:
    """Create a Rich `Text` object from display-sanitized external text."""
    return Text(_sanitize_display(value))


def _truncate_preview(
    text: str,
    max_chars: int,
    *,
    collapse_whitespace: bool = False,
) -> tuple[str, bool]:
    """Return a bounded display preview of `text` and whether it was truncated."""
    normalized = " ".join(text.split()) if collapse_whitespace else text
    if len(normalized) <= max_chars:
        return normalized, False
    return f"{normalized[:max_chars].rstrip()}...", True


def _parse_classification_choice(raw: str) -> ClassificationLabel | None:
    """Parse a 1..7 index or case-insensitive `ClassificationLabel` name."""
    token = raw.strip()
    if not token:
        return None
    if token.isascii() and token.isdigit():
        idx = int(token)
        if 1 <= idx <= len(LABEL_CHOICES):
            return LABEL_CHOICES[idx - 1]
        return None
    upper = token.upper()
    for label in LABEL_CHOICES:
        if label.value == upper:
            return label
    return None


def _parse_secondary_conditions(raw: str) -> list[ClassificationLabel]:
    """Parse comma-separated secondary classification labels or indices."""
    stripped = raw.strip()
    if not stripped:
        return []
    result: list[ClassificationLabel] = []
    seen: set[ClassificationLabel] = set()
    for part in stripped.split(","):
        token = part.strip()
        if not token:
            continue
        label = _parse_classification_choice(token)
        if label is None:
            safe_token = _sanitize_display(token)
            msg = (
                f"Invalid secondary condition {safe_token!r}. "
                f"Use comma-separated indices 1..{len(LABEL_CHOICES)} or label names."
            )
            raise ValueError(msg)
        if label not in seen:
            seen.add(label)
            result.append(label)
    return result


def _parse_evidence_ids(raw: str, valid_ids: Sequence[str]) -> list[str]:
    """Parse comma-separated evidence IDs or 1-based indices against `valid_ids`."""
    stripped = raw.strip()
    if not stripped:
        return []

    valid_set = set(valid_ids)
    selected: list[str] = []
    seen: set[str] = set()

    for part in stripped.split(","):
        token = part.strip()
        if not token:
            continue
        if not valid_ids:
            safe_token = _sanitize_display(token)
            msg = (
                f"Unknown evidence ID or index {safe_token!r} "
                "(no evidence items available; press Enter for none)."
            )
            raise ValueError(msg)
        if token in valid_set:
            resolved = token
        elif token.isascii() and token.isdigit():
            idx = int(token)
            if 1 <= idx <= len(valid_ids):
                resolved = valid_ids[idx - 1]
            else:
                safe_token = _sanitize_display(token)
                msg = (
                    f"Evidence index {safe_token!r} out of range "
                    f"(expected 1..{len(valid_ids)} or valid evidence ID)."
                )
                raise ValueError(msg)
        else:
            safe_token = _sanitize_display(token)
            safe_valid = ", ".join(_sanitize_display(eid) for eid in valid_ids)
            msg = f"Unknown evidence ID {safe_token!r}. Valid IDs: {safe_valid}."
            raise ValueError(msg)

        if resolved not in seen:
            seen.add(resolved)
            selected.append(resolved)

    return selected


def _parse_uncertainty_choice(raw: str, *, mark_disputed: bool) -> tuple[bool, ReviewStatus]:
    """Parse uncertainty input into `(uncertainty_flag, review_status)`."""
    token = raw.strip().lower()
    if token in {"n", "no", "false", "0"}:
        return False, "human_verified"
    if token in {"y", "yes", "true", "1", "u"}:
        status: ReviewStatus = "disputed" if mark_disputed else "human_verified"
        return True, status
    if token in {"d", "disputed"}:
        return True, "disputed"
    msg = "Please enter 'y' (uncertain), 'd' (disputed), or 'n' (certain)."
    raise ValueError(msg)


def _save_samples_atomic(samples: Sequence[DatasetSample], output_path: Path) -> int:
    """Validate and atomically write `samples` to `output_path` via temp file + `os.replace`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        count = save_samples_jsonl(samples, tmp_path)
        os.replace(tmp_path, output_path)
        return count
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _render_sample_view(
    sample: DatasetSample,
    *,
    existing: DatasetSample | None,
    index: int,
    total: int,
    console: Console,
) -> None:
    """Render a candidate sample, policy, evidence table, PRs, and provenance safely."""
    console.print()
    safe_sample_id = escape(_sanitize_display(sample.sample_id))
    console.rule(f"[bold cyan]Sample {index}/{total}: {safe_sample_id}[/bold cyan]")

    header = Table(show_header=False, box=None, padding=(0, 2))
    header.add_column("Field", style="bold cyan", no_wrap=True)
    header.add_column("Value")
    header.add_row("Sample ID", _safe_text(sample.sample_id))
    header.add_row("Repository", _safe_text(sample.repo_full_name))
    header.add_row("Title", _safe_text(sample.issue_title))
    header.add_row("Issue State", _safe_text(sample.issue_state))
    header.add_row("State Reason", _safe_text(sample.state_reason or "-"))
    header.add_row("Observed At", _safe_text(sample.observed_at))
    header.add_row(
        "Assignees",
        _safe_text(", ".join(sample.assignees) if sample.assignees else "-"),
    )
    header.add_row("Labels", _safe_text(", ".join(sample.labels) if sample.labels else "-"))
    header.add_row("HTML URL", _safe_text(sample.html_url))
    missing_str = (
        ", ".join(sample.completeness.missing_evidence)
        if sample.completeness.missing_evidence
        else "none"
    )
    header.add_row(
        "Completeness",
        _safe_text(f"{sample.completeness.completeness_score:.2f} (missing: {missing_str})"),
    )
    console.print(Panel(header, title="[bold]Issue Metadata[/bold]", expand=False))

    # Contribution policy summary + detected restrictions
    policy = sample.contribution_policy
    policy_table = Table(show_header=False, box=None, padding=(0, 2))
    policy_table.add_column("Field", style="bold magenta", no_wrap=True)
    policy_table.add_column("Value")
    policy_table.add_row("Has CONTRIBUTING", Text("yes" if policy.has_contributing_file else "no"))
    if policy.contributing_url:
        policy_table.add_row("Policy URL", _safe_text(policy.contributing_url))
    restrictions = (
        ", ".join(policy.restrictions_detected) if policy.restrictions_detected else "none"
    )
    policy_table.add_row("Restrictions", _safe_text(restrictions))
    if policy.summary:
        summary_preview, summary_truncated = _truncate_preview(
            _sanitize_display(policy.summary),
            300,
        )
        suffix = " [use 'v policy' for full text]" if summary_truncated else ""
        policy_table.add_row("Summary", _safe_text(f"{summary_preview}{suffix}"))
    console.print(
        Panel(
            policy_table,
            title="[bold]Contribution Policy (Untrusted External Text)[/bold]",
            expand=False,
        )
    )

    # Issue body preview
    body_text = _sanitize_display(sample.issue_body).strip() or "(empty issue body)"
    body_preview, body_truncated = _truncate_preview(body_text, _BODY_PREVIEW_CHARS)
    body_subtitle = (
        "Preview truncated — enter 'b' or 'v body' to view full sanitized text"
        if body_truncated
        else "Sanitized external text"
    )
    console.print(
        Panel(
            _safe_text(body_preview),
            title="[bold]Issue Body (Untrusted External Text)[/bold]",
            subtitle=escape(body_subtitle),
            expand=False,
        )
    )

    # Evidence table
    if sample.evidence:
        ev_table = Table(title="Evidence Items", show_lines=False)
        ev_table.add_column("#", justify="right", style="bold")
        ev_table.add_column("ID", style="cyan")
        ev_table.add_column("Kind")
        ev_table.add_column("Author")
        ev_table.add_column("Created At")
        ev_table.add_column("Preview")
        for idx, item in enumerate(sample.evidence, start=1):
            preview, _ = _truncate_preview(
                _sanitize_display(item.text),
                _EVIDENCE_PREVIEW_CHARS,
                collapse_whitespace=True,
            )
            ev_table.add_row(
                str(idx),
                _safe_text(item.id),
                _safe_text(item.kind),
                _safe_text(item.author or "-"),
                _safe_text(item.created_at or "-"),
                _safe_text(preview),
            )
        console.print(ev_table)
    else:
        console.print("[dim]No evidence items attached to this sample.[/dim]")

    # Related / competing PRs table
    if sample.related_prs:
        pr_table = Table(title="Related / Competing PRs", show_lines=False)
        pr_table.add_column("#", justify="right", style="bold")
        pr_table.add_column("State")
        pr_table.add_column("Draft")
        pr_table.add_column("Merged")
        pr_table.add_column("Title")
        pr_table.add_column("Closing Issues")
        for pr in sample.related_prs:
            closing = ", ".join(f"#{num}" for num in pr.closing_issue_numbers) or "-"
            pr_table.add_row(
                f"#{pr.number}",
                _safe_text(pr.state),
                "yes" if pr.draft else "no",
                "yes" if pr.merged else "no",
                _safe_text(pr.title),
                _safe_text(closing),
            )
        console.print(pr_table)
    else:
        console.print("[dim]No related pull requests.[/dim]")

    # Weak label banner
    if sample.provenance.review_status == "weakly_labelled":
        weak_lines = [
            f"Suggested Status: {sample.target.status.value if sample.target.status else '-'}",
            (
                "Secondary: "
                + (
                    ", ".join(c.value for c in sample.target.secondary_conditions)
                    if sample.target.secondary_conditions
                    else "none"
                )
            ),
            f"Recommend: {sample.target.recommend}",
            (
                "Evidence IDs: "
                + (", ".join(sample.target.evidence_ids) if sample.target.evidence_ids else "none")
            ),
            f"Rule Version: {sample.provenance.weak_label_rule_version or '-'}",
        ]
        console.print(
            Panel(
                _safe_text("\n".join(weak_lines)),
                title="[bold yellow][WEAK LABEL SUGGESTION - UNVERIFIED][/bold yellow]",
                border_style="yellow",
                expand=False,
            )
        )

    # Existing verified / disputed annotation banner
    if existing is not None:
        existing_lines = [
            f"Review Status: {existing.provenance.review_status}",
            f"Status: {existing.target.status.value if existing.target.status else '-'}",
            (
                "Secondary: "
                + (
                    ", ".join(c.value for c in existing.target.secondary_conditions)
                    if existing.target.secondary_conditions
                    else "none"
                )
            ),
            f"Recommend: {existing.target.recommend}",
            (
                "Evidence IDs: "
                + (
                    ", ".join(existing.target.evidence_ids)
                    if existing.target.evidence_ids
                    else "none"
                )
            ),
            f"Uncertainty Flag: {existing.provenance.uncertainty_flag}",
            f"Notes: {existing.provenance.notes or '-'}",
            (
                f"Annotator: {existing.provenance.annotator or '-'} @ "
                f"{existing.provenance.annotated_at or '-'}"
            ),
        ]
        console.print(
            Panel(
                _safe_text("\n".join(existing_lines)),
                title="[bold green][EXISTING ANNOTATION - EDITING][/bold green]",
                border_style="green",
                expand=False,
            )
        )


def _render_full_item(sample: DatasetSample, ref: str, console: Console) -> bool:
    """Render full sanitized text for `'body'`, `'policy'`, or an evidence index/ID."""
    key = ref.strip()
    lowered = key.lower()
    if lowered in {"body", "b", "issue_body_full"}:
        console.print(
            Panel(
                _safe_text(sample.issue_body or "(empty issue body)"),
                title="[bold]Full Issue Body (Sanitized Untrusted Text)[/bold]",
                expand=False,
            )
        )
        return True
    if lowered in {"policy", "p", "contributing"}:
        policy_text = sample.contribution_policy.summary or "(no contribution policy summary)"
        console.print(
            Panel(
                _safe_text(policy_text),
                title="[bold]Full Contribution Policy Summary (Sanitized)[/bold]",
                expand=False,
            )
        )
        return True

    matched = None
    for item in sample.evidence:
        if item.id == key:
            matched = item
            break
    if matched is None and key.isascii() and key.isdigit():
        idx = int(key)
        if 1 <= idx <= len(sample.evidence):
            matched = sample.evidence[idx - 1]

    if matched is None:
        return False

    header = (
        f"ID: {matched.id} | Kind: {matched.kind} | "
        f"Author: {matched.author or '-'} | Created: {matched.created_at or '-'}"
    )
    console.print(
        Panel(
            _safe_text(f"{header}\n\n{matched.text}"),
            title=f"[bold]Full Evidence Item: {escape(_sanitize_display(matched.id))}[/bold]",
            expand=False,
        )
    )
    return True


def _render_label_menu(console: Console) -> None:
    """Print the numbered classification choices and action shortcuts."""
    choices_str = "  ".join(
        f"\\[{idx}] {label.value}" for idx, label in enumerate(LABEL_CHOICES, 1)
    )
    console.print(f"[bold]Classifications:[/bold] {choices_str}")
    console.print(
        "[dim]Actions: \\[s] skip | \\[v] view full item | "
        "\\[b] full body | \\[q] save & quit[/dim]"
    )


def _prompt_single_sample(
    sample: DatasetSample,
    *,
    existing: DatasetSample | None,
    annotator: str,
    mark_disputed: bool,
    console: Console,
) -> tuple[Literal["annotated", "skipped", "quit"], DatasetSample | None]:
    """Run interactive prompts for one sample and return the resulting action & sample."""
    _render_label_menu(console)
    valid_evidence_ids = [item.id for item in sample.evidence]

    existing_status_default = (
        existing.target.status.value
        if existing is not None and existing.target.status is not None
        else None
    )

    primary_status: ClassificationLabel | None = None
    while primary_status is None:
        raw_primary = typer.prompt(
            "Primary label (1-7/name), or [s]kip, [v]iew, [b]ody, [q]uit",
            default=existing_status_default,
            show_default=existing_status_default is not None,
        )
        token = raw_primary.strip()
        lowered = token.lower()

        if lowered in {"s", "skip"}:
            return "skipped", None
        if lowered in {"q", "quit"}:
            return "quit", None
        if lowered in {"b", "body"}:
            _render_full_item(sample, "body", console)
            continue
        if lowered == "v" or lowered.startswith("v "):
            ref = (
                token[2:].strip()
                if lowered.startswith("v ")
                else typer.prompt(
                    "View full text for ('body', 'policy', 1..N, or evidence ID)",
                    default="body",
                )
            )
            if not _render_full_item(sample, ref, console):
                console.print(
                    f"[red]Unknown evidence/item reference: {escape(_sanitize_display(ref))}[/red]"
                )
            continue

        parsed = _parse_classification_choice(token)
        if parsed is None:
            console.print(
                f"[red]Invalid selection {escape(repr(_sanitize_display(token)))}. "
                f"Enter 1..{len(LABEL_CHOICES)}, label name, s, v, b, or q.[/red]"
            )
            continue
        primary_status = parsed

    while True:
        raw_secondary = typer.prompt(
            "Secondary conditions (comma-separated 1-7/names, Enter for none)",
            default="",
            show_default=False,
        )
        try:
            secondary_conditions = _parse_secondary_conditions(raw_secondary)
            break
        except ValueError as exc:
            console.print(f"[red]{escape(_sanitize_display(str(exc)))}[/red]")

    default_recommend = primary_status == ClassificationLabel.ACTIONABLE
    recommend = typer.confirm(
        "Recommend this issue for external contribution?",
        default=default_recommend,
    )

    ev_hint = f"1..{len(valid_evidence_ids)}, " if valid_evidence_ids else "none available, "
    while True:
        raw_evidence = typer.prompt(
            f"Supporting evidence IDs or indices ({ev_hint}comma-separated, Enter for none)",
            default="",
            show_default=False,
        )
        try:
            evidence_ids = _parse_evidence_ids(raw_evidence, valid_evidence_ids)
            break
        except ValueError as exc:
            console.print(f"[red]{escape(_sanitize_display(str(exc)))}[/red]")

    while True:
        raw_uncertainty = typer.prompt(
            "Flag uncertainty? [n] (y=uncertain, d=disputed, n=certain)",
            default="n",
        )
        try:
            uncertainty_flag, review_status = _parse_uncertainty_choice(
                raw_uncertainty,
                mark_disputed=mark_disputed,
            )
            break
        except ValueError as exc:
            console.print(f"[red]{escape(_sanitize_display(str(exc)))}[/red]")

    raw_notes = typer.prompt(
        "Notes (optional short string, Enter for none)",
        default="",
        show_default=False,
    )
    notes = (
        sanitize_optional_text(raw_notes.strip(), max_length=4096) if raw_notes.strip() else None
    )

    updated_sample = sample.model_copy(
        update={
            "target": DatasetTarget(
                status=primary_status,
                secondary_conditions=secondary_conditions,
                recommend=recommend,
                evidence_ids=evidence_ids,
            ),
            "provenance": AnnotationProvenance(
                review_status=review_status,
                annotator=annotator,
                annotated_at=utc_now_iso(),
                uncertainty_flag=uncertainty_flag,
                notes=notes,
                weak_label_rule_version=sample.provenance.weak_label_rule_version,
            ),
        }
    )

    invariant_errors = validate_sample_invariants(updated_sample)
    if invariant_errors:
        msg = "; ".join(invariant_errors)
        raise ValueError(msg)

    return "annotated", updated_sample


def _render_session_summary(
    *,
    input_path: Path,
    output_path: Path,
    annotator: str,
    annotated_count: int,
    skipped_count: int,
    uncertain_session_count: int,
    verified_by_id: dict[str, DatasetSample],
    console: Console,
) -> None:
    """Render the end-of-session annotation summary table."""
    total_output = len(verified_by_id)
    human_verified_total = sum(
        1 for item in verified_by_id.values() if item.provenance.review_status == "human_verified"
    )
    disputed_total = sum(
        1 for item in verified_by_id.values() if item.provenance.review_status == "disputed"
    )
    uncertain_total = sum(1 for item in verified_by_id.values() if item.provenance.uncertainty_flag)

    summary = Table(show_header=False, box=None, padding=(0, 2))
    summary.add_column("Metric", style="bold cyan", no_wrap=True)
    summary.add_column("Value")
    summary.add_row("Input File", _safe_text(str(input_path)))
    summary.add_row("Output File", _safe_text(str(output_path)))
    summary.add_row("Annotator", _safe_text(annotator))
    summary.add_row("Annotated (Session)", str(annotated_count))
    summary.add_row("Skipped (Session)", str(skipped_count))
    summary.add_row("Disputed / Uncertain (Session)", str(uncertain_session_count))
    summary.add_row("Human Verified (Output Total)", str(human_verified_total))
    summary.add_row("Disputed (Output Total)", str(disputed_total))
    summary.add_row("Uncertain Flagged (Output Total)", str(uncertain_total))
    summary.add_row("Total Records in Output", str(total_output))

    console.print()
    console.print(Panel(summary, title="[bold]ripot dataset annotate summary[/bold]", expand=False))


def annotate_command(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Input candidate JSONL dataset file (never overwritten).",
        ),
    ] = DEFAULT_CANDIDATES_PATH,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Destination human-verified JSONL file (resumable & atomic).",
        ),
    ] = DEFAULT_VERIFIED_PATH,
    annotator: Annotated[
        str | None,
        typer.Option(
            "--annotator",
            "-a",
            help="Annotator identifier (defaults to $USER or 'local-annotator').",
        ),
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            "-n",
            min=1,
            help="Maximum number of candidate samples to present in this session.",
        ),
    ] = None,
    include_annotated: Annotated[
        bool,
        typer.Option(
            "--include-annotated",
            help="Include samples already present in `--output` for review/correction.",
        ),
    ] = False,
    only_uncertain: Annotated[
        bool,
        typer.Option(
            "--only-uncertain",
            help="Only present samples flagged uncertain or marked disputed.",
        ),
    ] = False,
    mark_disputed: Annotated[
        bool,
        typer.Option(
            "--mark-disputed",
            help="Set review_status='disputed' when a sample is flagged uncertain.",
        ),
    ] = False,
) -> None:
    """Interactively review and human-verify candidate dataset samples."""
    console = Console()
    err_console = Console(stderr=True)

    try:
        annotator_name = resolve_annotator(annotator)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=2) from exc

    if not input_path.is_file():
        err_console.print(
            f"[red]Error:[/red] Candidate dataset file not found: {escape(str(input_path))}"
        )
        raise typer.Exit(code=2)

    if input_path.resolve() == output.resolve():
        err_console.print(
            "[red]Error:[/red] `--output` must be a separate file from `--input` "
            "so candidate data is never overwritten."
        )
        raise typer.Exit(code=2)

    if output.exists() and output.is_dir():
        err_console.print(
            "[red]Error:[/red] `--output` points to a directory, expected a JSONL file: "
            f"{escape(str(output))}"
        )
        raise typer.Exit(code=1)

    try:
        candidates = load_samples_jsonl(input_path)
    except ValueError as exc:
        err_console.print(
            f"[red]Failed to load candidates:[/red] {escape(scrub_secrets(str(exc)))}"
        )
        raise typer.Exit(code=1) from exc

    verified_by_id: dict[str, DatasetSample] = {}
    if output.is_file():
        try:
            existing_verified = load_samples_jsonl(output)
        except ValueError as exc:
            err_console.print(
                f"[red]Failed to load existing output:[/red] {escape(scrub_secrets(str(exc)))}"
            )
            raise typer.Exit(code=1) from exc
        for sample in existing_verified:
            verified_by_id[sample.sample_id] = sample

    queue: list[DatasetSample] = []
    for candidate in candidates:
        existing = verified_by_id.get(candidate.sample_id)
        if only_uncertain:
            effective = existing if existing is not None else candidate
            is_uncertain = (
                effective.provenance.uncertainty_flag
                or effective.provenance.review_status == "disputed"
            )
            if not is_uncertain:
                continue
        elif not include_annotated and existing is not None:
            continue
        queue.append(candidate)

    if limit is not None:
        queue = queue[:limit]

    annotated_count = 0
    skipped_count = 0
    uncertain_session_count = 0

    if not queue:
        console.print("[yellow]No candidate samples matched the current filter.[/yellow]")
        _render_session_summary(
            input_path=input_path,
            output_path=output,
            annotator=annotator_name,
            annotated_count=annotated_count,
            skipped_count=skipped_count,
            uncertain_session_count=uncertain_session_count,
            verified_by_id=verified_by_id,
            console=console,
        )
        return

    try:
        for idx, candidate in enumerate(queue, start=1):
            existing = verified_by_id.get(candidate.sample_id)
            _render_sample_view(
                candidate,
                existing=existing,
                index=idx,
                total=len(queue),
                console=console,
            )
            action, updated_sample = _prompt_single_sample(
                candidate,
                existing=existing,
                annotator=annotator_name,
                mark_disputed=mark_disputed,
                console=console,
            )
            if action == "quit":
                console.print("[yellow]Saving & quitting session.[/yellow]")
                break
            if action == "skipped":
                skipped_count += 1
                console.print(
                    f"[dim]Skipped {escape(_sanitize_display(candidate.sample_id))}.[/dim]"
                )
                continue
            if updated_sample is not None:
                candidate_verified = dict(verified_by_id)
                candidate_verified[updated_sample.sample_id] = updated_sample
                _save_samples_atomic(list(candidate_verified.values()), output)
                verified_by_id = candidate_verified
                annotated_count += 1
                if (
                    updated_sample.provenance.uncertainty_flag
                    or updated_sample.provenance.review_status == "disputed"
                ):
                    uncertain_session_count += 1
                status_display = (
                    updated_sample.target.status.value if updated_sample.target.status else "-"
                )
                console.print(
                    f"[green]Saved {escape(_sanitize_display(updated_sample.sample_id))} "
                    f"({status_display}, {updated_sample.provenance.review_status}).[/green]"
                )
    except (KeyboardInterrupt, typer.Abort, EOFError):
        err_console.print(
            "\n[yellow]Session interrupted. "
            f"Previously saved annotations remain intact in {escape(str(output))}.[/yellow]"
        )
        _render_session_summary(
            input_path=input_path,
            output_path=output,
            annotator=annotator_name,
            annotated_count=annotated_count,
            skipped_count=skipped_count,
            uncertain_session_count=uncertain_session_count,
            verified_by_id=verified_by_id,
            console=console,
        )
        raise typer.Exit(code=1) from None

    _render_session_summary(
        input_path=input_path,
        output_path=output,
        annotator=annotator_name,
        annotated_count=annotated_count,
        skipped_count=skipped_count,
        uncertain_session_count=uncertain_session_count,
        verified_by_id=verified_by_id,
        console=console,
    )
