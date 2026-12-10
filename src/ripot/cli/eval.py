"""CLI evaluation command (`ripot eval`) for Phase 1 CPU-safe baselines."""

from __future__ import annotations

import importlib.util
import sys
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from ripot.cli.annotate import DEFAULT_CANDIDATES_PATH, DEFAULT_VERIFIED_PATH
from ripot.datasets.store import load_samples_jsonl
from ripot.github.sanitizer import scrub_secrets

if TYPE_CHECKING:
    from evaluation.benchmark import BenchmarkReport, SplitChoice


class CliBaselineChoice(StrEnum):
    """Supported `--baseline` CLI values."""

    RULES = "rules"
    CLASSICAL_ML = "classical-ml"


class CliSplitChoice(StrEnum):
    """Supported `--split` CLI values."""

    VAL = "val"
    TEST = "test"
    ALL = "all"


def _ensure_evaluation_on_path() -> None:
    """Ensure the repository root containing `evaluation/` is importable for CLI scripts."""
    if importlib.util.find_spec("evaluation") is not None:
        return
    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (Path.cwd(), repo_root):
        if (candidate / "evaluation" / "__init__.py").is_file():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return


def _render_report(report: BenchmarkReport, console: Console) -> None:
    """Render a `BenchmarkReport` as Rich panels and tables."""
    if report.warning:
        console.print(
            Panel(
                f"[bold yellow]{escape(report.warning)}[/bold yellow]\n"
                "Weak heuristic labels are NOT human ground truth. "
                "Use `ripot dataset annotate` to produce human-verified evaluation splits.",
                title="[bold red]PROXY EVALUATION WARNING[/bold red]",
                border_style="yellow",
                expand=False,
            )
        )

    overview = Table(show_header=False, box=None, padding=(0, 2))
    overview.add_column("Field", style="bold cyan", no_wrap=True)
    overview.add_column("Value")
    overview.add_row("Experiment", report.experiment_id)
    overview.add_row("Baseline", report.baseline)
    overview.add_row("Model", report.model_name or "none (Phase 1 CPU baseline)")
    overview.add_row("Split Evaluated", f"{report.split} ({report.evaluated_sample_count} samples)")
    overview.add_row(
        "Split Counts (T/V/Te)",
        f"{report.split_counts.get('train', 0)} / "
        f"{report.split_counts.get('val', 0)} / "
        f"{report.split_counts.get('test', 0)}",
    )
    overview.add_row("Ground Truth Kind", report.ground_truth_kind)
    overview.add_row("Temporally Excluded", str(sum(report.temporal_exclusions.values())))
    if report.leakage_check.temporal_partition_warning:
        overview.add_row("Split Limitation", report.leakage_check.temporal_partition_warning)
    overview.add_row(
        "Leakage Check",
        "[green]PASSED[/green]" if report.leakage_check.passed else "[red]FAILED[/red]",
    )
    console.print(Panel(overview, title="[bold]ripot eval summary[/bold]", expand=False))

    m = report.metrics
    ci = m.bootstrap_confidence_intervals
    headline = Table(title="Evaluation Metrics", show_lines=False)
    headline.add_column("Metric", style="cyan")
    headline.add_column("Value", justify="right")
    headline.add_column("Details / 95% Bootstrap CI")

    headline.add_row(
        "Recommendation Precision",
        f"{m.recommendation_precision:.4f}",
        f"[{ci.recommendation_precision.lower_95:.4f}, {ci.recommendation_precision.upper_95:.4f}]",
    )
    headline.add_row(
        "Opportunity Recall",
        f"{m.opportunity_recall:.4f}",
        f"[{ci.opportunity_recall.lower_95:.4f}, {ci.opportunity_recall.upper_95:.4f}]",
    )
    headline.add_row(
        "Macro F1 (7 labels / present)",
        f"{m.macro_f1:.4f} / {m.macro_f1_present:.4f}",
        f"[{ci.macro_f1.lower_95:.4f}, {ci.macro_f1.upper_95:.4f}]",
    )
    headline.add_row("Claim Detection F1", f"{m.claim_detection_f1:.4f}", "CLAIMED")
    headline.add_row(
        "Competing PR Detection F1",
        f"{m.competing_pr_detection_f1:.4f}",
        "EXISTING_FIX_PR",
    )
    headline.add_row(
        "Precision@5 / Precision@10",
        f"{m.precision_at_5:.4f} / {m.precision_at_10:.4f}",
        "ranked by recommend confidence",
    )
    headline.add_row(
        "False Actionable Rate",
        f"{m.false_actionable_recommendation_rate:.4f}",
        "FP recommend / non-actionable GT",
    )
    headline.add_row(
        "Abstention / Coverage",
        f"{m.abstention_rate:.4f} / {m.coverage:.4f}",
        f"selective precision={m.selective_recommendation_precision:.4f}",
    )
    headline.add_row(
        "Valid Structured Outputs",
        f"{m.valid_structured_outputs_rate:.4f}",
        "schema + valid non-future evidence IDs",
    )
    headline.add_row(
        "Evidence Jaccard / Containment",
        f"{m.evidence_correctness.mean_jaccard:.4f} / "
        f"{m.evidence_correctness.exact_subset_containment_rate:.4f}",
        f"valid ID compliance={m.evidence_correctness.valid_id_compliance_rate:.4f}",
    )
    pr_m = m.pr_retrieval_recall_at_k
    headline.add_row(
        "PR Recall@1 / @3 / @5",
        f"{pr_m.recall_at_1:.4f} / {pr_m.recall_at_3:.4f} / {pr_m.recall_at_5:.4f}",
        f"evaluated on {pr_m.evaluated_samples_with_prs} samples w/ PRs",
    )
    err = m.retrieval_vs_classification_failures
    headline.add_row(
        "Errors (Retrieval / Classif.)",
        f"{err.total_errors} ({err.retrieval_failures} / {err.classification_failures})",
        "mutually exclusive attribution",
    )
    console.print(headline)

    per_class = Table(title="Per-Class Metrics", show_lines=False)
    per_class.add_column("Label", style="cyan")
    per_class.add_column("Precision", justify="right")
    per_class.add_column("Recall", justify="right")
    per_class.add_column("F1", justify="right")
    per_class.add_column("Support", justify="right")
    for label_name, stats in m.per_class.items():
        per_class.add_row(
            label_name,
            f"{stats.precision:.4f}",
            f"{stats.recall:.4f}",
            f"{stats.f1:.4f}",
            str(stats.support),
        )
    console.print(per_class)

    r = report.resources
    res_table = Table(title="Inference Resource Profile", show_lines=False)
    res_table.add_column("Metric", style="cyan")
    res_table.add_column("Value", justify="right")
    res_table.add_row(
        "Latency Mean / P50 / P95 (ms)",
        f"{r.mean_ms:.3f} / {r.p50_ms:.3f} / {r.p95_ms:.3f}",
    )
    res_table.add_row("Throughput (samples/s)", f"{r.samples_per_sec:.2f}")
    res_table.add_row("Tracemalloc Peak (MiB)", f"{r.tracemalloc_peak_mb:.3f}")
    res_table.add_row(
        "RSS Peak / Delta (MiB)",
        f"{r.rss_peak_mb:.2f} / {r.rss_delta_mb:.2f}"
        if r.rss_peak_mb is not None and r.rss_delta_mb is not None
        else "unavailable",
    )
    res_table.add_row(
        "Peak VRAM (MiB)",
        f"{r.peak_vram_mb:.2f}" if r.peak_vram_mb is not None else "None (CPU / torch unavailable)",
    )
    console.print(res_table)


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def eval_command(
    baseline: Annotated[
        CliBaselineChoice | None,
        typer.Option(
            "--baseline",
            "-b",
            help="CPU-safe baseline to evaluate ('rules' or 'classical-ml').",
        ),
    ] = None,
    experiment: Annotated[
        str | None,
        typer.Option(
            "--experiment",
            "-e",
            help="Optional experiment ID from registry (E01_rules..E07_qwen35_2b_quantized).",
        ),
    ] = None,
    input_path: Annotated[
        Path | None,
        typer.Option(
            "--input",
            "-i",
            help=(
                "Input JSONL dataset file "
                "(defaults to human_verified.jsonl, then candidates.jsonl)."
            ),
        ),
    ] = None,
    split: Annotated[
        CliSplitChoice,
        typer.Option(
            "--split",
            "-s",
            help="Temporally ordered evaluation split ('val', 'test', or 'all' for rules).",
        ),
    ] = CliSplitChoice.VAL,
    allow_weak_labels: Annotated[
        bool,
        typer.Option(
            "--allow-weak-labels",
            help="Explicitly permit proxy evaluation on weakly_labelled datasets.",
        ),
    ] = False,
    strict_verified: Annotated[
        bool,
        typer.Option(
            "--strict-verified",
            help="Refuse any weakly_labelled/disputed samples or weak-label fallback.",
        ),
    ] = False,
    output_json: Annotated[
        Path | None,
        typer.Option(
            "--output-json",
            "-o",
            help="Optional path to write the complete BenchmarkReport JSON.",
        ),
    ] = None,
) -> None:
    """Run leakage-free evaluation benchmarks for Phase 1 CPU baselines."""
    console = Console()
    err_console = Console(stderr=True)

    _ensure_evaluation_on_path()
    try:
        from evaluation.benchmark import (
            WEAK_LABEL_WARNING_BANNER,
            WeakLabelEvaluationError,
            normalize_baseline_name,
            run_benchmark,
        )
        from evaluation.configs import (
            ExperimentGatedError,
            ensure_experiment_executable,
            get_experiment_config,
        )
    except ImportError as exc:
        err_console.print(
            "[red]Evaluation dependencies are unavailable.[/red] "
            f"Run `uv sync --python 3.12 --extra eval` inside the repository ({exc})."
        )
        raise typer.Exit(code=2) from exc

    if allow_weak_labels and strict_verified:
        err_console.print(
            "[red]Error:[/red] `--allow-weak-labels` and `--strict-verified` "
            "are mutually exclusive."
        )
        raise typer.Exit(code=2)

    resolved_baseline: str = baseline.value if baseline is not None else "rules"
    if experiment is not None:
        try:
            exp_cfg = get_experiment_config(experiment)
            ensure_experiment_executable(exp_cfg)
        except KeyError as exc:
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=2) from exc
        except ExperimentGatedError as exc:
            err_console.print(f"[red]Refused:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        if baseline is None:
            resolved_baseline = (
                "classical-ml" if exp_cfg.baseline_kind == "classical_ml" else "rules"
            )
        elif normalize_baseline_name(baseline.value) != exp_cfg.baseline_kind:
            err_console.print(
                f"[red]Error:[/red] Experiment {experiment!r} uses baseline "
                f"{exp_cfg.baseline_kind!r}, which conflicts with --baseline {baseline.value!r}."
            )
            raise typer.Exit(code=2)

    effective_allow_weak = allow_weak_labels
    resolved_input: Path
    if input_path is not None:
        if not input_path.is_file():
            err_console.print(
                f"[red]Error:[/red] Dataset file not found: {escape(str(input_path))}"
            )
            raise typer.Exit(code=2)
        resolved_input = input_path
    else:
        if _is_nonempty_file(DEFAULT_VERIFIED_PATH):
            resolved_input = DEFAULT_VERIFIED_PATH
        elif _is_nonempty_file(DEFAULT_CANDIDATES_PATH):
            if strict_verified:
                err_console.print(
                    f"[red]Refused:[/red] {DEFAULT_VERIFIED_PATH} is missing or empty, and "
                    f"`--strict-verified` forbids falling back to weakly-labelled "
                    f"{DEFAULT_CANDIDATES_PATH}."
                )
                raise typer.Exit(code=1)
            resolved_input = DEFAULT_CANDIDATES_PATH
        else:
            err_console.print(
                "[red]Error:[/red] Neither `data/processed/human_verified.jsonl` nor "
                "`data/processed/candidates.jsonl` exists or is non-empty.\n"
                "Run `ripot collect`, `ripot dataset build --weak-label`, and "
                "`ripot dataset annotate` first, or pass `--input <path>`."
            )
            raise typer.Exit(code=2)

    if strict_verified:
        effective_allow_weak = False

    try:
        samples = load_samples_jsonl(resolved_input)
    except ValueError as exc:
        err_console.print(f"[red]Failed to load dataset:[/red] {escape(scrub_secrets(str(exc)))}")
        raise typer.Exit(code=1) from exc

    norm_baseline = normalize_baseline_name(resolved_baseline)
    split_val: SplitChoice = split.value

    try:
        report = run_benchmark(
            samples,
            baseline=norm_baseline,
            split=split_val,
            allow_weak_labels=effective_allow_weak,
            experiment_id=experiment,
        )
    except WeakLabelEvaluationError as exc:
        err_console.print(f"[red]{WEAK_LABEL_WARNING_BANNER}[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    except ExperimentGatedError as exc:
        err_console.print(f"[red]Refused:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        err_console.print(f"[red]Evaluation error:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    _render_report(report, console)
    if output_json is not None:
        console.print(f"[green]Benchmark report written to {escape(str(output_json))}[/green]")
