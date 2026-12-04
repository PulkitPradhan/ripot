"""Reproducible leakage-guarded benchmark runner for Phase 1 baselines."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evaluation.baselines.classical_ml import ClassicalMLBaseline
from evaluation.baselines.rules import RulesBaseline
from evaluation.configs import (
    ensure_experiment_executable,
    get_experiment_config,
)
from evaluation.metrics.classification import EvaluationMetrics, evaluate_predictions
from evaluation.metrics.hooks import ResourceMetrics, measure_inference_resources
from evaluation.splits import LeakageCheckReport, build_leakage_free_splits, verify_no_leakage
from ripot.datasets.schema import DatasetSample
from ripot.datasets.store import load_samples_jsonl
from ripot.github.models import utc_now_iso
from ripot.verification.guards import TemporalEvidenceError, research_sample

BaselineChoice = Literal["rules", "classical_ml", "classical-ml"]
NormalizedBaseline = Literal["rules", "classical_ml"]
SplitChoice = Literal["val", "test", "all"]
GroundTruthKind = Literal["human_verified", "weakly_labelled_proxy", "mixed"]

WEAK_LABEL_WARNING_BANNER = "[WARNING: WEAKLY LABELLED PROXY EVALUATION — NOT HUMAN GROUND TRUTH]"


class WeakLabelEvaluationError(ValueError):
    """Raised when unverified/weak labels are evaluated without ``allow_weak_labels=True``."""


class BenchmarkReport(BaseModel):
    """Complete structured output from ``run_benchmark``."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    baseline: NormalizedBaseline
    model_name: str | None = None
    split: SplitChoice
    ground_truth_kind: GroundTruthKind
    warning: str | None = None
    split_counts: dict[str, int]
    evaluated_sample_count: int
    temporal_exclusions: dict[str, int] = Field(default_factory=dict)
    label_provenance_counts: dict[str, int] = Field(default_factory=dict)
    leakage_check: LeakageCheckReport
    metrics: EvaluationMetrics
    resources: ResourceMetrics
    created_at: str


def normalize_baseline_name(baseline: str) -> NormalizedBaseline:
    """Normalize CLI/Python baseline aliases (e.g. ``classical-ml`` -> ``classical_ml``)."""
    lowered = baseline.strip().lower()
    if lowered == "rules":
        return "rules"
    if lowered in {"classical_ml", "classical-ml"}:
        return "classical_ml"
    msg = f"Unsupported baseline {baseline!r}; expected 'rules' or 'classical-ml'."
    raise ValueError(msg)


def classify_ground_truth_kind(samples: Sequence[DatasetSample]) -> GroundTruthKind:
    """Inspect provenance and target completeness, refusing any unlabelled samples."""
    if not samples:
        msg = "Cannot evaluate an empty dataset."
        raise ValueError(msg)

    review_statuses: set[str] = set()
    for sample in samples:
        if (
            sample.provenance.review_status in {"unlabelled", "disputed"}
            or sample.target.status is None
            or sample.target.recommend is None
        ):
            msg = (
                "Refusing evaluation on an unlabelled or disputed sample "
                "(invalid review status or null target.status/target.recommend)."
            )
            raise ValueError(msg)
        review_statuses.add(sample.provenance.review_status)

    if review_statuses == {"human_verified"}:
        return "human_verified"
    if "human_verified" in review_statuses:
        return "mixed"
    return "weakly_labelled_proxy"


def run_benchmark(
    samples: Sequence[DatasetSample],
    *,
    baseline: BaselineChoice = "rules",
    split: SplitChoice = "val",
    allow_weak_labels: bool = False,
    experiment_id: str | None = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> BenchmarkReport:
    """Evaluate a CPU baseline on partitioned, temporally screened snapshots."""
    norm_baseline = normalize_baseline_name(baseline)
    resolved_exp_id = experiment_id or (
        "E01_rules" if norm_baseline == "rules" else "E02_classical_ml"
    )
    exp_cfg = get_experiment_config(resolved_exp_id)
    ensure_experiment_executable(exp_cfg)

    if exp_cfg.baseline_kind != norm_baseline:
        msg = (
            f"Experiment {resolved_exp_id!r} requires baseline {exp_cfg.baseline_kind!r}, "
            f"but got {norm_baseline!r}."
        )
        raise ValueError(msg)

    input_gt_kind = classify_ground_truth_kind(samples)
    warning: str | None = None
    if input_gt_kind != "human_verified":
        if not allow_weak_labels:
            msg = (
                f"Dataset ground truth kind is {input_gt_kind!r} "
                "(contains non-human-verified labels). "
                "Pass allow_weak_labels=True (or --allow-weak-labels in CLI) to run "
                "proxy evaluation explicitly."
            )
            raise WeakLabelEvaluationError(msg)
        warning = WEAK_LABEL_WARNING_BANNER

    temporal_exclusions: Counter[str] = Counter()
    eligible: list[DatasetSample] = []
    for sample in samples:
        try:
            eligible.append(research_sample(sample))
        except TemporalEvidenceError as exc:
            temporal_exclusions[str(exc)] += 1
    if not eligible:
        excluded = "; ".join(
            f"{reason} ({count})" for reason, count in sorted(temporal_exclusions.items())
        )
        raise ValueError(f"NOT EVALUATED: No temporally eligible snapshots. {excluded}")

    splits = build_leakage_free_splits(
        eligible,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        strip_future=True,
    )
    leakage = verify_no_leakage(splits, raise_on_error=True)

    evaluator: RulesBaseline | ClassicalMLBaseline
    if norm_baseline == "classical_ml":
        if split == "all":
            msg = (
                "Cannot evaluate 'classical_ml' on split='all' because including training "
                "samples causes train/eval leakage; choose 'val' or 'test'."
            )
            raise ValueError(msg)
        if not splits.train:
            msg = "NOT EVALUATED: Training split is empty; cannot fit ClassicalMLBaseline."
            raise ValueError(msg)
        evaluator = ClassicalMLBaseline(random_state=seed).fit(splits.train)
        eval_samples = splits.val if split == "val" else splits.test
    else:
        evaluator = RulesBaseline().fit(splits.train)
        if split == "val":
            eval_samples = splits.val
        elif split == "test":
            eval_samples = splits.test
        else:
            eval_samples = [*splits.train, *splits.val, *splits.test]

    if not eval_samples:
        msg = (
            f"NOT EVALUATED: Selected split {split!r} is empty "
            f"(train={len(splits.train)}, val={len(splits.val)}, test={len(splits.test)})."
        )
        if splits.temporal_partition_warning:
            msg += f" {splits.temporal_partition_warning}"
        raise ValueError(msg)

    predictions, resources = measure_inference_resources(
        evaluator.evaluate_sample,
        items=eval_samples,
    )
    metrics = evaluate_predictions(
        eval_samples,
        predictions,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    return BenchmarkReport(
        experiment_id=exp_cfg.experiment_id,
        baseline=norm_baseline,
        model_name=exp_cfg.model_name,
        split=split,
        ground_truth_kind=classify_ground_truth_kind(eval_samples),
        warning=warning,
        split_counts={
            "train": len(splits.train),
            "val": len(splits.val),
            "test": len(splits.test),
        },
        evaluated_sample_count=len(eval_samples),
        temporal_exclusions=dict(sorted(temporal_exclusions.items())),
        label_provenance_counts=dict(
            Counter(
                "teacher_distilled"
                if (sample.provenance.weak_label_rule_version or "").startswith(
                    "teacher_distilled_"
                )
                and sample.provenance.review_status == "weakly_labelled"
                else sample.provenance.review_status
                for sample in eval_samples
            )
        ),
        leakage_check=leakage,
        metrics=metrics,
        resources=resources,
        created_at=utc_now_iso(),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone CLI entrypoint for ``python -m evaluation.benchmark``."""
    parser = argparse.ArgumentParser(description="Run ripot Phase 1 evaluation benchmark.")
    parser.add_argument("--input", type=Path, required=True, help="Path to JSONL dataset file.")
    parser.add_argument(
        "--baseline",
        choices=("rules", "classical-ml"),
        default="rules",
        help="CPU-safe baseline to run.",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test", "all"),
        default="val",
        help="Evaluation split.",
    )
    parser.add_argument(
        "--allow-weak-labels",
        action="store_true",
        help="Explicitly permit proxy evaluation on weakly_labelled samples.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    samples = load_samples_jsonl(args.input)
    report = run_benchmark(
        samples,
        baseline=args.baseline,
        split=args.split,
        allow_weak_labels=args.allow_weak_labels,
    )
    payload = report.model_dump_json(indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        sys.exit(1)
