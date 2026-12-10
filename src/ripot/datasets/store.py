"""JSONL serialization, validation, statistics, and safe manifest generation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from ripot.datasets.schema import (
    DATASET_SCHEMA_VERSION,
    DatasetSample,
    validate_sample_invariants,
)
from ripot.github.models import utc_now_iso
from ripot.github.sanitizer import scrub_json, scrub_secrets


class DatasetValidationReport(BaseModel):
    """Result summary produced by `validate_dataset_file`."""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    total_rows: int
    valid_samples: int
    errors: list[str] = Field(default_factory=list)


class DatasetStats(BaseModel):
    """Aggregate summary statistics for a collection of `DatasetSample` objects."""

    model_config = ConfigDict(extra="forbid")

    total_samples: int
    schema_versions: dict[str, int] = Field(default_factory=dict)
    by_review_status: dict[str, int] = Field(default_factory=dict)
    by_status: dict[str, int] = Field(default_factory=dict)
    by_repo: dict[str, int] = Field(default_factory=dict)
    by_repo_family: dict[str, int] = Field(default_factory=dict)
    by_issue_state: dict[str, int] = Field(default_factory=dict)
    weak_vs_verified: dict[str, int] = Field(default_factory=dict)
    recommend_counts: dict[str, int] = Field(default_factory=dict)
    mean_completeness_score: float = 0.0
    min_completeness_score: float = 0.0
    max_completeness_score: float = 0.0
    missing_evidence_counts: dict[str, int] = Field(default_factory=dict)


class DatasetManifest(BaseModel):
    """Privacy- and secret-safe dataset manifest with aggregate counts and SHA-256."""

    model_config = ConfigDict(extra="forbid")

    manifest_version: str = "1.0.0"
    schema_version: str = DATASET_SCHEMA_VERSION
    created_at: str
    processed_file: str
    processed_sha256: str
    processed_size_bytes: int
    total_samples: int
    repositories: list[str] = Field(default_factory=list)
    repo_families: list[str] = Field(default_factory=list)
    counts_by_review_status: dict[str, int] = Field(default_factory=dict)
    counts_by_status: dict[str, int] = Field(default_factory=dict)
    counts_by_issue_state: dict[str, int] = Field(default_factory=dict)
    mean_completeness_score: float = 0.0


def save_samples_jsonl(samples: Sequence[DatasetSample], output_path: Path) -> int:
    """Validate invariants and serialize `DatasetSample` objects to UTF-8 JSONL."""
    seen_ids: set[str] = set()
    for idx, sample in enumerate(samples):
        if sample.sample_id in seen_ids:
            msg = f"Duplicate sample_id {sample.sample_id!r} at index {idx}"
            raise ValueError(scrub_secrets(msg))
        seen_ids.add(sample.sample_id)

        errors = validate_sample_invariants(sample)
        if errors:
            msg = f"Invalid DatasetSample {sample.sample_id!r} at index {idx}: {'; '.join(errors)}"
            raise ValueError(scrub_secrets(msg))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(
                json.dumps(scrub_json(sample.model_dump(mode="json")), ensure_ascii=False) + "\n"
            )
            count += 1
    return count


def load_samples_jsonl(input_path: Path) -> list[DatasetSample]:
    """Load and validate `DatasetSample` objects from a JSONL file."""
    samples: list[DatasetSample] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                sample = DatasetSample.model_validate(scrub_json(json.loads(stripped)))
            except (ValueError, RecursionError):
                msg = f"Invalid DatasetSample on line {line_no}"
                raise ValueError(msg) from None
            samples.append(sample)
    return samples


def validate_dataset_file(input_path: Path) -> DatasetValidationReport:
    """Validate JSONL schema, unique `sample_id`, evidence IDs, and provenance invariants."""
    errors: list[str] = []
    seen_sample_ids: dict[str, int] = {}
    total_rows = 0
    valid_samples = 0

    with input_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_rows += 1
            try:
                sample = DatasetSample.model_validate(scrub_json(json.loads(stripped)))
            except (ValueError, RecursionError):
                errors.append(f"Line {line_no}: invalid dataset sample or JSON")
                continue

            row_errors = validate_sample_invariants(sample)
            if sample.sample_id in seen_sample_ids:
                first_line = seen_sample_ids[sample.sample_id]
                row_errors.append(
                    f"Duplicate sample_id {sample.sample_id!r} (first seen on line {first_line})"
                )
            else:
                seen_sample_ids[sample.sample_id] = line_no

            if row_errors:
                for err in row_errors:
                    errors.append(f"Line {line_no}: {err}")
            else:
                valid_samples += 1

    return DatasetValidationReport(
        valid=(len(errors) == 0),
        total_rows=total_rows,
        valid_samples=valid_samples,
        errors=errors,
    )


def compute_dataset_stats(samples: Sequence[DatasetSample]) -> DatasetStats:
    """Compute aggregate statistics over `samples`."""
    if not samples:
        return DatasetStats(
            total_samples=0,
            weak_vs_verified={
                "weakly_labelled": 0,
                "human_verified": 0,
                "unlabelled": 0,
                "disputed": 0,
            },
        )

    schema_versions: Counter[str] = Counter()
    by_review_status: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    by_repo: Counter[str] = Counter()
    by_repo_family: Counter[str] = Counter()
    by_issue_state: Counter[str] = Counter()
    recommend_counts: Counter[str] = Counter()
    missing_evidence_counts: Counter[str] = Counter()
    scores: list[float] = []

    for sample in samples:
        schema_versions[sample.schema_version] += 1
        by_review_status[sample.provenance.review_status] += 1
        status_key = (
            sample.target.status.value if sample.target.status is not None else "unlabelled"
        )
        by_status[status_key] += 1
        by_repo[sample.repo_full_name] += 1
        by_repo_family[sample.repo_family] += 1
        by_issue_state[sample.issue_state] += 1
        if sample.target.recommend is True:
            recommend_counts["true"] += 1
        elif sample.target.recommend is False:
            recommend_counts["false"] += 1
        else:
            recommend_counts["null"] += 1
        scores.append(sample.completeness.completeness_score)
        for missing_item in sample.completeness.missing_evidence:
            missing_evidence_counts[missing_item] += 1

    weak_vs_verified = {
        "weakly_labelled": by_review_status.get("weakly_labelled", 0),
        "human_verified": by_review_status.get("human_verified", 0),
        "unlabelled": by_review_status.get("unlabelled", 0),
        "disputed": by_review_status.get("disputed", 0),
    }

    return DatasetStats(
        total_samples=len(samples),
        schema_versions=dict(sorted(schema_versions.items())),
        by_review_status=dict(sorted(by_review_status.items())),
        by_status=dict(sorted(by_status.items())),
        by_repo=dict(sorted(by_repo.items())),
        by_repo_family=dict(sorted(by_repo_family.items())),
        by_issue_state=dict(sorted(by_issue_state.items())),
        weak_vs_verified=weak_vs_verified,
        recommend_counts=dict(sorted(recommend_counts.items())),
        mean_completeness_score=round(sum(scores) / len(scores), 4),
        min_completeness_score=round(min(scores), 4),
        max_completeness_score=round(max(scores), 4),
        missing_evidence_counts=dict(sorted(missing_evidence_counts.items())),
    )


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def write_manifest(
    samples: Sequence[DatasetSample],
    *,
    processed_path: Path,
    manifest_path: Path,
) -> DatasetManifest:
    """Write a safe JSON manifest containing aggregate counts and file SHA-256."""
    if not processed_path.is_file():
        msg = f"Processed dataset file not found: {processed_path}"
        raise FileNotFoundError(msg)

    stats = compute_dataset_stats(samples)
    sha256_hex, size_bytes = _sha256_file(processed_path)

    manifest = DatasetManifest(
        schema_version=DATASET_SCHEMA_VERSION,
        created_at=utc_now_iso(),
        processed_file=scrub_secrets(processed_path.name),
        processed_sha256=sha256_hex,
        processed_size_bytes=size_bytes,
        total_samples=stats.total_samples,
        repositories=sorted(map(scrub_secrets, stats.by_repo)),
        repo_families=sorted(map(scrub_secrets, stats.by_repo_family)),
        counts_by_review_status=stats.by_review_status,
        counts_by_status=stats.by_status,
        counts_by_issue_state=stats.by_issue_state,
        mean_completeness_score=stats.mean_completeness_score,
    )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest
