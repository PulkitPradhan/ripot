"""Temporal leakage guards and ISO-8601 timestamp helpers."""

from __future__ import annotations

from datetime import UTC, datetime

from ripot.datasets.schema import DatasetSample, EvidenceItem, PullRequestRef


def parse_iso_datetime(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware ``datetime``."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def is_after_cutoff(value: str | None, cutoff: datetime | None) -> bool:
    """Return ``True`` when ``value`` parses to a timestamp strictly after ``cutoff``."""
    if cutoff is None:
        return False
    parsed = parse_iso_datetime(value)
    if parsed is None:
        return False
    return parsed > cutoff


def _is_future_pr(pr: PullRequestRef, observed_dt: datetime) -> bool:
    return is_after_cutoff(pr.created_at, observed_dt) or is_after_cutoff(pr.merged_at, observed_dt)


def _pr_key(repo_full_name: str, pr_number: int) -> tuple[str, int]:
    return (repo_full_name.strip().lower(), pr_number)


def _is_future_evidence(
    item: EvidenceItem,
    *,
    sample_repo: str,
    observed_dt: datetime,
    removed_pr_keys: set[tuple[str, int]],
) -> bool:
    if is_after_cutoff(item.created_at, observed_dt):
        return True
    if item.kind == "pull_request":
        pr_num = item.metadata.get("pr_number")
        if isinstance(pr_num, int):
            pr_repo = str(item.metadata.get("repo_full_name") or sample_repo)
            if _pr_key(pr_repo, pr_num) in removed_pr_keys:
                return True
    if item.kind == "timeline_event" and item.metadata.get("source_type") == "pull_request":
        src_num = item.metadata.get("source_number")
        if isinstance(src_num, int):
            src_repo = str(item.metadata.get("source_repo") or sample_repo)
            if _pr_key(src_repo, src_num) in removed_pr_keys:
                return True
    return False


def strip_future_events(sample: DatasetSample) -> DatasetSample:
    """Return a copy of ``sample`` with any events/PRs after ``observed_at`` removed.

    Removes ``related_prs`` whose ``created_at`` or ``merged_at`` is strictly after
    ``sample.observed_at``, removes ``evidence`` items with ``created_at`` strictly after
    ``sample.observed_at`` (or linked to removed future PRs), and sanitizes
    ``target.evidence_ids`` to reference only remaining evidence items.
    """
    observed_dt = parse_iso_datetime(sample.observed_at)
    if observed_dt is None:
        return sample.model_copy(deep=True)

    kept_prs: list[PullRequestRef] = []
    removed_pr_keys: set[tuple[str, int]] = set()
    for pr in sample.related_prs:
        if _is_future_pr(pr, observed_dt):
            removed_pr_keys.add(_pr_key(pr.repo_full_name, pr.number))
        else:
            kept_prs.append(pr.model_copy(deep=True))

    kept_evidence = [
        item.model_copy(deep=True)
        for item in sample.evidence
        if not _is_future_evidence(
            item,
            sample_repo=sample.repo_full_name,
            observed_dt=observed_dt,
            removed_pr_keys=removed_pr_keys,
        )
    ]
    remaining_ids = {item.id for item in kept_evidence}
    sanitized_target = sample.target.model_copy(
        update={"evidence_ids": [eid for eid in sample.target.evidence_ids if eid in remaining_ids]}
    )

    return sample.model_copy(
        deep=True,
        update={
            "evidence": kept_evidence,
            "related_prs": kept_prs,
            "target": sanitized_target,
        },
    )
