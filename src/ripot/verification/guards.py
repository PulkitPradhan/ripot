"""Validate cutoffs and screen evidence and labels for temporal inconsistencies."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime

from ripot.datasets.schema import (
    CompletenessIndicators,
    ContributionPolicy,
    DatasetSample,
    DatasetTarget,
    EvidenceItem,
    PullRequestRef,
)

_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})",
    flags=re.ASCII,
)


class TemporalEvidenceError(ValueError):
    """The sample cannot be safely interpreted at its observation cutoff."""


def parse_iso_datetime(value: str | None) -> datetime | None:
    """Parse an explicit, offset-aware timestamp, leaving invalid values unknown."""
    if value is None or not _TIMESTAMP.fullmatch(value):
        return None
    try:
        return datetime.fromisoformat(value).astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def is_after_cutoff(value: str | None, cutoff: datetime | None) -> bool:
    """Check whether two known instants put the value beyond the cutoff."""
    parsed = parse_iso_datetime(value)
    return cutoff is not None and parsed is not None and parsed > cutoff


def _in_window(value: str | None, cutoff: datetime) -> bool:
    timestamp = parse_iso_datetime(value)
    return timestamp is not None and timestamp <= cutoff


def _optional_in_window(value: object, cutoff: datetime) -> bool:
    return value is None or (isinstance(value, str) and _in_window(value, cutoff))


def observation_cutoff(sample: DatasetSample) -> datetime:
    """Validate the observation cutoff and timestamps for mutable issue fields."""
    cutoff = parse_iso_datetime(sample.observed_at)
    if cutoff is None:
        raise TemporalEvidenceError("Invalid or ambiguous observation timestamp.")

    created = parse_iso_datetime(sample.created_at)
    updated = parse_iso_datetime(sample.updated_at)
    if created is None or updated is None or not created <= updated <= cutoff:
        raise TemporalEvidenceError("Issue state and text have unreliable timestamps.")

    if not _optional_in_window(sample.closed_at, cutoff):
        raise TemporalEvidenceError("Issue closure timestamp is unavailable or after the cutoff.")
    return cutoff


def _usable_pr(pr: PullRequestRef, cutoff: datetime) -> bool:
    return (
        _in_window(pr.created_at, cutoff)
        and all(
            _optional_in_window(value, cutoff)
            for value in (pr.updated_at, pr.closed_at, pr.merged_at, pr.captured_at)
        )
        and (not pr.merged or _in_window(pr.merged_at, cutoff))
    )


def _pr_key(repo_full_name: str, pr_number: int) -> tuple[str, int]:
    return (repo_full_name.strip().lower(), pr_number)


def unambiguous_pr_numbers(prs: Sequence[PullRequestRef]) -> list[int]:
    """Return PR numbers that identify exactly one repository in the sample."""
    repositories: dict[int, set[str]] = {}
    for pr in prs:
        repo, number = _pr_key(pr.repo_full_name, pr.number)
        repositories.setdefault(number, set()).add(repo)
    return [number for number, repos in repositories.items() if len(repos) == 1]


def _usable_evidence(
    item: EvidenceItem,
    *,
    sample_repo: str,
    cutoff: datetime,
    removed_pr_keys: set[tuple[str, int]],
) -> bool:
    if not _in_window(item.created_at, cutoff) or not all(
        _optional_in_window(value, cutoff)
        for value in (item.updated_at, item.captured_at, item.metadata.get("updated_at"))
    ):
        return False

    if item.kind == "pull_request":
        pr_number = item.metadata.get("pr_number")
        pr_repo = str(item.metadata.get("repo_full_name") or sample_repo)
    elif item.kind == "timeline_event" and item.metadata.get("source_type") == "pull_request":
        pr_number = item.metadata.get("source_number")
        pr_repo = str(item.metadata.get("source_repo") or sample_repo)
    else:
        return True

    return type(pr_number) is int and _pr_key(pr_repo, pr_number) not in removed_pr_keys


def strip_future_events(sample: DatasetSample) -> DatasetSample:
    """Screen known temporal inconsistencies without certifying historical provenance."""
    cutoff = observation_cutoff(sample)
    kept_prs = [pr for pr in sample.related_prs if _usable_pr(pr, cutoff)]
    removed_pr_keys = {_pr_key(pr.repo_full_name, pr.number) for pr in sample.related_prs} - {
        _pr_key(pr.repo_full_name, pr.number) for pr in kept_prs
    }

    policy = sample.contribution_policy
    policy_usable = _optional_in_window(policy.captured_at, cutoff)
    if not policy_usable:
        policy = ContributionPolicy(has_contributing_file=False)

    kept_evidence = [
        item
        for item in sample.evidence
        if (item.kind != "contributing_policy" or policy_usable)
        and _usable_evidence(
            item,
            sample_repo=sample.repo_full_name,
            cutoff=cutoff,
            removed_pr_keys=removed_pr_keys,
        )
    ]
    remaining_ids = {item.id for item in kept_evidence}
    target = sample.target
    if not set(target.evidence_ids) <= remaining_ids or not policy_usable:
        target = DatasetTarget()

    completeness = sample.completeness
    if (
        len(kept_evidence) != len(sample.evidence)
        or len(kept_prs) != len(sample.related_prs)
        or not policy_usable
    ):
        completeness = CompletenessIndicators(
            has_body=completeness.has_body,
            comments_count=sum(item.kind == "comment" for item in kept_evidence),
            timeline_available=False,
            contributing_checked=completeness.contributing_checked and policy_usable,
            pr_cross_refs_checked=False,
            missing_evidence=["temporal_filter"],
            completeness_score=0.0,
        )
    return sample.model_copy(
        update={
            "evidence": kept_evidence,
            "related_prs": kept_prs,
            "target": target,
            "contribution_policy": policy,
            "completeness": completeness,
        },
    ).model_copy(deep=True)


def require_point_in_time(sample: DatasetSample) -> None:
    """Require an explicit snapshot claim and a valid authoritative issue cutoff."""
    if sample.temporal_provenance != "point_in_time":
        raise TemporalEvidenceError(
            "Temporal provenance is unknown or retrospective; a point-in-time snapshot is required."
        )
    observation_cutoff(sample)


def research_sample(sample: DatasetSample) -> DatasetSample:
    """Reject a research row when filtering may invalidate its recorded annotation."""
    require_point_in_time(sample)
    clean = strip_future_events(sample)
    if clean.target.status is None or clean.target.recommend is None:
        raise TemporalEvidenceError("The target is absent or stale after temporal filtering.")
    if (
        len(clean.evidence) != len(sample.evidence)
        or len(clean.related_prs) != len(sample.related_prs)
        or "temporal_filter" in clean.completeness.missing_evidence
    ):
        raise TemporalEvidenceError("Temporal filtering changed evidence supporting the target.")
    return clean
