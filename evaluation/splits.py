"""Temporally ordered dataset splitting and cross-split verification."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from math import isfinite

from pydantic import BaseModel, ConfigDict, Field

from ripot.datasets.schema import DatasetSample
from ripot.verification.guards import (
    TemporalEvidenceError,
    observation_cutoff,
    strip_future_events,
)

__all__ = [
    "LeakageCheckReport",
    "SplitAssignment",
    "build_leakage_free_splits",
    "strip_future_events",
    "verify_no_leakage",
]


class SplitAssignment(BaseModel):
    """Temporally ordered train/validation/test partition of ``DatasetSample`` objects."""

    model_config = ConfigDict(extra="forbid")

    train: list[DatasetSample] = Field(default_factory=list)
    val: list[DatasetSample] = Field(default_factory=list)
    test: list[DatasetSample] = Field(default_factory=list)
    group_ids: dict[str, str] = Field(default_factory=dict)
    temporal_partition_warning: str | None = None


class LeakageCheckReport(BaseModel):
    """Verification report checking sample ID, repo family, PR, and cross-ref isolation."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    errors: list[str] = Field(default_factory=list)
    overlapping_sample_ids: list[str] = Field(default_factory=list)
    overlapping_repo_families: list[str] = Field(default_factory=list)
    overlapping_repositories: list[str] = Field(default_factory=list)
    overlapping_prs: list[str] = Field(default_factory=list)
    overlapping_cross_refs: list[str] = Field(default_factory=list)
    temporal_partition_warning: str | None = None


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _extract_sample_link_keys(sample: DatasetSample) -> list[tuple[object, ...]]:
    """Extract all grouping keys (repo_family, issue ref, PRs, cross-refs) for Union-Find."""
    repo_lower = sample.repo_full_name.strip().lower()
    keys: list[tuple[object, ...]] = [
        ("family", sample.repo_family.strip().lower()),
        ("repo", repo_lower),
        ("gh_ref", repo_lower, sample.issue_number),
    ]
    for pr in sample.related_prs:
        pr_repo = pr.repo_full_name.strip().lower()
        keys.append(("gh_ref", pr_repo, pr.number))
        for closed_num in pr.closing_issue_numbers:
            keys.append(("gh_ref", pr_repo, closed_num))

    for item in sample.evidence:
        if item.kind == "pull_request":
            pr_num = item.metadata.get("pr_number")
            if isinstance(pr_num, int):
                pr_repo = str(item.metadata.get("repo_full_name") or repo_lower).strip().lower()
                keys.append(("gh_ref", pr_repo, pr_num))
        elif item.kind == "timeline_event":
            src_num = item.metadata.get("source_number")
            if isinstance(src_num, int):
                src_repo = str(item.metadata.get("source_repo") or repo_lower).strip().lower()
                keys.append(("gh_ref", src_repo, src_num))

    return keys


def _chronological_blocks(
    components: Sequence[list[DatasetSample]],
) -> list[list[DatasetSample]]:
    """Combine component intervals that admit no strict boundary between them."""
    ordered = sorted(
        (
            sorted(members, key=lambda s: (observation_cutoff(s), s.sample_id))
            for members in components
        ),
        key=lambda group: (observation_cutoff(group[0]), group[0].sample_id),
    )
    blocks: list[list[DatasetSample]] = []
    latest: datetime | None = None
    for members in ordered:
        first, last = observation_cutoff(members[0]), observation_cutoff(members[-1])
        if latest is not None and first <= latest:
            blocks[-1].extend(members)
            latest = max(latest, last)
        else:
            blocks.append(members)
            latest = last
    return [
        sorted(block, key=lambda sample: (observation_cutoff(sample), sample.sample_id))
        for block in blocks
    ]


def _partition_ordered_groups(
    groups: Sequence[list[DatasetSample]],
    *,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[list[int], list[int], list[int]]:
    """Assign chronologically ordered groups to (train, val, test) indices."""
    k = len(groups)
    if k == 0:
        return ([], [], [])

    sizes = [len(g) for g in groups]
    total = sum(sizes)

    if k == 1:
        if train_ratio >= val_ratio and train_ratio >= test_ratio:
            return ([0], [], [])
        if val_ratio >= test_ratio:
            return ([], [0], [])
        return ([], [], [0])

    active_splits = [
        name
        for name, ratio in (("train", train_ratio), ("val", val_ratio), ("test", test_ratio))
        if ratio > 0.0
    ]
    if len(active_splits) == 1:
        only = active_splits[0]
        indices = list(range(k))
        return (
            indices if only == "train" else [],
            indices if only == "val" else [],
            indices if only == "test" else [],
        )
    if k == 2 and len(active_splits) == 3:
        return ([0], [1], []) if val_ratio >= test_ratio else ([0], [], [1])

    if len(active_splits) == 2:
        first, second = active_splits
        first_ratio = train_ratio if first == "train" else val_ratio
        target_first = first_ratio * total
        prefix = 0
        best_cut = 1
        best_err = float("inf")
        for cut in range(1, k):
            prefix += sizes[cut - 1]
            err = abs(prefix - target_first)
            if err < best_err:
                best_err = err
                best_cut = cut
        first_idx = list(range(0, best_cut))
        second_idx = list(range(best_cut, k))
        return (
            first_idx if first == "train" else [],
            first_idx if first == "val" else (second_idx if second == "val" else []),
            second_idx if second == "test" else [],
        )

    # All three splits active and k >= 3: reserve at least 1 group per split.
    target_train = train_ratio * total
    target_val = val_ratio * total
    target_test = test_ratio * total

    prefix_sums = [0] * (k + 1)
    for idx, sz in enumerate(sizes):
        prefix_sums[idx + 1] = prefix_sums[idx] + sz

    if k <= 300:
        best_i, best_j = 1, 2
        best_score = float("inf")
        for i in range(1, k - 1):
            n_train = prefix_sums[i]
            for j in range(i + 1, k):
                n_val = prefix_sums[j] - prefix_sums[i]
                n_test = total - prefix_sums[j]
                score = (
                    (n_train - target_train) ** 2
                    + (n_val - target_val) ** 2
                    + (n_test - target_test) ** 2
                )
                if score < best_score:
                    best_score = score
                    best_i, best_j = i, j
    else:
        best_i = min(
            range(1, k - 1),
            key=lambda idx: abs(prefix_sums[idx] - target_train),
        )
        best_j = min(
            range(best_i + 1, k),
            key=lambda idx: abs((prefix_sums[idx] - prefix_sums[best_i]) - target_val),
        )

    return (list(range(0, best_i)), list(range(best_i, best_j)), list(range(best_j, k)))


def build_leakage_free_splits(
    samples: Sequence[DatasetSample],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    strip_future: bool = True,
) -> SplitAssignment:
    """Partition ``samples`` by known linkage and non-overlapping observation times.

    Uses Union-Find across ``repo_family``, shared ``related_prs``, closing issue
    references, and timeline cross-references so related issues/PRs or forks/same-org
    repositories never span splits. Groups are ordered chronologically by observation
    time so newer groups fall toward ``val``/``test``.
    """
    for name, ratio in (
        ("train_ratio", train_ratio),
        ("val_ratio", val_ratio),
        ("test_ratio", test_ratio),
    ):
        if not isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
            msg = f"{name} must be between 0.0 and 1.0, got {ratio}"
            raise ValueError(msg)
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        msg = (
            "train_ratio + val_ratio + test_ratio must sum to 1.0, got "
            f"{train_ratio + val_ratio + test_ratio:.6f}"
        )
        raise ValueError(msg)

    seen_ids: set[str] = set()
    for sample in samples:
        if sample.sample_id in seen_ids:
            msg = f"Duplicate sample_id in input samples: {sample.sample_id!r}"
            raise ValueError(msg)
        seen_ids.add(sample.sample_id)

    if not samples:
        return SplitAssignment()

    uf = _UnionFind(len(samples))
    key_to_first_idx: dict[tuple[object, ...], int] = {}
    for idx, sample in enumerate(samples):
        for key in _extract_sample_link_keys(sample):
            first = key_to_first_idx.get(key)
            if first is None:
                key_to_first_idx[key] = idx
            else:
                uf.union(first, idx)

    components: dict[int, list[DatasetSample]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        components[uf.find(idx)].append(sample)

    group_lists = _chronological_blocks(list(components.values()))

    train_g, val_g, test_g = _partition_ordered_groups(
        group_lists,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    group_ids: dict[str, str] = {}
    for g_idx, grp in enumerate(group_lists):
        g_name = f"group_{g_idx:04d}_{grp[0].repo_family.strip().lower()}"
        for sample in grp:
            group_ids[sample.sample_id] = g_name

    def _collect(indices: Sequence[int]) -> list[DatasetSample]:
        out: list[DatasetSample] = []
        for idx in indices:
            for sample in group_lists[idx]:
                cleaned = (
                    strip_future_events(sample) if strip_future else sample.model_copy(deep=True)
                )
                out.append(cleaned)
        return out

    requested_splits = sum(ratio > 0 for ratio in (train_ratio, val_ratio, test_ratio))
    warning = None
    if len(group_lists) < requested_splits:
        warning = (
            "Too few disjoint observation intervals to populate all requested splits "
            "while preserving repository and reference groups."
        )
    assignment = SplitAssignment(
        train=_collect(train_g),
        val=_collect(val_g),
        test=_collect(test_g),
        group_ids=group_ids,
        temporal_partition_warning=warning,
    )
    verify_no_leakage(assignment, raise_on_error=True)
    return assignment


def _split_pr_keys(sample: DatasetSample) -> set[str]:
    keys: set[str] = set()
    for pr in sample.related_prs:
        keys.add(f"{pr.repo_full_name.strip().lower()}#{pr.number}")
    return keys


def _split_cross_ref_keys(sample: DatasetSample) -> set[str]:
    return {f"{key[1]}#{key[2]}" for key in _extract_sample_link_keys(sample) if key[0] == "gh_ref"}


def verify_no_leakage(
    splits: SplitAssignment,
    *,
    raise_on_error: bool = False,
) -> LeakageCheckReport:
    """Verify zero overlap of sample IDs, repo families, PRs, and cross-refs across splits."""
    split_map: dict[str, list[DatasetSample]] = {
        "train": splits.train,
        "val": splits.val,
        "test": splits.test,
    }

    errors: list[str] = []
    sample_id_splits: dict[str, list[str]] = defaultdict(list)
    family_splits: dict[str, set[str]] = defaultdict(set)
    repo_splits: dict[str, set[str]] = defaultdict(set)
    pr_splits: dict[str, set[str]] = defaultdict(set)
    xref_splits: dict[str, set[str]] = defaultdict(set)

    for split_name, items in split_map.items():
        for sample in items:
            sample_id_splits[sample.sample_id].append(split_name)
            family_splits[sample.repo_family.strip().lower()].add(split_name)
            repo_splits[sample.repo_full_name.strip().lower()].add(split_name)
            for pr_key in _split_pr_keys(sample):
                pr_splits[pr_key].add(split_name)
            for ref_key in _split_cross_ref_keys(sample):
                xref_splits[ref_key].add(split_name)

    previous_end: datetime | None = None
    for split_name, items in split_map.items():
        timestamps: list[datetime] = []
        for sample in items:
            try:
                timestamps.append(observation_cutoff(sample))
            except TemporalEvidenceError:
                errors.append(f"Invalid observation timestamps in {split_name} split.")
                break
        if timestamps:
            if previous_end is not None and min(timestamps) <= previous_end:
                errors.append(f"Observation intervals overlap or are reversed at {split_name}.")
            previous_end = (
                max(timestamps) if previous_end is None else max(previous_end, *timestamps)
            )

    overlapping_sample_ids = sorted(
        sid for sid, locations in sample_id_splits.items() if len(locations) > 1
    )
    if overlapping_sample_ids:
        errors.append(
            f"Duplicate/overlapping sample_ids across splits: {', '.join(overlapping_sample_ids)}"
        )

    overlapping_repo_families = sorted(fam for fam, locs in family_splits.items() if len(locs) > 1)
    if overlapping_repo_families:
        errors.append(
            f"Overlapping repo_family values across splits: {', '.join(overlapping_repo_families)}"
        )

    overlapping_repositories = sorted(repo for repo, locs in repo_splits.items() if len(locs) > 1)
    if overlapping_repositories:
        errors.append(
            f"Overlapping repositories across splits: {', '.join(overlapping_repositories)}"
        )

    overlapping_prs = sorted(pr_key for pr_key, locs in pr_splits.items() if len(locs) > 1)
    if overlapping_prs:
        errors.append(f"Overlapping related PRs across splits: {', '.join(overlapping_prs)}")

    overlapping_cross_refs = sorted(
        ref_key for ref_key, locs in xref_splits.items() if len(locs) > 1
    )
    if overlapping_cross_refs:
        errors.append(
            f"Overlapping cross-references across splits: {', '.join(overlapping_cross_refs)}"
        )

    report = LeakageCheckReport(
        passed=(len(errors) == 0),
        errors=errors,
        overlapping_sample_ids=overlapping_sample_ids,
        overlapping_repo_families=overlapping_repo_families,
        overlapping_repositories=overlapping_repositories,
        overlapping_prs=overlapping_prs,
        overlapping_cross_refs=overlapping_cross_refs,
        temporal_partition_warning=splits.temporal_partition_warning,
    )
    if raise_on_error and not report.passed:
        raise AssertionError("; ".join(report.errors))
    return report
