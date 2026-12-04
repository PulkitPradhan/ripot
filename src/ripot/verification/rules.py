"""Deterministic evidence-grounded rule classifier for Phase 1 triage."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from ripot.datasets.schema import (
    ClassificationLabel,
    DatasetSample,
    PullRequestRef,
    resolve_primary_label,
)
from ripot.evidence.extractor import (
    ABANDON_CLAIM_RE,
    BLOCKING_RESTRICTIONS,
    CLAIM_RE,
    NEEDS_INVESTIGATION_LABELS,
    NON_ACTIONABLE_LABELS,
)
from ripot.verification.guards import TemporalEvidenceError, parse_iso_datetime, strip_future_events
from ripot.verification.models import VerificationPrediction

_RESTRICTION_LABELS: frozenset[str] = frozenset(
    {
        "maintainer-only",
        "maintainer only",
        "core-only",
        "internal-only",
        "closed-to-external-prs",
    }
)


def _collect_retrieved_pr_numbers(sample: DatasetSample) -> list[int]:
    seen: set[int] = set()
    ordered: list[int] = []

    def _add(pr_num: int) -> None:
        if pr_num >= 1 and pr_num not in seen:
            seen.add(pr_num)
            ordered.append(pr_num)

    for pr in sample.related_prs:
        _add(pr.number)

    for item in sample.evidence:
        if item.kind == "pull_request":
            pr_num = item.metadata.get("pr_number")
            if isinstance(pr_num, int):
                _add(pr_num)
        elif item.kind == "timeline_event" and item.metadata.get("source_type") == "pull_request":
            src_num = item.metadata.get("source_number")
            if isinstance(src_num, int):
                _add(src_num)

    return ordered


def _compute_confidence(
    primary: ClassificationLabel,
    sample: DatasetSample,
    *,
    open_prs: Sequence[PullRequestRef],
    merged_prs: Sequence[PullRequestRef],
    blocking_restrictions: Sequence[str],
    has_assignee: bool,
    abandoned_claim: bool,
) -> float:
    completeness = sample.completeness.completeness_score
    if primary == ClassificationLabel.ACTIONABLE:
        score = 0.55 + 0.30 * completeness
        if sample.contribution_policy.has_contributing_file:
            score += 0.05
        if len(sample.issue_body.strip()) >= 100:
            score += 0.05
        if abandoned_claim:
            score -= 0.10
    elif primary == ClassificationLabel.ALREADY_FIXED:
        score = 0.96 if merged_prs else 0.91
    elif primary == ClassificationLabel.CONTRIBUTION_RESTRICTED:
        score = 0.94 if blocking_restrictions else 0.88
    elif primary == ClassificationLabel.NOT_ACTIONABLE:
        score = 0.92 if sample.issue_state.lower() == "closed" else 0.87
    elif primary == ClassificationLabel.EXISTING_FIX_PR:
        has_ready_pr = any(not pr.draft for pr in open_prs)
        score = 0.92 if has_ready_pr else 0.85
    elif primary == ClassificationLabel.CLAIMED:
        score = 0.84 if has_assignee else 0.76
    else:
        # NEEDS_INVESTIGATION
        score = 0.35 + 0.25 * completeness

    return round(min(max(score, 0.0), 0.99), 4)


def _sort_timestamp_key(created_at: str | None, index: int) -> tuple[datetime, int]:
    parsed = parse_iso_datetime(created_at)
    if parsed is None:
        return (datetime.min.replace(tzinfo=UTC), index)
    return (parsed, index)


class DeterministicRuleClassifier:
    """Leakage-guarded deterministic rule classifier over ``DatasetSample`` records."""

    name: str = "deterministic_rules"

    def evaluate_sample(self, sample: DatasetSample) -> VerificationPrediction:
        """Evaluate a single ``DatasetSample`` after stripping future events."""
        try:
            clean = strip_future_events(sample)
        except TemporalEvidenceError as exc:
            return VerificationPrediction.insufficient_evidence(sample.sample_id, str(exc))
        evidence_ids_available = {item.id for item in clean.evidence}
        cited_ids: list[str] = []
        conditions: list[ClassificationLabel] = []
        rationale_reasons: list[str] = []

        def _cite(eid: str) -> None:
            if eid in evidence_ids_available and eid not in cited_ids:
                cited_ids.append(eid)

        pr_evidence_map: dict[tuple[str, int], str] = {}
        for item in clean.evidence:
            if item.kind == "pull_request":
                pr_repo = str(item.metadata.get("repo_full_name") or clean.repo_full_name)
                pr_num = item.metadata.get("pr_number")
                if isinstance(pr_num, int):
                    pr_evidence_map[(pr_repo, pr_num)] = item.id

        # 1. Merged / completed fixes -> ALREADY_FIXED.
        merged_prs = [pr for pr in clean.related_prs if pr.merged]
        if merged_prs:
            conditions.append(ClassificationLabel.ALREADY_FIXED)
            rationale_reasons.append(f"{len(merged_prs)} merged PR(s)")
            for pr in merged_prs:
                eid = pr_evidence_map.get((pr.repo_full_name, pr.number))
                if eid:
                    _cite(eid)

        merged_timeline = [
            item
            for item in clean.evidence
            if item.kind == "timeline_event" and item.metadata.get("event_type") == "merged"
        ]
        if merged_timeline:
            conditions.append(ClassificationLabel.ALREADY_FIXED)
            rationale_reasons.append("merged timeline event")
            for item in merged_timeline:
                _cite(item.id)

        if clean.issue_state.lower() == "closed" and clean.state_reason == "completed":
            conditions.append(ClassificationLabel.ALREADY_FIXED)
            rationale_reasons.append("closed as completed")
            _cite("repo_metadata")
            for item in clean.evidence:
                if item.kind == "timeline_event" and item.metadata.get("event_type") in {
                    "closed",
                    "merged",
                }:
                    _cite(item.id)

        # 2. Contribution policy / label restrictions -> CONTRIBUTION_RESTRICTED.
        lowered_labels = {lbl.strip().lower() for lbl in clean.labels}
        blocking_restrictions = [
            r for r in clean.contribution_policy.restrictions_detected if r in BLOCKING_RESTRICTIONS
        ]
        restriction_labels = sorted(lowered_labels & _RESTRICTION_LABELS)
        if blocking_restrictions or restriction_labels:
            conditions.append(ClassificationLabel.CONTRIBUTION_RESTRICTED)
            details = blocking_restrictions or restriction_labels
            rationale_reasons.append(f"restricted ({', '.join(details)})")
            if "contributing" in evidence_ids_available and blocking_restrictions:
                _cite("contributing")
            else:
                _cite("repo_metadata")

        # 3. Closed not_planned / duplicate / wontfix -> NOT_ACTIONABLE.
        non_actionable_lbls = sorted(lowered_labels & NON_ACTIONABLE_LABELS)
        if (
            clean.issue_state.lower() == "closed"
            and clean.state_reason in {"not_planned", "duplicate"}
        ) or bool(non_actionable_lbls):
            conditions.append(ClassificationLabel.NOT_ACTIONABLE)
            reason_desc = clean.state_reason or ", ".join(non_actionable_lbls)
            rationale_reasons.append(f"non-actionable ({reason_desc})")
            _cite("repo_metadata")

        # 4. Active open or draft linked PRs -> EXISTING_FIX_PR.
        open_prs = [pr for pr in clean.related_prs if pr.state.lower() == "open" and not pr.merged]
        if open_prs:
            conditions.append(ClassificationLabel.EXISTING_FIX_PR)
            pr_nums = ", ".join(f"#{pr.number}" for pr in open_prs)
            rationale_reasons.append(f"open/draft PR(s) {pr_nums}")
            for pr in open_prs:
                eid = pr_evidence_map.get((pr.repo_full_name, pr.number))
                if eid:
                    _cite(eid)

        # 5. Active claims / assignees vs abandonment.
        abandoned_claim = False
        claimed_comment_id: str | None = None
        abandoned_comment_id: str | None = None
        comments_ordered = sorted(
            [(idx, item) for idx, item in enumerate(clean.evidence) if item.kind == "comment"],
            key=lambda pair: _sort_timestamp_key(pair[1].created_at, pair[0]),
        )
        for _, item in comments_ordered:
            if ABANDON_CLAIM_RE.search(item.text):
                if claimed_comment_id is not None or bool(clean.assignees):
                    abandoned_claim = True
                    abandoned_comment_id = item.id
                    claimed_comment_id = None
            elif CLAIM_RE.search(item.text):
                claimed_comment_id = item.id
                abandoned_claim = False
                abandoned_comment_id = None

        timeline_ordered = sorted(
            [
                (idx, item)
                for idx, item in enumerate(clean.evidence)
                if item.kind == "timeline_event"
            ],
            key=lambda pair: _sort_timestamp_key(pair[1].created_at, pair[0]),
        )
        assigned_seen = False
        unassigned_after_assign = False
        for _, item in timeline_ordered:
            ev_type = item.metadata.get("event_type")
            if ev_type == "assigned":
                assigned_seen = True
                unassigned_after_assign = False
            elif ev_type == "unassigned" and assigned_seen:
                unassigned_after_assign = True

        conflicting_claim_signal = bool(clean.assignees) and abandoned_claim
        if clean.assignees and not conflicting_claim_signal:
            conditions.append(ClassificationLabel.CLAIMED)
            rationale_reasons.append(f"assigned to {', '.join(clean.assignees)}")
            _cite("repo_metadata")
        elif claimed_comment_id is not None:
            conditions.append(ClassificationLabel.CLAIMED)
            rationale_reasons.append("active claim comment")
            _cite(claimed_comment_id)
        elif unassigned_after_assign or abandoned_comment_id is not None:
            abandoned_claim = True
            if abandoned_comment_id is not None:
                _cite(abandoned_comment_id)
            if conflicting_claim_signal:
                _cite("repo_metadata")
                rationale_reasons.append("conflicting assignee vs abandonment comment")
            else:
                rationale_reasons.append("abandoned prior claim")

        # 6. Missing critical evidence or conflicting uncertainty -> NEEDS_INVESTIGATION.
        missing_critical = (
            not clean.completeness.timeline_available
            or not clean.completeness.has_body
            or "comments:incomplete" in clean.completeness.missing_evidence
            or clean.completeness.completeness_score < 0.5
        )
        short_body = len(clean.issue_body.strip()) < 20
        closed_ambiguous = (
            clean.issue_state.lower() == "closed"
            and ClassificationLabel.ALREADY_FIXED not in conditions
            and ClassificationLabel.NOT_ACTIONABLE not in conditions
        )
        investigation_lbls = sorted(lowered_labels & NEEDS_INVESTIGATION_LABELS)
        if (
            missing_critical
            or short_body
            or closed_ambiguous
            or conflicting_claim_signal
            or bool(investigation_lbls)
        ):
            conditions.append(ClassificationLabel.NEEDS_INVESTIGATION)
            if conflicting_claim_signal:
                pass
            elif missing_critical:
                rationale_reasons.append("missing critical evidence")
            elif short_body:
                rationale_reasons.append("insufficient issue body detail")
            elif closed_ambiguous:
                rationale_reasons.append("closed without clear resolution")
            elif investigation_lbls:
                rationale_reasons.append(f"triage label ({', '.join(investigation_lbls)})")
            _cite("repo_metadata")
            if "issue_body" in evidence_ids_available:
                _cite("issue_body")

        # 7. Verified open opportunities -> ACTIONABLE.
        if not conditions and clean.issue_state.lower() == "open":
            conditions.append(ClassificationLabel.ACTIONABLE)
            rationale_reasons.append("open issue with complete evidence and no active blockers")
            _cite("repo_metadata")
            if "issue_body" in evidence_ids_available:
                _cite("issue_body")
            if "contributing" in evidence_ids_available:
                _cite("contributing")

        if not cited_ids and "repo_metadata" in evidence_ids_available:
            _cite("repo_metadata")

        primary = resolve_primary_label(
            conditions,
            abandoned_claim=abandoned_claim,
            missing_evidence=missing_critical or conflicting_claim_signal,
        )
        secondary = [
            label
            for label in dict.fromkeys(conditions)
            if label != primary and not (abandoned_claim and label == ClassificationLabel.CLAIMED)
        ]
        abstained = primary == ClassificationLabel.NEEDS_INVESTIGATION
        recommend = primary == ClassificationLabel.ACTIONABLE and not abstained
        confidence = _compute_confidence(
            primary,
            clean,
            open_prs=open_prs,
            merged_prs=merged_prs,
            blocking_restrictions=blocking_restrictions,
            has_assignee=bool(clean.assignees),
            abandoned_claim=abandoned_claim,
        )
        retrieved_prs = _collect_retrieved_pr_numbers(clean)
        rationale = f"{primary.value}: {'; '.join(rationale_reasons) or 'deterministic fallback'}."

        return VerificationPrediction(
            sample_id=clean.sample_id,
            status=primary,
            secondary_conditions=secondary,
            recommend=recommend,
            confidence=confidence,
            evidence_ids=cited_ids,
            retrieved_pr_numbers=retrieved_prs,
            abstained=abstained,
            rationale=rationale,
        )

    def predict_batch(self, samples: Sequence[DatasetSample]) -> list[VerificationPrediction]:
        """Evaluate a sequence of ``DatasetSample`` records deterministically."""
        return [self.evaluate_sample(sample) for sample in samples]
