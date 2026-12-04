"""CPU-safe classical ML baseline (TF-IDF + structured features + LogisticRegression)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse  # type: ignore[import-untyped]
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from ripot.datasets.schema import ClassificationLabel, DatasetSample
from ripot.evidence.extractor import ABANDON_CLAIM_RE, BLOCKING_RESTRICTIONS, CLAIM_RE
from ripot.verification.guards import strip_future_events
from ripot.verification.models import VerificationPrediction


def _extract_sample_text(clean: DatasetSample) -> str:
    """Build sanitized bounded text representation from non-future sample fields."""
    parts: list[str] = [
        clean.issue_title,
        clean.issue_body[:4000],
        " ".join(clean.labels),
        " ".join(clean.contribution_policy.restrictions_detected),
    ]
    for pr in clean.related_prs:
        merged_flag = "merged" if pr.merged else ""
        draft_flag = "draft" if pr.draft else ""
        parts.append(f"pr {pr.state} {merged_flag} {draft_flag} {pr.title}")
    for item in clean.evidence:
        if item.kind == "comment":
            parts.append(item.text[:1000])
    return "\n".join(p for p in parts if p).strip()


def _extract_structured_row(clean: DatasetSample) -> list[float]:
    """Build temporally screened numeric feature vector from non-future structured metadata."""
    open_prs = [pr for pr in clean.related_prs if pr.state.lower() == "open" and not pr.merged]
    draft_prs = [pr for pr in open_prs if pr.draft]
    merged_prs = [pr for pr in clean.related_prs if pr.merged]
    blocking_count = sum(
        1 for r in clean.contribution_policy.restrictions_detected if r in BLOCKING_RESTRICTIONS
    )

    has_claim_comment = False
    has_abandon_comment = False
    for item in clean.evidence:
        if item.kind != "comment":
            continue
        if ABANDON_CLAIM_RE.search(item.text):
            has_abandon_comment = True
            has_claim_comment = False
        elif CLAIM_RE.search(item.text):
            has_claim_comment = True
            has_abandon_comment = False

    return [
        1.0 if clean.issue_state.lower() == "open" else 0.0,
        1.0 if clean.state_reason == "completed" else 0.0,
        1.0 if clean.state_reason in {"not_planned", "duplicate"} else 0.0,
        1.0 if clean.assignees else 0.0,
        float(len(clean.assignees)),
        float(len(open_prs)),
        float(len(draft_prs)),
        float(len(merged_prs)),
        float(blocking_count),
        1.0 if clean.contribution_policy.has_contributing_file else 0.0,
        float(clean.completeness.completeness_score),
        1.0 if clean.completeness.timeline_available else 0.0,
        1.0 if clean.completeness.has_body else 0.0,
        min(len(clean.issue_body.strip()) / 500.0, 1.0),
        1.0 if has_claim_comment else 0.0,
        1.0 if has_abandon_comment else 0.0,
    ]


def _collect_evidence_and_prs(
    clean: DatasetSample,
    predicted_status: ClassificationLabel,
) -> tuple[list[str], list[int]]:
    """Select grounded non-future evidence IDs and retrieved PR numbers."""
    available_ids = {item.id for item in clean.evidence}
    cited: list[str] = []

    def _cite(eid: str) -> None:
        if eid in available_ids and eid not in cited:
            cited.append(eid)

    if "repo_metadata" in available_ids:
        _cite("repo_metadata")
    if "issue_body" in available_ids and predicted_status in {
        ClassificationLabel.ACTIONABLE,
        ClassificationLabel.NEEDS_INVESTIGATION,
    }:
        _cite("issue_body")
    if "contributing" in available_ids and predicted_status in {
        ClassificationLabel.CONTRIBUTION_RESTRICTED,
        ClassificationLabel.ACTIONABLE,
    }:
        _cite("contributing")

    pr_numbers: list[int] = []
    seen_prs: set[int] = set()
    for pr in clean.related_prs:
        if pr.number not in seen_prs:
            seen_prs.add(pr.number)
            pr_numbers.append(pr.number)

    if predicted_status in {
        ClassificationLabel.ALREADY_FIXED,
        ClassificationLabel.EXISTING_FIX_PR,
    }:
        for item in clean.evidence:
            if item.kind == "pull_request":
                _cite(item.id)

    if predicted_status == ClassificationLabel.CLAIMED:
        for item in clean.evidence:
            if item.kind == "comment" and CLAIM_RE.search(item.text):
                _cite(item.id)

    return (cited, pr_numbers)


class ClassicalMLBaseline:
    """TF-IDF + structured feature LogisticRegression baseline trained strictly on train."""

    name: str = "classical_ml"

    def __init__(self, *, max_features: int = 2000, random_state: int = 42) -> None:
        self.max_features = max_features
        self.random_state = random_state
        self._vectorizer: Any | None = None
        self._classifier: Any | None = None
        self._constant_label: ClassificationLabel | None = None
        self._class_labels: list[ClassificationLabel] = []
        self._is_fitted: bool = False

    def fit(self, train_samples: Sequence[DatasetSample]) -> ClassicalMLBaseline:
        """Fit TF-IDF + LogisticRegression exclusively on ``train_samples``."""
        if not train_samples:
            msg = "Cannot fit ClassicalMLBaseline on an empty train split."
            raise ValueError(msg)

        cleaned: list[DatasetSample] = []
        labels: list[str] = []
        for sample in train_samples:
            if sample.target.status is None:
                msg = (
                    f"Cannot train ClassicalMLBaseline on unlabelled sample "
                    f"{sample.sample_id!r} (target.status is None)."
                )
                raise ValueError(msg)
            cleaned.append(strip_future_events(sample))
            labels.append(sample.target.status.value)

        unique_labels = sorted(set(labels))
        if len(unique_labels) == 1:
            self._constant_label = ClassificationLabel(unique_labels[0])
            self._class_labels = [self._constant_label]
            self._vectorizer = None
            self._classifier = None
            self._is_fitted = True
            return self

        texts = [_extract_sample_text(s) for s in cleaned]
        structured: NDArray[np.float64] = np.asarray(
            [_extract_structured_row(s) for s in cleaned],
            dtype=np.float64,
        )
        struct_sparse = sparse.csr_matrix(structured)

        vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
            token_pattern=r"(?u)\b\w+\b",
        )
        try:
            text_matrix = vectorizer.fit_transform(texts)
            features = sparse.hstack([text_matrix, struct_sparse], format="csr")
            self._vectorizer = vectorizer
        except ValueError:
            # Fallback if all training texts are empty.
            self._vectorizer = None
            features = struct_sparse

        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_state,
        )
        clf.fit(features, labels)

        self._classifier = clf
        self._constant_label = None
        self._class_labels = [ClassificationLabel(lbl) for lbl in clf.classes_]
        self._is_fitted = True
        return self

    def _transform(self, clean_samples: Sequence[DatasetSample]) -> Any:
        structured: NDArray[np.float64] = np.asarray(
            [_extract_structured_row(s) for s in clean_samples],
            dtype=np.float64,
        )
        struct_sparse = sparse.csr_matrix(structured)
        if self._vectorizer is None:
            return struct_sparse
        texts = [_extract_sample_text(s) for s in clean_samples]
        text_matrix = self._vectorizer.transform(texts)
        return sparse.hstack([text_matrix, struct_sparse], format="csr")

    def _build_prediction(
        self,
        clean: DatasetSample,
        status: ClassificationLabel,
        confidence: float,
    ) -> VerificationPrediction:
        abstained = status == ClassificationLabel.NEEDS_INVESTIGATION
        recommend = status == ClassificationLabel.ACTIONABLE and not abstained
        evidence_ids, pr_numbers = _collect_evidence_and_prs(clean, status)
        clamped_conf = round(min(max(confidence, 0.0), 1.0), 4)
        rationale = (
            f"{status.value} (LogisticRegression p={clamped_conf:.3f}, "
            f"completeness={clean.completeness.completeness_score:.2f})."
        )
        return VerificationPrediction(
            sample_id=clean.sample_id,
            status=status,
            secondary_conditions=[],
            recommend=recommend,
            confidence=clamped_conf,
            evidence_ids=evidence_ids,
            retrieved_pr_numbers=pr_numbers,
            abstained=abstained,
            rationale=rationale,
        )

    def evaluate_sample(self, sample: DatasetSample) -> VerificationPrediction:
        """Predict structured output for one sample (stripping future events first)."""
        return self.predict_batch([sample])[0]

    def predict_batch(self, samples: Sequence[DatasetSample]) -> list[VerificationPrediction]:
        """Predict structured outputs for a sequence of samples."""
        if not self._is_fitted:
            msg = "ClassicalMLBaseline must be fitted on train_samples before calling predict."
            raise RuntimeError(msg)
        if not samples:
            return []

        cleaned = [strip_future_events(sample) for sample in samples]
        if self._constant_label is not None:
            return [self._build_prediction(clean, self._constant_label, 1.0) for clean in cleaned]

        assert self._classifier is not None
        features = self._transform(cleaned)
        probs: NDArray[np.float64] = self._classifier.predict_proba(features)
        best_indices = np.argmax(probs, axis=1)

        predictions: list[VerificationPrediction] = []
        for idx, clean in enumerate(cleaned):
            best_class_idx = int(best_indices[idx])
            status = self._class_labels[best_class_idx]
            confidence = float(probs[idx, best_class_idx])
            predictions.append(self._build_prediction(clean, status, confidence))
        return predictions
