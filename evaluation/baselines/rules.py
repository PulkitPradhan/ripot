"""Deterministic rule-based baseline wrapper for the evaluation harness."""

from __future__ import annotations

from collections.abc import Sequence

from ripot.datasets.schema import DatasetSample
from ripot.verification.models import VerificationPrediction
from ripot.verification.rules import DeterministicRuleClassifier

__all__ = ["DeterministicRuleClassifier", "RulesBaseline"]


class RulesBaseline:
    """Evaluation-harness adapter around ``DeterministicRuleClassifier``."""

    name: str = "rules"

    def __init__(self) -> None:
        self._classifier = DeterministicRuleClassifier()

    def fit(self, train_samples: Sequence[DatasetSample]) -> RulesBaseline:
        """No-op fit for deterministic rules (present for uniform baseline interface)."""
        _ = train_samples
        return self

    def evaluate_sample(self, sample: DatasetSample) -> VerificationPrediction:
        """Evaluate a single ``DatasetSample`` deterministically."""
        return self._classifier.evaluate_sample(sample)

    def predict_batch(self, samples: Sequence[DatasetSample]) -> list[VerificationPrediction]:
        """Predict structured verification outputs for a batch of samples."""
        return self._classifier.predict_batch(samples)
