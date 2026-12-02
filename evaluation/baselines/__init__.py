"""Phase 1 CPU-safe evaluation baselines."""

from evaluation.baselines.classical_ml import ClassicalMLBaseline
from evaluation.baselines.rules import DeterministicRuleClassifier, RulesBaseline

__all__ = [
    "ClassicalMLBaseline",
    "DeterministicRuleClassifier",
    "RulesBaseline",
]
