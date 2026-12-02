"""Training infrastructure, configuration, preflight guards, and SFT data prep."""

from __future__ import annotations

from training.config import TrainingConfig, load_training_config
from training.data import (
    PreparedSFTDataset,
    SFTExample,
    compute_assistant_loss_mask,
    prepare_sft_dataset,
)
from training.preflight import PreflightReport, run_training_preflight

__all__ = [
    "PreflightReport",
    "PreparedSFTDataset",
    "SFTExample",
    "TrainingConfig",
    "compute_assistant_loss_mask",
    "load_training_config",
    "prepare_sft_dataset",
    "run_training_preflight",
]
