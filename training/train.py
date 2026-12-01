"""Training entrypoint placeholder guarded by authorization and AC power checks.

Gate 5 will expand this module with actual fine-tuning workflows.
"""

from __future__ import annotations

import sys

from ripot.cli.doctor import PowerStatus, read_power_status
from ripot.config import Settings, get_settings


class TrainingGuardError(RuntimeError):
    """Raised when training preconditions (authorization and AC power) are not met."""


def ensure_training_allowed(
    settings: Settings | None = None,
    power_status: PowerStatus | None = None,
) -> None:
    """Verify explicit authorization and connected AC power before training."""
    cfg = settings or get_settings()
    if not cfg.authorize_training:
        raise TrainingGuardError(
            "Training refused: RIPOT_AUTHORIZE_TRAINING must be set to true explicitly."
        )

    power = power_status or read_power_status()
    if power.on_ac_power is not True:
        raise TrainingGuardError(
            "Training refused: AC power must be connected and verified before running training."
        )


def main() -> int:
    """Placeholder entrypoint that enforces training guardrails."""
    ensure_training_allowed()
    raise NotImplementedError("Training pipeline is not implemented until Gate 5.")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (TrainingGuardError, NotImplementedError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
