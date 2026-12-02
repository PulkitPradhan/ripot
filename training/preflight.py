"""Hardware, power, disk, and dual-authorization preflight checks for training."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ripot.cli.doctor import DiskInfo, PowerStatus, read_disk_info, read_power_status
from ripot.config import Settings, get_settings
from training.config import TrainingConfig


class PreflightReport(BaseModel):
    """Structured result of training preflight safety checks."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    env_authorized: bool
    cli_authorized: bool
    on_ac_power: bool | None
    free_disk_gib: float
    min_free_disk_gib: float
    cuda_checked: bool
    cuda_available: bool | None = None
    gpu_name: str | None = None
    gpu_vram_gib: float | None = None
    min_vram_gib: float
    errors: list[str] = Field(default_factory=list)


def _import_torch() -> Any:
    return importlib.import_module("torch")


def _probe_disk_target(output_dir: Path) -> Path:
    candidate = output_dir
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate if candidate.exists() else Path.cwd()


def run_training_preflight(
    config: TrainingConfig,
    cli_authorized: bool,
    check_cuda: bool = True,
    *,
    min_free_disk_gib: float = 5.0,
    min_vram_gib: float = 7.5,
    settings: Settings | None = None,
    power_status: PowerStatus | None = None,
    disk_info: DiskInfo | None = None,
) -> PreflightReport:
    """Verify dual authorization, AC power, disk headroom, and CUDA VRAM before training."""
    cfg = settings or get_settings()
    power = power_status or read_power_status()
    disk = disk_info or read_disk_info(_probe_disk_target(config.output_dir))

    errors: list[str] = []

    env_authorized = bool(cfg.authorize_training)
    if not env_authorized:
        errors.append(
            "Environment authorization missing: RIPOT_AUTHORIZE_TRAINING must be set to true."
        )
    if not cli_authorized:
        errors.append(
            "CLI authorization missing: pass --authorize-training explicitly to run training."
        )

    if power.on_ac_power is False:
        errors.append("AC power check failed: system is running on battery (on_ac_power=False).")
    elif power.on_ac_power is None:
        errors.append(
            "AC power check failed closed: unable to verify AC power state (on_ac_power=None)."
        )

    if disk.free_gib < min_free_disk_gib:
        errors.append(
            f"Insufficient free disk space: {disk.free_gib:.2f} GiB available, "
            f"requires >= {min_free_disk_gib:.2f} GiB."
        )

    cuda_available: bool | None = None
    gpu_name: str | None = None
    gpu_vram_gib: float | None = None

    if check_cuda:
        try:
            torch_mod = _import_torch()
        except ImportError:
            cuda_available = False
            errors.append(
                "PyTorch ('torch') is not installed in this environment; install isolated "
                "ML training dependencies before executing GPU training."
            )
        else:
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is None or not cuda.is_available():
                cuda_available = False
                errors.append("CUDA device is unavailable in PyTorch.")
            else:
                cuda_available = True
                props = cuda.get_device_properties(0)
                gpu_name = str(getattr(props, "name", "unknown"))
                total_bytes = int(getattr(props, "total_memory", 0))
                gpu_vram_gib = round(total_bytes / (1024.0**3), 2)
                if gpu_vram_gib < min_vram_gib:
                    errors.append(
                        f"Insufficient GPU VRAM on {gpu_name}: {gpu_vram_gib:.2f} GiB detected, "
                        f"requires >= {min_vram_gib:.2f} GiB."
                    )

    return PreflightReport(
        passed=(len(errors) == 0),
        env_authorized=env_authorized,
        cli_authorized=cli_authorized,
        on_ac_power=power.on_ac_power,
        free_disk_gib=disk.free_gib,
        min_free_disk_gib=min_free_disk_gib,
        cuda_checked=check_cuda,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        gpu_vram_gib=gpu_vram_gib,
        min_vram_gib=min_vram_gib,
        errors=errors,
    )
