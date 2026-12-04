"""Unit and CLI tests for training preflight guards, dry-run mode, and metadata."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ripot.cli.doctor import DiskInfo, PowerStatus
from ripot.config import Settings
from ripot.datasets.schema import (
    AnnotationProvenance,
    ClassificationLabel,
    CompletenessIndicators,
    ContributionPolicy,
    DatasetSample,
    DatasetTarget,
    EvidenceItem,
)
from ripot.datasets.store import save_samples_jsonl
from training.config import load_training_config
from training.preflight import run_training_preflight
from training.train import (
    TrainingGuardError,
    main,
    prepare_checkpoint_dir,
    write_experiment_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample(idx: int) -> DatasetSample:
    repo = f"org{idx}/proj"
    return DatasetSample(
        sample_id=f"{repo}#{idx + 1}",
        repo_full_name=repo,
        repo_family=f"org{idx}",
        issue_number=idx + 1,
        issue_id=9000 + idx,
        issue_title=f"Issue {idx}",
        issue_body="Detailed reproducible steps for testing dry-run.",
        issue_state="open",
        author_login="tester",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-02T00:00:00Z",
        observed_at=f"2026-01-{10 + idx:02d}T00:00:00Z",
        temporal_provenance="point_in_time",
        html_url=f"https://github.com/{repo}/issues/{idx + 1}",
        evidence=[
            EvidenceItem(
                id="repo_metadata",
                kind="repo_metadata",
                source_ref=f"https://api.github.com/repos/{repo}",
                created_at="2026-01-01T00:00:00Z",
                text=f"repo={repo}",
            )
        ],
        contribution_policy=ContributionPolicy(has_contributing_file=True),
        completeness=CompletenessIndicators(
            has_body=True,
            comments_count=0,
            timeline_available=True,
            contributing_checked=True,
            pr_cross_refs_checked=True,
            completeness_score=1.0,
        ),
        target=DatasetTarget(
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            evidence_ids=["repo_metadata"],
        ),
        provenance=AnnotationProvenance(
            review_status="human_verified",
            annotator="tester",
            annotated_at="2026-01-20T00:00:00Z",
        ),
    )


def test_preflight_blocks_missing_auth_power_disk_and_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_training_preflight enforces env auth, CLI auth, AC power, disk, and CUDA VRAM."""
    cfg = load_training_config(Path("training/configs/qwen3_5_2b_bf16_lora.yaml"))
    ok_disk = DiskInfo(path="/", total_gib=100.0, used_gib=80.0, free_gib=20.0, used_percent=80.0)
    low_disk = DiskInfo(path="/", total_gib=100.0, used_gib=97.0, free_gib=3.0, used_percent=97.0)

    # 1. Missing env var
    rep_no_env = run_training_preflight(
        cfg,
        cli_authorized=True,
        check_cuda=False,
        settings=Settings(authorize_training=False),
        power_status=PowerStatus(on_ac_power=True),
        disk_info=ok_disk,
    )
    assert rep_no_env.passed is False
    assert any("RIPOT_AUTHORIZE_TRAINING" in err for err in rep_no_env.errors)

    # 2. Missing CLI flag
    rep_no_cli = run_training_preflight(
        cfg,
        cli_authorized=False,
        check_cuda=False,
        settings=Settings(authorize_training=True),
        power_status=PowerStatus(on_ac_power=True),
        disk_info=ok_disk,
    )
    assert rep_no_cli.passed is False
    assert any("--authorize-training" in err for err in rep_no_cli.errors)

    # 3. On battery (False)
    rep_battery = run_training_preflight(
        cfg,
        cli_authorized=True,
        check_cuda=False,
        settings=Settings(authorize_training=True),
        power_status=PowerStatus(on_ac_power=False),
        disk_info=ok_disk,
    )
    assert rep_battery.passed is False
    assert any("battery" in err for err in rep_battery.errors)

    # 4. Unknown AC power (None) fails closed
    rep_unknown = run_training_preflight(
        cfg,
        cli_authorized=True,
        check_cuda=False,
        settings=Settings(authorize_training=True),
        power_status=PowerStatus(on_ac_power=None),
        disk_info=ok_disk,
    )
    assert rep_unknown.passed is False
    assert any("on_ac_power=None" in err for err in rep_unknown.errors)

    # 5. Low disk
    rep_low_disk = run_training_preflight(
        cfg,
        cli_authorized=True,
        check_cuda=False,
        settings=Settings(authorize_training=True),
        power_status=PowerStatus(on_ac_power=True),
        disk_info=low_disk,
    )
    assert rep_low_disk.passed is False
    assert any("disk" in err.lower() for err in rep_low_disk.errors)

    # 6. Passing without CUDA check
    rep_ok_no_cuda = run_training_preflight(
        cfg,
        cli_authorized=True,
        check_cuda=False,
        settings=Settings(authorize_training=True),
        power_status=PowerStatus(on_ac_power=True),
        disk_info=ok_disk,
    )
    assert rep_ok_no_cuda.passed is True

    # 7. Mocked torch CUDA with sufficient VRAM passes, insufficient fails
    fake_torch_ok = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _idx: SimpleNamespace(
                name="NVIDIA GeForce RTX 5060 Laptop GPU",
                total_memory=int(7.96 * (1024**3)),
            ),
        )
    )
    monkeypatch.setattr("training.preflight._import_torch", lambda: fake_torch_ok)
    rep_cuda_ok = run_training_preflight(
        cfg,
        cli_authorized=True,
        check_cuda=True,
        settings=Settings(authorize_training=True),
        power_status=PowerStatus(on_ac_power=True),
        disk_info=ok_disk,
    )
    assert rep_cuda_ok.passed is True
    assert rep_cuda_ok.cuda_available is True
    assert rep_cuda_ok.gpu_name == "NVIDIA GeForce RTX 5060 Laptop GPU"

    fake_torch_small = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda _idx: SimpleNamespace(
                name="Small GPU",
                total_memory=int(4.0 * (1024**3)),
            ),
        )
    )
    monkeypatch.setattr("training.preflight._import_torch", lambda: fake_torch_small)
    rep_cuda_small = run_training_preflight(
        cfg,
        cli_authorized=True,
        check_cuda=True,
        settings=Settings(authorize_training=True),
        power_status=PowerStatus(on_ac_power=True),
        disk_info=ok_disk,
    )
    assert rep_cuda_small.passed is False
    assert any("VRAM" in err for err in rep_cuda_small.errors)


def test_train_cli_refuses_without_guards_and_runs_dry_run_on_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI refuses real training without guards and validates cleanly under --dry-run."""
    monkeypatch.delenv("RIPOT_AUTHORIZE_TRAINING", raising=False)
    config_path = Path("training/configs/qwen3_5_2b_bf16_lora.yaml")

    with pytest.raises(TrainingGuardError, match="preflight guardrails"):
        main(["--config", str(config_path)])

    # --dry-run succeeds on CPU without GPU or authorization even before dataset exists.
    abs_config = REPO_ROOT / "training/configs/qwen3_5_2b_bf16_lora.yaml"
    monkeypatch.chdir(tmp_path)
    exit_code = main(["--config", str(abs_config), "--dry-run"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "dry_run"
    assert payload["status"] == "ok"
    assert payload["model_id"] == "Qwen/Qwen3.5-2B"
    assert payload["dataset_loaded"] is False

    # --dry-run with a real JSONL dataset prepares leakage-free train/val SFT records.
    ds_path = tmp_path / "human_verified.jsonl"
    save_samples_jsonl([_sample(i) for i in range(5)], ds_path)
    exit_code_ds = main(["--config", str(abs_config), "--dataset", str(ds_path), "--dry-run"])
    assert exit_code_ds == 0
    payload_ds = json.loads(capsys.readouterr().out)
    assert payload_ds["dataset_loaded"] is True
    assert payload_ds["leakage_verified"] is True
    assert payload_ds["train_examples"] >= 1
    assert payload_ds["excluded_counts"]["test_split"] >= 1

    # Confirm torch was never imported during dry-run.
    assert "torch" not in sys.modules


def test_checkpoint_dir_and_experiment_metadata_writer(tmp_path: Path) -> None:
    """prepare_checkpoint_dir and write_experiment_metadata record reproducible metadata."""
    cfg = load_training_config(Path("training/configs/qwen3_5_2b_bf16_lora.yaml"))
    ds_path = tmp_path / "verified.jsonl"
    save_samples_jsonl([_sample(0), _sample(1)], ds_path)

    ckpt_dir = prepare_checkpoint_dir(tmp_path / "checkpoints" / cfg.experiment_name)
    assert ckpt_dir.is_dir()
    assert (ckpt_dir / "adapter").is_dir()

    meta_path = write_experiment_metadata(
        cfg,
        output_dir=ckpt_dir,
        dataset_path=ds_path,
        dataset_counts={"train_examples": 1, "val_examples": 1},
        excluded_counts={"test_split": 0},
    )
    assert meta_path.is_file()
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["experiment_name"] == "qwen3_5_2b_bf16_lora_v1"
    assert metadata["model_id"] == "Qwen/Qwen3.5-2B"
    assert metadata["seed"] == 42
    assert len(metadata["config_sha256"]) == 64
    assert metadata["dataset"]["exists"] is True
    assert len(metadata["dataset"]["sha256"]) == 64
    assert metadata["dataset"]["counts"] == {"train_examples": 1, "val_examples": 1}
    assert "python_version" in metadata["environment"]


def test_train_script_subprocess_refusal_and_dry_run() -> None:
    """Invoking `python training/train.py` directly refuses by default and passes --dry-run."""
    repo_root = REPO_ROOT
    config_rel = "training/configs/qwen3_5_2b_bf16_lora.yaml"

    refused = subprocess.run(
        [sys.executable, "training/train.py", "--config", config_rel],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 1
    assert "Training refused" in refused.stderr

    dry_run = subprocess.run(
        [sys.executable, "training/train.py", "--config", config_rel, "--dry-run"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_run.returncode == 0
    summary = json.loads(dry_run.stdout)
    assert summary["mode"] == "dry_run"
    assert summary["model_id"] == "Qwen/Qwen3.5-2B"
