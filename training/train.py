"""BF16 LoRA training entrypoint guarded by preflight, AC power, and dual authorization."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ripot.cli.doctor import PowerStatus, read_power_status  # noqa: E402
from ripot.config import Settings, get_settings  # noqa: E402
from ripot.datasets.store import load_samples_jsonl  # noqa: E402
from ripot.github.models import utc_now_iso  # noqa: E402
from training.config import TrainingConfig, load_training_config  # noqa: E402
from training.data import PreparedSFTDataset, prepare_sft_dataset  # noqa: E402
from training.preflight import run_training_preflight  # noqa: E402

_TRACKED_PACKAGES: tuple[str, ...] = (
    "pydantic",
    "pyyaml",
    "torch",
    "transformers",
    "peft",
    "trl",
    "accelerate",
    "datasets",
    "bitsandbytes",
)


class TrainingGuardError(RuntimeError):
    """Raised when training preconditions (authorization, AC power, disk, CUDA) are not met."""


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


def prepare_checkpoint_dir(output_dir: Path) -> Path:
    """Create and return the checkpoint output directory structure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "adapter").mkdir(parents=True, exist_ok=True)
    return output_dir


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _read_git_state() -> tuple[str | None, bool | None]:
    if shutil.which("git") is None:
        return None, None
    try:
        sha_res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        commit_sha = sha_res.stdout.strip() if sha_res.returncode == 0 else None
        status_res = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        dirty = bool(status_res.stdout.strip()) if status_res.returncode == 0 else None
        return (commit_sha or None), dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def _collect_package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def write_experiment_metadata(
    config: TrainingConfig,
    *,
    output_dir: Path,
    dataset_path: Path | None = None,
    dataset_counts: dict[str, int] | None = None,
    excluded_counts: dict[str, int] | None = None,
) -> Path:
    """Persist reproducible experiment metadata (git SHA, config hash, dataset hash, env)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_dataset = dataset_path or config.dataset_path

    git_sha, git_dirty = _read_git_state()
    config_payload = config.model_dump(mode="json")
    config_canonical = json.dumps(config_payload, sort_keys=True).encode("utf-8")

    dataset_info: dict[str, Any] = {
        "path": resolved_dataset.as_posix(),
        "exists": resolved_dataset.is_file(),
        "sha256": None,
        "size_bytes": None,
        "counts": dataset_counts or {},
        "excluded_counts": excluded_counts or {},
    }
    if resolved_dataset.is_file():
        ds_sha, ds_size = _sha256_file(resolved_dataset)
        dataset_info["sha256"] = ds_sha
        dataset_info["size_bytes"] = ds_size

    metadata = {
        "experiment_name": config.experiment_name,
        "created_at": utc_now_iso(),
        "git_commit_sha": git_sha,
        "git_dirty": git_dirty,
        "config_sha256": _sha256_bytes(config_canonical),
        "config": config_payload,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "seed": config.seed,
        "dataset": dataset_info,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": _collect_package_versions(),
        },
    }

    metadata_path = output_dir / "experiment_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata_path


def _run_bf16_lora_training(
    config: TrainingConfig,
    prepared: PreparedSFTDataset,
    checkpoint_dir: Path,
) -> None:
    """Execute BF16 LoRA SFT using lazy-imported ML libraries after preflight passes."""
    torch_mod = importlib.import_module("torch")
    transformers_mod = importlib.import_module("transformers")
    peft_mod = importlib.import_module("peft")
    trl_mod = importlib.import_module("trl")
    datasets_mod = importlib.import_module("datasets")

    torch_mod.manual_seed(config.seed)

    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
        config.model_id,
        revision=config.tokenizer_revision,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers_mod.AutoModelForCausalLM.from_pretrained(
        config.model_id,
        revision=config.model_revision,
        torch_dtype=torch_mod.bfloat16,
        trust_remote_code=False,
    )

    if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    lora_config = peft_mod.LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )

    train_records = [{"messages": ex.messages} for ex in prepared.train_examples]
    val_records = [{"messages": ex.messages} for ex in prepared.val_examples]
    train_ds = datasets_mod.Dataset.from_list(train_records)
    val_ds = datasets_mod.Dataset.from_list(val_records) if val_records else None

    sft_args = trl_mod.SFTConfig(
        output_dir=str(checkpoint_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        bf16=True,
        max_length=config.max_sequence_length,
        gradient_checkpointing=config.gradient_checkpointing,
        assistant_only_loss=config.assistant_only_loss,
        seed=config.seed,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if val_ds is not None else "no",
    )

    trainer = trl_mod.SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()
    adapter_dir = checkpoint_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))


def run_dry_run(config: TrainingConfig, *, explicit_dataset: Path | None = None) -> dict[str, Any]:
    """Validate config and prepare SFT records on CPU without touching GPU or optimizer."""
    dataset_loaded = False
    train_count = 0
    val_count = 0
    excluded_counts: dict[str, int] = {}
    leakage_passed = True

    if config.dataset_path.is_file():
        samples = load_samples_jsonl(config.dataset_path)
        prepared = prepare_sft_dataset(samples, config)
        dataset_loaded = True
        train_count = len(prepared.train_examples)
        val_count = len(prepared.val_examples)
        excluded_counts = prepared.excluded_counts
        leakage_passed = prepared.leakage_check.passed
    elif explicit_dataset is not None:
        msg = f"Specified dataset file not found: {explicit_dataset}"
        raise FileNotFoundError(msg)

    return {
        "mode": "dry_run",
        "status": "ok",
        "experiment_name": config.experiment_name,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "method": config.method,
        "dtype": config.dtype,
        "quantization_bits": config.quantization_bits,
        "assistant_only_loss": config.assistant_only_loss,
        "dataset_path": config.dataset_path.as_posix(),
        "dataset_loaded": dataset_loaded,
        "train_examples": train_count,
        "val_examples": val_count,
        "excluded_counts": excluded_counts,
        "leakage_verified": leakage_passed,
        "output_dir": config.output_dir.as_posix(),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``training/train.py``."""
    parser = argparse.ArgumentParser(
        description="BF16 LoRA training entrypoint for Qwen/Qwen3.5-2B (guarded).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML training configuration file.",
    )
    parser.add_argument(
        "--authorize-training",
        action="store_true",
        default=False,
        help="Explicit CLI authorization required alongside RIPOT_AUTHORIZE_TRAINING=true.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate config and prepare CPU SFT records without GPU or optimizer execution.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional JSONL dataset path overriding config.dataset_path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional checkpoint output directory overriding config.output_dir.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint enforcing training preflight guards and dry-run validation."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = load_training_config(args.config)
    updates: dict[str, Any] = {}
    if args.dataset is not None:
        updates["dataset_path"] = args.dataset
    if args.output_dir is not None:
        updates["output_dir"] = args.output_dir
    if updates:
        config = config.model_copy(update=updates)

    if args.dry_run:
        summary = run_dry_run(config, explicit_dataset=args.dataset)
        print(json.dumps(summary, indent=2))
        return 0

    report = run_training_preflight(
        config,
        cli_authorized=args.authorize_training,
        check_cuda=True,
    )
    if not report.passed:
        raise TrainingGuardError(
            "Training refused by preflight guardrails: " + "; ".join(report.errors)
        )

    if not config.dataset_path.is_file():
        msg = f"Training dataset file not found: {config.dataset_path}"
        raise FileNotFoundError(msg)

    samples = load_samples_jsonl(config.dataset_path)
    prepared = prepare_sft_dataset(samples, config)
    if not prepared.train_examples:
        msg = "No eligible training examples remain after provenance and split filtering."
        raise ValueError(msg)

    checkpoint_dir = prepare_checkpoint_dir(config.output_dir)
    write_experiment_metadata(
        config,
        output_dir=checkpoint_dir,
        dataset_path=config.dataset_path,
        dataset_counts={
            "train_examples": len(prepared.train_examples),
            "val_examples": len(prepared.val_examples),
        },
        excluded_counts=prepared.excluded_counts,
    )
    _run_bf16_lora_training(config, prepared, checkpoint_dir)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (TrainingGuardError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
