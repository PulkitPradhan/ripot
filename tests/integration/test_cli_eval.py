"""Integration tests for `ripot eval` CLI command and benchmark runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evaluation.benchmark import WEAK_LABEL_WARNING_BANNER
from ripot.cli.main import app
from ripot.datasets.schema import (
    AnnotationProvenance,
    ClassificationLabel,
    CompletenessIndicators,
    ContributionPolicy,
    DatasetSample,
    DatasetTarget,
    EvidenceItem,
    PullRequestRef,
)
from ripot.datasets.store import save_samples_jsonl

runner = CliRunner()


def _make_eval_sample(
    repo_family: str,
    idx: int,
    *,
    observed_at: str,
    status: ClassificationLabel | None,
    recommend: bool | None,
    review_status: str = "human_verified",
    issue_state: str = "open",
    state_reason: str | None = None,
    merged_pr: bool = False,
) -> DatasetSample:
    repo_full_name = f"{repo_family}/repo"
    prs: list[PullRequestRef] = []
    ev = [
        EvidenceItem(
            id="repo_metadata",
            kind="repo_metadata",
            source_ref=f"https://api.github.com/repos/{repo_full_name}",
            created_at="2026-01-01T00:00:00Z",
            text=f"repo={repo_full_name} | issue=#{idx} | state={issue_state}",
        ),
        EvidenceItem(
            id="issue_body",
            kind="issue_body",
            source_ref=f"https://github.com/{repo_full_name}/issues/{idx}",
            created_at="2026-01-01T00:00:00Z",
            text=(
                "Fixed in merged commit."
                if merged_pr
                else "Clear bug reproduction steps with minimal failing test case."
            ),
        ),
    ]
    if merged_pr:
        prs.append(
            PullRequestRef(
                number=100 + idx,
                repo_full_name=repo_full_name,
                title="Merged fix PR",
                state="closed",
                merged=True,
                created_at="2026-01-02T00:00:00Z",
                merged_at="2026-01-03T00:00:00Z",
                html_url=f"https://github.com/{repo_full_name}/pull/{100 + idx}",
            )
        )
        ev.append(
            EvidenceItem(
                id=f"pr_{100 + idx}",
                kind="pull_request",
                source_ref=f"https://github.com/{repo_full_name}/pull/{100 + idx}",
                created_at="2026-01-02T00:00:00Z",
                text=f"PR #{100 + idx}: Merged fix PR",
                metadata={"pr_number": 100 + idx, "repo_full_name": repo_full_name},
            )
        )

    return DatasetSample(
        sample_id=f"{repo_full_name}#{idx}",
        repo_full_name=repo_full_name,
        repo_family=repo_family,
        issue_number=idx,
        issue_id=9000 + idx,
        issue_title=f"Sample issue {idx}",
        issue_body=(
            "Fixed in merged commit."
            if merged_pr
            else "Clear bug reproduction steps with minimal failing test case."
        ),
        issue_state=issue_state,
        state_reason=state_reason,
        author_login="alice",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-03T00:00:00Z",
        observed_at=observed_at,
        temporal_provenance="point_in_time",
        html_url=f"https://github.com/{repo_full_name}/issues/{idx}",
        evidence=ev,
        related_prs=prs,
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
            status=status,
            recommend=recommend,
            evidence_ids=["repo_metadata"] if status is not None else [],
        ),
        provenance=AnnotationProvenance(
            review_status=review_status,  # type: ignore[arg-type]
            annotator="reviewer1" if review_status == "human_verified" else None,
            annotated_at="2026-01-06T00:00:00Z" if review_status == "human_verified" else None,
        ),
    )


def _build_multi_family_dataset(*, review_status: str = "human_verified") -> list[DatasetSample]:
    return [
        # Older families -> train
        _make_eval_sample(
            "fam1",
            1,
            observed_at="2026-01-04T00:00:00Z",
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            review_status=review_status,
        ),
        _make_eval_sample(
            "fam2",
            2,
            observed_at="2026-01-05T00:00:00Z",
            status=ClassificationLabel.ALREADY_FIXED,
            recommend=False,
            review_status=review_status,
            issue_state="closed",
            state_reason="completed",
            merged_pr=True,
        ),
        _make_eval_sample(
            "fam3",
            3,
            observed_at="2026-01-06T00:00:00Z",
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            review_status=review_status,
        ),
        _make_eval_sample(
            "fam4",
            4,
            observed_at="2026-01-07T00:00:00Z",
            status=ClassificationLabel.ALREADY_FIXED,
            recommend=False,
            review_status=review_status,
            issue_state="closed",
            state_reason="completed",
            merged_pr=True,
        ),
        # Newer family -> val
        _make_eval_sample(
            "fam5",
            5,
            observed_at="2026-01-10T00:00:00Z",
            status=ClassificationLabel.ACTIONABLE,
            recommend=True,
            review_status=review_status,
        ),
        # Newest family -> test
        _make_eval_sample(
            "fam6",
            6,
            observed_at="2026-01-15T00:00:00Z",
            status=ClassificationLabel.ALREADY_FIXED,
            recommend=False,
            review_status=review_status,
            issue_state="closed",
            state_reason="completed",
            merged_pr=True,
        ),
    ]


def test_cli_eval_rules_and_classical_ml_with_output_json(tmp_path: Path) -> None:
    """`ripot eval` runs rules & classical-ml baselines and writes valid BenchmarkReport JSON."""
    verified_path = tmp_path / "human_verified.jsonl"
    save_samples_jsonl(_build_multi_family_dataset(review_status="human_verified"), verified_path)

    rules_json = tmp_path / "reports" / "rules_val.json"
    res_rules = runner.invoke(
        app,
        [
            "eval",
            "--baseline",
            "rules",
            "--input",
            str(verified_path),
            "--split",
            "val",
            "--strict-verified",
            "--output-json",
            str(rules_json),
        ],
    )
    assert res_rules.exit_code == 0, res_rules.output
    assert rules_json.is_file()
    rules_payload = json.loads(rules_json.read_text(encoding="utf-8"))
    assert rules_payload["experiment_id"] == "E01_rules"
    assert rules_payload["ground_truth_kind"] == "human_verified"
    assert rules_payload["warning"] is None
    assert rules_payload["leakage_check"]["passed"] is True
    assert rules_payload["metrics"]["recommendation_precision"] == 1.0
    assert rules_payload["resources"]["peak_vram_mb"] is None

    ml_json = tmp_path / "reports" / "ml_test.json"
    res_ml = runner.invoke(
        app,
        [
            "eval",
            "--baseline",
            "classical-ml",
            "--input",
            str(verified_path),
            "--split",
            "test",
            "--output-json",
            str(ml_json),
        ],
    )
    assert res_ml.exit_code == 0, res_ml.output
    assert ml_json.is_file()
    ml_payload = json.loads(ml_json.read_text(encoding="utf-8"))
    assert ml_payload["experiment_id"] == "E02_classical_ml"
    assert ml_payload["split"] == "test"
    assert ml_payload["leakage_check"]["passed"] is True


def test_cli_eval_weak_label_warning_vs_strict_verified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Weak proxy benchmarks require explicit opt-in, including default-path selection."""
    weak_path = tmp_path / "data" / "processed" / "candidates.jsonl"
    save_samples_jsonl(_build_multi_family_dataset(review_status="weakly_labelled"), weak_path)
    monkeypatch.chdir(tmp_path)

    # Explicit --input weak file without --allow-weak-labels is refused.
    res_refused = runner.invoke(
        app,
        ["eval", "--baseline", "rules", "--input", str(weak_path)],
    )
    assert res_refused.exit_code != 0
    assert "allow-weak-labels" in res_refused.output

    # Explicit --input weak file with --allow-weak-labels succeeds with prominent banner.
    res_allowed = runner.invoke(
        app,
        ["eval", "--baseline", "rules", "--input", str(weak_path), "--allow-weak-labels"],
    )
    assert res_allowed.exit_code == 0, res_allowed.output
    assert WEAK_LABEL_WARNING_BANNER in res_allowed.output

    # Default path selection does not grant permission for a proxy benchmark.
    res_fallback = runner.invoke(app, ["eval", "--baseline", "rules"])
    assert res_fallback.exit_code != 0
    assert "allow-weak-labels" in res_fallback.output

    # ...unless --strict-verified is passed!
    res_strict = runner.invoke(app, ["eval", "--baseline", "rules", "--strict-verified"])
    assert res_strict.exit_code != 0
    assert "strict-verified" in res_strict.output


def test_cli_eval_refuses_gated_llm_experiment_and_unlabelled_data(tmp_path: Path) -> None:
    """Gated E05 LLM experiment and unlabelled samples exit non-zero."""
    res_gated = runner.invoke(
        app,
        ["eval", "--experiment", "E05_qwen35_2b_bf16_lora"],
    )
    assert res_gated.exit_code != 0
    assert "E05_qwen35_2b_bf16_lora" in res_gated.output
    assert "Phase 1" in res_gated.output

    unlabelled_path = tmp_path / "unlabelled.jsonl"
    save_samples_jsonl(
        [
            _make_eval_sample(
                "fam1",
                1,
                observed_at="2026-01-05T00:00:00Z",
                status=None,
                recommend=None,
                review_status="unlabelled",
            )
        ],
        unlabelled_path,
    )
    res_unlabelled = runner.invoke(
        app,
        ["eval", "--baseline", "rules", "--input", str(unlabelled_path), "--allow-weak-labels"],
    )
    assert res_unlabelled.exit_code != 0
    assert "unlabelled" in res_unlabelled.output.lower()


def test_benchmark_excludes_legacy_and_retrospective_rows() -> None:
    from evaluation.benchmark import run_benchmark

    sample = _make_eval_sample(
        repo_family="example",
        idx=1,
        observed_at="2026-01-15T00:00:00Z",
        status=ClassificationLabel.ACTIONABLE,
        recommend=True,
    )
    with pytest.raises(ValueError, match="NOT EVALUATED"):
        run_benchmark([sample.model_copy(update={"temporal_provenance": "unknown"})])
    with pytest.raises(ValueError, match="NOT EVALUATED"):
        run_benchmark([sample.model_copy(update={"temporal_provenance": "retrospective"})])
