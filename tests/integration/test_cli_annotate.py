"""Integration tests for the interactive `ripot dataset annotate` CLI workflow."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ripot.cli import annotate as annotate_mod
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
from ripot.datasets.store import (
    load_samples_jsonl,
    save_samples_jsonl,
    validate_dataset_file,
)

runner = CliRunner()


def _make_sample(
    *,
    issue_number: int,
    title: str = "Fix parser edge case [bold red]markup[/bold red]",
    body: str = "Detailed reproduction steps. " * 30,
    review_status: str = "weakly_labelled",
    weak_status: ClassificationLabel | None = ClassificationLabel.ACTIONABLE,
    weak_recommend: bool | None = True,
    with_pr: bool = False,
) -> DatasetSample:
    evidence = [
        EvidenceItem(
            id="issue_body",
            kind="issue_body",
            source_ref=f"https://github.com/acme/demo/issues/{issue_number}",
            author="alice",
            created_at="2026-01-01T00:00:00Z",
            text=body,
        ),
        EvidenceItem(
            id=f"comment:{issue_number}01",
            kind="comment",
            source_ref=f"https://github.com/acme/demo/issues/{issue_number}#issuecomment-1",
            author="bob",
            created_at="2026-01-02T00:00:00Z",
            text="I am working on this fix right now.",
        ),
    ]
    related_prs = (
        [
            PullRequestRef(
                number=42,
                repo_full_name="acme/demo",
                title="WIP: fix parser",
                state="open",
                draft=True,
                merged=False,
                closing_issue_numbers=[issue_number],
                html_url="https://github.com/acme/demo/pull/42",
            )
        ]
        if with_pr
        else []
    )
    if with_pr:
        evidence.append(
            EvidenceItem(
                id="pr:42",
                kind="pull_request",
                source_ref="https://github.com/acme/demo/pull/42",
                author="bob",
                created_at="2026-01-03T00:00:00Z",
                text="WIP: fix parser",
            )
        )

    return DatasetSample(
        sample_id=f"acme/demo#{issue_number}",
        repo_full_name="acme/demo",
        repo_family="acme",
        issue_number=issue_number,
        issue_id=1000 + issue_number,
        issue_title=title,
        issue_body=body,
        issue_state="open",
        state_reason=None,
        author_login="alice",
        assignees=["bob"] if with_pr else [],
        labels=["bug", "good first issue"],
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-03T00:00:00Z",
        observed_at="2026-01-05T00:00:00Z",
        html_url=f"https://github.com/acme/demo/issues/{issue_number}",
        evidence=evidence,
        related_prs=related_prs,
        contribution_policy=ContributionPolicy(
            has_contributing_file=True,
            contributing_url="https://github.com/acme/demo/blob/main/CONTRIBUTING.md",
            summary="Run pytest before submitting PRs.",
            restrictions_detected=["CLA required"] if with_pr else [],
        ),
        completeness=CompletenessIndicators(
            has_body=True,
            comments_count=1,
            timeline_available=True,
            contributing_checked=True,
            pr_cross_refs_checked=True,
            missing_evidence=[],
            completeness_score=1.0,
        ),
        target=DatasetTarget(
            status=weak_status,
            secondary_conditions=[],
            recommend=weak_recommend,
            evidence_ids=["issue_body"] if weak_status is not None else [],
        ),
        provenance=AnnotationProvenance(
            review_status=review_status,  # type: ignore[arg-type]
            weak_label_rule_version="weak-v1.0.0" if review_status == "weakly_labelled" else None,
        ),
    )


def test_cli_dataset_annotate_help() -> None:
    """`ripot dataset annotate --help` documents all annotation options."""
    dataset_help = runner.invoke(app, ["dataset", "--help"])
    assert dataset_help.exit_code == 0
    assert "annotate" in dataset_help.stdout

    help_res = runner.invoke(app, ["dataset", "annotate", "--help"])
    assert help_res.exit_code == 0, help_res.output
    plain_help = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.stdout)
    for flag in (
        "--input",
        "--output",
        "--annotator",
        "--limit",
        "--include-annotated",
        "--only-uncertain",
        "--mark-disputed",
    ):
        assert flag in plain_help


def test_cli_annotate_end_to_end_resume_and_correction(tmp_path: Path) -> None:
    """Interactive annotation creates valid verified JSONL, preserves candidates, and resumes."""
    candidates_path = tmp_path / "candidates.jsonl"
    verified_path = tmp_path / "human_verified.jsonl"

    sample1 = _make_sample(issue_number=1, review_status="weakly_labelled")
    sample2 = _make_sample(
        issue_number=2,
        review_status="unlabelled",
        weak_status=None,
        weak_recommend=None,
        with_pr=True,
    )
    save_samples_jsonl([sample1, sample2], candidates_path)
    original_candidates_text = candidates_path.read_text(encoding="utf-8")

    # Scripted session:
    # Sample 1:
    #   - 'v 2' to inspect full evidence item 2
    #   - '1' (ACTIONABLE)
    #   - '' (no secondary conditions)
    #   - '' (accept smart default recommend=True for ACTIONABLE)
    #   - 'invalid_id' (rejected & re-prompted!), then '1,comment:101'
    #   - 'n' (not uncertain)
    #   - 'Clear reproduction and no active PR'
    # Sample 2:
    #   - 'CLAIMED'
    #   - '3' (EXISTING_FIX_PR)
    #   - 'n' (recommend=False)
    #   - '2,pr:42'
    #   - 'y' (uncertainty_flag=True)
    #   - 'Needs maintainer confirmation on draft PR'
    scripted_input = "\n".join(
        [
            "v 2",
            "1",
            "",
            "",
            "invalid_id",
            "1,comment:101",
            "n",
            "Clear reproduction and no active PR",
            "CLAIMED",
            "3",
            "n",
            "2,pr:42",
            "y",
            "Needs maintainer confirmation on draft PR",
            "",
        ]
    )

    res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "reviewer_one",
        ],
        input=scripted_input,
    )
    assert res.exit_code == 0, res.output
    assert "[WEAK LABEL SUGGESTION - UNVERIFIED]" in res.stdout
    assert "Unknown evidence ID" in res.stdout
    assert "Annotated (Session)" in res.stdout

    # Candidates file must remain untouched
    assert candidates_path.read_text(encoding="utf-8") == original_candidates_text
    reloaded_candidates = load_samples_jsonl(candidates_path)
    assert reloaded_candidates[0].provenance.review_status == "weakly_labelled"
    assert reloaded_candidates[1].provenance.review_status == "unlabelled"

    # Verified output passes dataset validation
    report = validate_dataset_file(verified_path)
    assert report.valid, report.errors
    assert report.total_rows == 2

    verified = load_samples_jsonl(verified_path)
    v1, v2 = verified[0], verified[1]

    assert v1.sample_id == "acme/demo#1"
    assert v1.target.status == ClassificationLabel.ACTIONABLE
    assert v1.target.secondary_conditions == []
    assert v1.target.recommend is True
    assert v1.target.evidence_ids == ["issue_body", "comment:101"]
    assert v1.provenance.review_status == "human_verified"
    assert v1.provenance.uncertainty_flag is False
    assert v1.provenance.annotator == "reviewer_one"
    assert v1.provenance.annotated_at is not None
    assert datetime.fromisoformat(v1.provenance.annotated_at).tzinfo is not None
    assert v1.provenance.notes == "Clear reproduction and no active PR"

    assert v2.sample_id == "acme/demo#2"
    assert v2.target.status == ClassificationLabel.CLAIMED
    assert v2.target.secondary_conditions == [ClassificationLabel.EXISTING_FIX_PR]
    assert v2.target.recommend is False
    assert v2.target.evidence_ids == ["comment:201", "pr:42"]
    assert v2.provenance.review_status == "human_verified"
    assert v2.provenance.uncertainty_flag is True
    assert v2.provenance.annotator == "reviewer_one"
    assert v2.provenance.notes == "Needs maintainer confirmation on draft PR"

    # Resume run: all samples are already annotated, so nothing is queued
    resume_res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "reviewer_one",
        ],
    )
    assert resume_res.exit_code == 0, resume_res.output
    assert "No candidate samples matched" in resume_res.stdout

    # `--only-uncertain` presents only sample 2 and allows correcting it in-place
    correct_input = "\n".join(
        [
            "EXISTING_FIX_PR",
            "",
            "n",
            "pr:42",
            "n",
            "Confirmed active PR #42",
            "",
        ]
    )
    uncertain_res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "reviewer_two",
            "--only-uncertain",
        ],
        input=correct_input,
    )
    assert uncertain_res.exit_code == 0, uncertain_res.output
    assert "[EXISTING ANNOTATION - EDITING]" in uncertain_res.stdout
    assert "acme/demo#1" not in uncertain_res.stdout.split("Sample 1/1")[1].split("summary")[0]

    updated_verified = load_samples_jsonl(verified_path)
    assert len(updated_verified) == 2
    assert updated_verified[1].target.status == ClassificationLabel.EXISTING_FIX_PR
    assert updated_verified[1].target.evidence_ids == ["pr:42"]
    assert updated_verified[1].provenance.uncertainty_flag is False
    assert updated_verified[1].provenance.annotator == "reviewer_two"
    assert updated_verified[1].provenance.notes == "Confirmed active PR #42"

    # `--include-annotated` presents existing verified samples for correction or skipping
    include_res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "reviewer_two",
            "--include-annotated",
            "--limit",
            "1",
        ],
        input="s\n",
    )
    assert include_res.exit_code == 0, include_res.output
    assert "[EXISTING ANNOTATION - EDITING]" in include_res.stdout
    assert "Skipped acme/demo#1" in include_res.stdout


def test_cli_annotate_atomic_save_on_quit_and_disputed_mode(tmp_path: Path) -> None:
    """Quitting persists sample 1 atomically, and `d`/`--mark-disputed` sets `disputed`."""
    candidates_path = tmp_path / "candidates.jsonl"
    verified_path = tmp_path / "human_verified.jsonl"

    sample1 = _make_sample(issue_number=10, review_status="unlabelled", weak_status=None)
    sample2 = _make_sample(issue_number=11, review_status="unlabelled", weak_status=None)
    sample3 = _make_sample(issue_number=12, review_status="unlabelled", weak_status=None)
    save_samples_jsonl([sample1, sample2, sample3], candidates_path)

    # Annotate sample 10 as disputed (`d`), then quit (`q`) on sample 11
    first_session = "\n".join(
        [
            "6",  # NEEDS_INVESTIGATION
            "",
            "",  # smart default False
            "1",
            "d",
            "Ambiguous reproduction",
            "q",
        ]
    )
    res1 = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "triage_lead",
        ],
        input=first_session,
    )
    assert res1.exit_code == 0, res1.output
    assert "Saving & quitting session" in res1.stdout

    saved_after_quit = load_samples_jsonl(verified_path)
    assert len(saved_after_quit) == 1
    assert saved_after_quit[0].sample_id == "acme/demo#10"
    assert saved_after_quit[0].provenance.review_status == "disputed"
    assert saved_after_quit[0].provenance.uncertainty_flag is True

    # Resume with `--limit 1` and `--mark-disputed`: only sample 11 is presented
    second_session = "\n".join(
        [
            "1",
            "",
            "y",
            "issue_body",
            "y",
            "Disputed via CLI flag",
            "",
        ]
    )
    res2 = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "triage_lead",
            "--limit",
            "1",
            "--mark-disputed",
        ],
        input=second_session,
    )
    assert res2.exit_code == 0, res2.output

    saved_after_resume = load_samples_jsonl(verified_path)
    assert [s.sample_id for s in saved_after_resume] == ["acme/demo#10", "acme/demo#11"]
    assert saved_after_resume[1].provenance.review_status == "disputed"
    assert saved_after_resume[1].provenance.uncertainty_flag is True


def test_cli_annotate_validation_errors(tmp_path: Path) -> None:
    """Invalid CLI arguments fail cleanly with non-zero exit codes."""
    candidates_path = tmp_path / "candidates.jsonl"
    save_samples_jsonl([_make_sample(issue_number=1)], candidates_path)

    missing_res = runner.invoke(
        app,
        ["dataset", "annotate", "--input", str(tmp_path / "missing.jsonl")],
    )
    assert missing_res.exit_code == 2

    same_file_res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(candidates_path),
        ],
    )
    assert same_file_res.exit_code == 2

    empty_annotator_res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(tmp_path / "out.jsonl"),
            "--annotator",
            "   ",
        ],
    )
    assert empty_annotator_res.exit_code == 2


def test_cli_annotate_reprompts_on_invalid_inputs_and_views_body(tmp_path: Path) -> None:
    """Invalid primary/secondary/evidence/uncertainty inputs re-prompt gracefully."""
    candidates_path = tmp_path / "candidates.jsonl"
    verified_path = tmp_path / "human_verified.jsonl"
    save_samples_jsonl([_make_sample(issue_number=7)], candidates_path)

    scripted = (
        "\n".join(
            [
                "b",  # view full body
                "v",  # interactive view prompt
                "policy",  # view policy summary
                "v unknown_ref",  # unknown ref warning
                "99",  # invalid primary -> re-prompt
                "1",  # ACTIONABLE
                "BAD_LABEL",  # invalid secondary -> re-prompt
                "2,4",  # CLAIMED, ALREADY_FIXED
                "y",
                "99",  # out-of-range evidence index -> re-prompt
                "1",  # issue_body
                "maybe",  # invalid uncertainty -> re-prompt
                "n",
                "",
            ]
        )
        + "\n"
    )

    res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "qa_user",
        ],
        input=scripted,
    )
    assert res.exit_code == 0, res.output
    assert "Full Issue Body" in res.stdout
    assert "Full Contribution Policy Summary" in res.stdout
    assert "Unknown evidence/item reference" in res.stdout
    assert "Invalid selection" in res.stdout
    assert "Invalid secondary condition" in res.stdout
    assert "out of range" in res.stdout

    saved = load_samples_jsonl(verified_path)
    assert len(saved) == 1
    assert saved[0].target.status == ClassificationLabel.ACTIONABLE
    assert saved[0].target.secondary_conditions == [
        ClassificationLabel.CLAIMED,
        ClassificationLabel.ALREADY_FIXED,
    ]
    assert saved[0].target.evidence_ids == ["issue_body"]


def test_cli_annotate_interrupt_preserves_saved_and_defaults_annotator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aborted session preserves previously saved samples and falls back to `local-annotator`."""
    monkeypatch.delenv("USER", raising=False)
    candidates_path = tmp_path / "candidates.jsonl"
    verified_path = tmp_path / "human_verified.jsonl"
    save_samples_jsonl(
        [_make_sample(issue_number=21), _make_sample(issue_number=22)],
        candidates_path,
    )

    # Complete sample 21, then hit EOF mid-prompt on sample 22
    partial_input = "\n".join(
        [
            "1",
            "",
            "y",
            "1",
            "n",
            "Saved before interrupt",
            "",  # EOF occurs on sample 22 primary prompt
        ]
    )
    res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
        ],
        input=partial_input,
    )
    assert res.exit_code == 1
    assert "Previously saved annotations remain intact" in res.output

    saved = load_samples_jsonl(verified_path)
    assert len(saved) == 1
    assert saved[0].sample_id == "acme/demo#21"
    assert saved[0].provenance.annotator == "local-annotator"


def test_cli_annotate_rejects_symlink_same_file_and_directory_output(tmp_path: Path) -> None:
    """Symlinked `--output` pointing to `--input` and directory `--output` fail cleanly."""
    candidates_path = tmp_path / "candidates.jsonl"
    save_samples_jsonl([_make_sample(issue_number=1)], candidates_path)

    symlink_out = tmp_path / "alias.jsonl"
    symlink_out.symlink_to(candidates_path)
    symlink_res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(symlink_out),
        ],
    )
    assert symlink_res.exit_code == 2
    assert "separate file" in symlink_res.output

    out_dir = tmp_path / "output_dir"
    out_dir.mkdir()
    dir_res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(out_dir),
        ],
    )
    assert dir_res.exit_code == 1
    assert "points to a directory" in dir_res.output


def test_cli_annotate_escapes_markup_strips_ansi_and_handles_unicode_digits(
    tmp_path: Path,
) -> None:
    """Literal Rich markup is preserved, ANSI/C1 escapes stripped, and Unicode digits rejected."""
    candidates_path = tmp_path / "candidates.jsonl"
    verified_path = tmp_path / "human_verified.jsonl"

    base = _make_sample(
        issue_number=30,
        title="Title [bold red]markup[/bold red]",
        body="Body [green]markup[/green] text",
    )
    raw = json.loads(base.model_dump_json())
    # Inject ANSI ESC (\x1b) and C1 CSI (\x9b) + markup into schema fields
    raw["sample_id"] = "acme/demo#30\x1b[31m"
    raw["labels"] = ["bug\x9b2J", "[bold red]fake-tag[/bold red]"]
    raw["evidence"][0]["id"] = "ev\x1b[33m_body"
    raw["target"]["evidence_ids"] = ["ev\x1b[33m_body"]
    candidates_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")

    scripted = (
        "\n".join(
            [
                "[bold red]markup[/bold red]",  # invalid primary with Rich markup
                "²",  # Unicode digit -> rejected without ValueError
                "v ²",  # Unicode digit in view -> rejected gracefully
                "1",  # ACTIONABLE
                "²",  # Unicode digit in secondary -> rejected cleanly
                "",  # no secondary
                "y",
                "²",  # Unicode digit in evidence -> rejected cleanly
                "1",  # valid index 1
                "n",
                "",
            ]
        )
        + "\n"
    )

    res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "sec_reviewer",
        ],
        input=scripted,
    )
    assert res.exit_code == 0, res.output
    assert "[bold red]markup[/bold red]" in res.stdout
    assert "[bold red]fake-tag[/bold red]" in res.stdout
    assert "\x1b" not in res.output
    assert "\x9b" not in res.output
    assert "Invalid selection '[bold red]markup[/bold red]'" in res.stdout
    assert "Invalid selection '²'" in res.stdout
    assert "Unknown evidence/item reference: ²" in res.stdout
    assert "Invalid secondary condition '²'" in res.stdout
    assert "Unknown evidence ID '²'" in res.stdout


def test_cli_annotate_handles_empty_evidence_gracefully(tmp_path: Path) -> None:
    """Samples with empty `evidence=[]` render cleanly and reject non-empty evidence tokens."""
    candidates_path = tmp_path / "candidates.jsonl"
    verified_path = tmp_path / "human_verified.jsonl"

    sample = _make_sample(issue_number=40, review_status="unlabelled", weak_status=None).model_copy(
        update={"evidence": []}
    )
    save_samples_jsonl([sample], candidates_path)

    scripted = (
        "\n".join(
            [
                "1",
                "",
                "y",
                "1",  # rejected cleanly (no 1..0 message)
                "",  # empty Enter accepted
                "n",
                "",
            ]
        )
        + "\n"
    )
    res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "reviewer_empty",
        ],
        input=scripted,
    )
    assert res.exit_code == 0, res.output
    normalized_stdout = " ".join(res.stdout.split())
    assert "No evidence items attached" in normalized_stdout
    assert "none available" in normalized_stdout
    assert "no evidence items available; press Enter for none" in normalized_stdout
    assert "1..0" not in normalized_stdout

    saved = load_samples_jsonl(verified_path)
    assert len(saved) == 1
    assert saved[0].target.evidence_ids == []


def test_save_samples_atomic_cleans_temp_and_preserves_state_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed atomic save cleans temp files and does not mutate `verified_by_id` or output."""
    candidates_path = tmp_path / "candidates.jsonl"
    verified_path = tmp_path / "human_verified.jsonl"
    sample1 = _make_sample(issue_number=50)
    sample2 = _make_sample(issue_number=51)
    save_samples_jsonl([sample1], verified_path)
    save_samples_jsonl([sample2], candidates_path)
    original_verified_text = verified_path.read_text(encoding="utf-8")

    # Direct `_save_samples_atomic` failure cleans up temp file
    def _failing_replace(src: Path | str, dst: Path | str) -> None:
        raise OSError("simulated disk error")

    monkeypatch.setattr(os, "replace", _failing_replace)

    with pytest.raises(OSError, match="simulated disk error"):
        annotate_mod._save_samples_atomic([sample1, sample2], verified_path)

    assert list(tmp_path.glob(".*.tmp")) == []
    assert verified_path.read_text(encoding="utf-8") == original_verified_text

    # CLI run where save fails must not report `Saved` or count sample in summary
    scripted = "\n".join(["1", "", "y", "1", "n", "note"]) + "\n"
    res = runner.invoke(
        app,
        [
            "dataset",
            "annotate",
            "--input",
            str(candidates_path),
            "--output",
            str(verified_path),
            "--annotator",
            "reviewer_fail",
        ],
        input=scripted,
    )
    assert res.exit_code == 1
    assert list(tmp_path.glob(".*.tmp")) == []
    assert verified_path.read_text(encoding="utf-8") == original_verified_text
    assert len(load_samples_jsonl(verified_path)) == 1
