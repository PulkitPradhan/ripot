"""Integration tests for `ripot dataset ...` CLI subcommands."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import httpx
import respx
from typer.testing import CliRunner

from ripot.cli.main import app
from ripot.datasets.schema import (
    AnnotationProvenance,
    ClassificationLabel,
    DatasetSample,
    DatasetTarget,
)
from ripot.datasets.store import load_samples_jsonl, save_samples_jsonl
from ripot.github.models import IssueRecord, RepositoryRecord
from ripot.storage.sqlite import SQLiteStore

runner = CliRunner()


def _create_sample_db(db_path: Path) -> None:
    with SQLiteStore(db_path) as store:
        store.upsert_repository(
            RepositoryRecord(
                full_name="acme/demo",
                owner="acme",
                name="demo",
                contributing_text="Please run pytest before opening a PR.",
                contributing_url="https://github.com/acme/demo/blob/main/CONTRIBUTING.md",
                source_url="https://api.github.com/repos/acme/demo",
                observed_at="2026-01-05T00:00:00Z",
                raw_json='{"archived": false}',
                fetched_at="2026-01-05T00:00:00Z",
            )
        )
        store.upsert_issue(
            IssueRecord(
                repo_full_name="acme/demo",
                issue_number=1,
                issue_id=101,
                title="Add CLI export flag",
                body="Support exporting filtered samples cleanly in JSONL format.",
                state="open",
                author_login="alice",
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-02T00:00:00Z",
                html_url="https://github.com/acme/demo/issues/1",
                source_url="https://api.github.com/repos/acme/demo/issues",
                observed_at="2026-01-05T00:00:00Z",
                timeline_status="ok",
                raw_json='{"number": 1}',
                fetched_at="2026-01-05T00:00:00Z",
            )
        )
        store.upsert_issue(
            IssueRecord(
                repo_full_name="acme/demo",
                issue_number=2,
                issue_id=102,
                title="Closed duplicate issue",
                body="Duplicate of #1 with full reproduction details.",
                state="closed",
                state_reason="duplicate",
                author_login="bob",
                created_at="2026-01-01T00:00:00Z",
                updated_at="2026-01-02T00:00:00Z",
                html_url="https://github.com/acme/demo/issues/2",
                source_url="https://api.github.com/repos/acme/demo/issues",
                observed_at="2026-01-05T00:00:00Z",
                timeline_status="ok",
                raw_json='{"number": 2}',
                fetched_at="2026-01-05T00:00:00Z",
            )
        )


def test_cli_dataset_help() -> None:
    """`ripot dataset --help` lists all expected subcommands."""
    result = runner.invoke(app, ["dataset", "--help"])
    assert result.exit_code == 0
    for cmd in ("build", "stats", "validate", "export", "fetch-gharchive"):
        assert cmd in result.stdout


def test_cli_dataset_build_stats_validate_and_export(tmp_path: Path) -> None:
    """End-to-end CLI flow: build -> stats -> validate -> export (JSONL & manifest)."""
    db_path = tmp_path / "demo.sqlite3"
    _create_sample_db(db_path)

    built_path = tmp_path / "processed" / "dataset.jsonl"
    manifest_path = tmp_path / "manifests" / "dataset.manifest.json"

    build_res = runner.invoke(
        app,
        [
            "dataset",
            "build",
            "--db",
            str(db_path),
            "--output",
            str(built_path),
            "--weak-label",
            "--manifest",
            str(manifest_path),
        ],
    )
    assert build_res.exit_code == 0, build_res.output
    assert built_path.is_file()
    assert manifest_path.is_file()

    stats_res = runner.invoke(app, ["dataset", "stats", "--input", str(built_path), "--json"])
    assert stats_res.exit_code == 0, stats_res.output
    stats_payload = json.loads(stats_res.stdout)
    assert stats_payload["total_samples"] == 2
    assert stats_payload["weak_vs_verified"]["weakly_labelled"] == 2

    val_res = runner.invoke(app, ["dataset", "validate", "--input", str(built_path)])
    assert val_res.exit_code == 0, val_res.output
    assert "VALID" in val_res.stdout

    # Create a mixed dataset with one human_verified sample to test `--verified-only` export
    samples = load_samples_jsonl(built_path)
    verified_sample = samples[0].model_copy(
        update={
            "target": DatasetTarget(
                status=ClassificationLabel.ACTIONABLE,
                recommend=True,
                evidence_ids=["issue_body"],
            ),
            "provenance": AnnotationProvenance(
                review_status="human_verified",
                annotator="maintainer1",
                annotated_at="2026-01-06T00:00:00Z",
            ),
        }
    )
    mixed_path = tmp_path / "processed" / "mixed.jsonl"
    save_samples_jsonl([verified_sample, samples[1]], mixed_path)

    verified_out = tmp_path / "processed" / "verified.jsonl"
    export_res = runner.invoke(
        app,
        [
            "dataset",
            "export",
            "--input",
            str(mixed_path),
            "--output",
            str(verified_out),
            "--verified-only",
            "--status",
            "ACTIONABLE",
            "--format",
            "jsonl",
        ],
    )
    assert export_res.exit_code == 0, export_res.output
    exported = load_samples_jsonl(verified_out)
    assert len(exported) == 1
    assert exported[0].sample_id == "acme/demo#1"

    export_manifest = tmp_path / "manifests" / "verified.manifest.json"
    manifest_res = runner.invoke(
        app,
        [
            "dataset",
            "export",
            "--input",
            str(verified_out),
            "--output",
            str(export_manifest),
            "--format",
            "manifest",
        ],
    )
    assert manifest_res.exit_code == 0, manifest_res.output
    manifest_data = json.loads(export_manifest.read_text(encoding="utf-8"))
    assert manifest_data["total_samples"] == 1


def test_cli_dataset_validate_rejects_invalid_jsonl(tmp_path: Path) -> None:
    """`ripot dataset validate` exits non-zero on duplicate IDs or invalid invariants."""
    db_path = tmp_path / "demo.sqlite3"
    _create_sample_db(db_path)

    valid_path = tmp_path / "valid.jsonl"
    build_res = runner.invoke(
        app,
        ["dataset", "build", "--db", str(db_path), "--output", str(valid_path)],
    )
    assert build_res.exit_code == 0

    lines = valid_path.read_text(encoding="utf-8").splitlines()
    first_dict = json.loads(lines[0])

    # Case 1: duplicate sample_id
    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text(lines[0] + "\n" + lines[0] + "\n", encoding="utf-8")
    dup_res = runner.invoke(app, ["dataset", "validate", "--input", str(dup_path)])
    assert dup_res.exit_code == 1
    assert "Duplicate sample_id" in dup_res.output

    # Case 2: human_verified without annotator
    bad_prov = dict(first_dict)
    bad_prov["target"] = {
        "status": "ACTIONABLE",
        "secondary_conditions": [],
        "recommend": True,
        "evidence_ids": ["issue_body"],
    }
    bad_prov["provenance"] = {
        "review_status": "human_verified",
        "annotator": None,
        "annotated_at": None,
        "uncertainty_flag": False,
        "notes": None,
        "weak_label_rule_version": None,
    }
    bad_prov_path = tmp_path / "bad_prov.jsonl"
    bad_prov_path.write_text(json.dumps(bad_prov) + "\n", encoding="utf-8")
    bad_prov_res = runner.invoke(app, ["dataset", "validate", "--input", str(bad_prov_path)])
    assert bad_prov_res.exit_code == 1

    # Case 3: invalid evidence_ids
    bad_ev = dict(first_dict)
    bad_ev["target"] = {
        "status": "ACTIONABLE",
        "secondary_conditions": [],
        "recommend": True,
        "evidence_ids": ["missing_ev_id"],
    }
    bad_ev_path = tmp_path / "bad_ev.jsonl"
    bad_ev_path.write_text(json.dumps(bad_ev) + "\n", encoding="utf-8")
    bad_ev_res = runner.invoke(app, ["dataset", "validate", "--input", str(bad_ev_path)])
    assert bad_ev_res.exit_code == 1


def test_cli_dataset_fetch_gharchive(tmp_path: Path) -> None:
    """`ripot dataset fetch-gharchive` streams mocked gzipped NDJSON and caps at `--limit`."""
    raw_lines = [
        json.dumps(
            {
                "id": "10",
                "type": "IssuesEvent",
                "repo": {"name": "acme/demo"},
                "actor": {"login": "alice"},
                "created_at": "2026-01-01T09:00:00Z",
                "payload": {"action": "opened", "issue": {"number": 1, "title": "One"}},
            }
        ),
        json.dumps(
            {
                "id": "11",
                "type": "PullRequestEvent",
                "repo": {"name": "acme/demo"},
                "actor": {"login": "bob"},
                "created_at": "2026-01-01T09:01:00Z",
                "payload": {"action": "opened", "number": 2, "pull_request": {"number": 2}},
            }
        ),
    ]
    gz_bytes = gzip.compress(("\n".join(raw_lines) + "\n").encode("utf-8"))
    out_path = tmp_path / "gharchive.jsonl"

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://data.gharchive.org/2026-01-01-9.json.gz").mock(
            return_value=httpx.Response(200, content=gz_bytes)
        )
        res = runner.invoke(
            app,
            [
                "dataset",
                "fetch-gharchive",
                "--hour",
                "2026-01-01-9",
                "--output",
                str(out_path),
                "--limit",
                "1",
            ],
        )

    assert res.exit_code == 0, res.output
    saved_lines = [
        line for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(saved_lines) == 1
    assert json.loads(saved_lines[0])["event_id"] == "10"

    # Keep DatasetSample import referenced cleanly in test module
    assert DatasetSample.__name__ == "DatasetSample"


def test_cli_dataset_fetch_gharchive_handles_corrupt_gzip_cleanly(tmp_path: Path) -> None:
    """`ripot dataset fetch-gharchive` exits with code 1 and no partial file on corrupt gzip."""
    out_path = tmp_path / "corrupt.jsonl"
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get("https://data.gharchive.org/2026-01-01-9.json.gz").mock(
            return_value=httpx.Response(200, content=b"not-gzip-data")
        )
        res = runner.invoke(
            app,
            [
                "dataset",
                "fetch-gharchive",
                "--hour",
                "2026-01-01-9",
                "--output",
                str(out_path),
                "--limit",
                "10",
            ],
        )

    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)
    assert "GH Archive fetch failed" in res.output
    assert "Traceback" not in res.output
    assert not out_path.exists()


def test_cli_dataset_export_rejects_filtered_manifest(tmp_path: Path) -> None:
    """`ripot dataset export --format manifest` rejects `--verified-only` or `--status`."""
    db_path = tmp_path / "demo.sqlite3"
    _create_sample_db(db_path)

    built_path = tmp_path / "dataset.jsonl"
    build_res = runner.invoke(
        app,
        ["dataset", "build", "--db", str(db_path), "--output", str(built_path)],
    )
    assert build_res.exit_code == 0

    manifest_out = tmp_path / "bad.manifest.json"
    res = runner.invoke(
        app,
        [
            "dataset",
            "export",
            "--input",
            str(built_path),
            "--output",
            str(manifest_out),
            "--verified-only",
            "--format",
            "manifest",
        ],
    )
    assert res.exit_code == 1
    assert "cannot be combined" in res.output
    assert not manifest_out.exists()
