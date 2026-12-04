"""Integration tests for `ripot collect` CLI command."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from ripot.cli.main import app

runner = CliRunner()


def test_cli_help_lists_collect() -> None:
    """`ripot --help` exposes the `collect` subcommand."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "collect" in result.stdout


def test_cli_collect_rejects_invalid_repo_slug(tmp_path: Path) -> None:
    """`ripot collect` validates `OWNER/REPO` and exits cleanly on invalid input."""
    result = runner.invoke(
        app,
        ["collect", "--repo", "not-a-valid-slug", "--db", str(tmp_path / "x.sqlite3")],
    )
    assert result.exit_code == 2


def test_cli_collect_end_to_end_and_token_masking(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """`ripot collect` collects via mocked APIs, exports JSONL, and never leaks tokens."""
    secret = "ghp_cli_super_secret_token_987654"
    monkeypatch.setenv("GITHUB_TOKEN", secret)

    db_path = tmp_path / "cli_collect.sqlite3"
    export_path = tmp_path / "cli_export.jsonl"

    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.get("https://api.github.com/repos/acme/demo").mock(
            return_value=httpx.Response(
                200,
                json={
                    "full_name": "acme/demo",
                    "private": False,
                    "name": "demo",
                    "owner": {"login": "acme"},
                    "default_branch": "main",
                    "stargazers_count": 10,
                },
            )
        )
        for cpath in ("CONTRIBUTING.md", ".github/CONTRIBUTING.md", "docs/CONTRIBUTING.md"):
            mock_router.get(f"https://api.github.com/repos/acme/demo/contents/{cpath}").mock(
                return_value=httpx.Response(404)
            )
        mock_router.get("https://api.github.com/repos/acme/demo/issues").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {
                        "id": 101,
                        "number": 1,
                        "title": "CLI test issue",
                        "body": "Body text",
                        "state": "open",
                        "user": {"login": "tester"},
                        "created_at": "2026-01-01T00:00:00Z",
                        "updated_at": "2026-01-01T00:00:00Z",
                    }
                ],
            )
        )
        mock_router.get("https://api.github.com/repos/acme/demo/issues/1/comments").mock(
            return_value=httpx.Response(200, json=[])
        )
        mock_router.get("https://api.github.com/repos/acme/demo/issues/1/timeline").mock(
            return_value=httpx.Response(200, json=[])
        )

        result = runner.invoke(
            app,
            [
                "collect",
                "--repo",
                "acme/demo",
                "--limit",
                "5",
                "--state",
                "all",
                "--db",
                str(db_path),
                "--export-jsonl",
                str(export_path),
                "--concurrency",
                "2",
                "--no-resume",
                "--no-gh-cli",
            ],
        )

    assert result.exit_code == 0, result.output
    assert secret not in result.output
    assert "acme/demo" in result.stdout
    assert "ripot collect" in result.stdout
    assert db_path.exists()
    assert export_path.exists()

    jsonl_text = export_path.read_text(encoding="utf-8")
    assert secret not in jsonl_text
    bundle = json.loads(jsonl_text.strip())
    assert bundle["repository"]["full_name"] == "acme/demo"
    assert bundle["issue"]["issue_number"] == 1
