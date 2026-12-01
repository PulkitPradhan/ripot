"""Unit tests for `ripot` CLI and `ripot doctor` diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ripot import __version__
from ripot.cli.doctor import read_cpu_info, read_memory_info, read_power_status
from ripot.cli.main import app

runner = CliRunner()


def test_cli_help_lists_doctor() -> None:
    """`ripot --help` should succeed and expose the `doctor` subcommand."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "doctor" in result.stdout


def test_cli_version() -> None:
    """`ripot --version` should display the package version."""
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_doctor_rich_output() -> None:
    """`ripot doctor` should execute cleanly and render summary sections."""
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "ripot doctor" in result.stdout
    assert "SQLite" in result.stdout
    assert "Power" in result.stdout
    assert "Python Packages" in result.stdout


def test_doctor_json_output_and_no_token_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ripot doctor --json` must emit valid JSON and never expose tokens."""
    secret = "ghp_super_secret_do_not_leak_999"
    monkeypatch.setenv("GITHUB_TOKEN", secret)

    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0
    assert secret not in result.stdout

    payload = json.loads(result.stdout)
    assert payload["toolchain"]["github_token_configured"] is True
    assert "cpu" in payload
    assert "memory" in payload
    assert "disk" in payload
    assert "power" in payload
    assert isinstance(payload["packages"], list)


def test_read_power_status_on_battery(tmp_path: Path) -> None:
    """Verify sysfs parsing when AC is offline and battery is discharging."""
    acad = tmp_path / "ACAD"
    acad.mkdir()
    (acad / "type").write_text("Mains\n", encoding="utf-8")
    (acad / "online").write_text("0\n", encoding="utf-8")

    bat = tmp_path / "BAT1"
    bat.mkdir()
    (bat / "type").write_text("Battery\n", encoding="utf-8")
    (bat / "status").write_text("Discharging\n", encoding="utf-8")

    status = read_power_status(tmp_path)
    assert status.on_ac_power is False
    assert status.battery_status == "Discharging"
    assert len(status.supplies) == 2


def test_read_power_status_on_ac_and_missing_dir(tmp_path: Path) -> None:
    """Verify sysfs parsing when AC is online and when sysfs path is absent."""
    usb = tmp_path / "ucsi-source-psy-USBC000:001"
    usb.mkdir()
    (usb / "type").write_text("USB\n", encoding="utf-8")
    (usb / "online").write_text("1\n", encoding="utf-8")

    status = read_power_status(tmp_path)
    assert status.on_ac_power is True

    missing = read_power_status(tmp_path / "does-not-exist")
    assert missing.on_ac_power is None
    assert missing.supplies == []


def test_read_cpu_and_memory_info(tmp_path: Path) -> None:
    """Verify `/proc/cpuinfo` and `/proc/meminfo` parsers with synthetic fixtures."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nmodel name\t: AMD Ryzen 7 250\n",
        encoding="utf-8",
    )
    cpu = read_cpu_info(cpuinfo)
    assert cpu.model == "AMD Ryzen 7 250"
    assert cpu.logical_cores is not None and cpu.logical_cores >= 1

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       14680064 kB\nMemAvailable:    6710886 kB\nSwapTotal:      30408704 kB\n",
        encoding="utf-8",
    )
    mem = read_memory_info(meminfo)
    assert mem.total_gib == 14.0
    assert mem.available_gib == 6.4
    assert mem.swap_total_gib == 29.0
