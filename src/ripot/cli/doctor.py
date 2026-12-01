"""System, toolchain, hardware, power, and dependency diagnostics (`ripot doctor`)."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import typer
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ripot.config import Settings, get_settings

CORE_PACKAGES: tuple[str, ...] = (
    "httpx",
    "pydantic",
    "pydantic-settings",
    "pyyaml",
    "rich",
    "tenacity",
    "typer",
)
EVAL_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
)
ML_PACKAGES: tuple[str, ...] = (
    "accelerate",
    "bitsandbytes",
    "datasets",
    "huggingface-hub",
    "peft",
    "safetensors",
    "sentence-transformers",
    "tokenizers",
    "torch",
    "transformers",
    "trl",
)

_GH_USER_RE = re.compile(r"account\s+([A-Za-z0-9-]+)")


class CpuInfo(BaseModel):
    """CPU summary."""

    model: str | None = None
    logical_cores: int | None = None


class MemoryInfo(BaseModel):
    """Host memory summary in GiB."""

    total_gib: float | None = None
    available_gib: float | None = None
    swap_total_gib: float | None = None


class DiskInfo(BaseModel):
    """Disk usage summary in GiB."""

    path: str
    total_gib: float
    used_gib: float
    free_gib: float
    used_percent: float


class GpuInfo(BaseModel):
    """Single NVIDIA GPU entry from nvidia-smi."""

    name: str
    memory_total_mib: int
    memory_free_mib: int
    driver_version: str


class PowerSupplyEntry(BaseModel):
    """Single entry under /sys/class/power_supply."""

    name: str
    supply_type: str | None = None
    online: bool | None = None
    status: str | None = None


class PowerStatus(BaseModel):
    """Aggregated AC power and battery status."""

    on_ac_power: bool | None = None
    battery_status: str | None = None
    supplies: list[PowerSupplyEntry] = Field(default_factory=list)


class ToolchainInfo(BaseModel):
    """Installed CLI/runtime toolchain versions and repository/auth state."""

    python_version: str
    python_executable: str
    uv_version: str | None = None
    sqlite_version: str
    git_version: str | None = None
    git_branch: str | None = None
    git_dirty: bool | None = None
    gh_version: str | None = None
    gh_authenticated: bool | None = None
    gh_account: str | None = None
    github_token_configured: bool


class PackageStatus(BaseModel):
    """Installation status for a single distribution package."""

    name: str
    group: str
    installed: bool
    version: str | None = None


class DoctorReport(BaseModel):
    """Complete `ripot doctor` report."""

    os_platform: str
    cpu: CpuInfo
    memory: MemoryInfo
    disk: DiskInfo
    gpus: list[GpuInfo] = Field(default_factory=list)
    nvidia_smi_available: bool
    power: PowerStatus
    toolchain: ToolchainInfo
    db_path: str
    authorize_training: bool
    packages: list[PackageStatus] = Field(default_factory=list)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _run_cmd(args: list[str], timeout: float = 3.0) -> subprocess.CompletedProcess[str] | None:
    if shutil.which(args[0]) is None:
        return None
    try:
        return subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def read_cpu_info(cpuinfo_path: Path = Path("/proc/cpuinfo")) -> CpuInfo:
    """Read logical CPU count and optional Linux CPU model name."""
    model: str | None = None
    raw = _read_text(cpuinfo_path)
    if raw:
        for line in raw.splitlines():
            if line.lower().startswith("model name"):
                _, _, rhs = line.partition(":")
                model = rhs.strip() or None
                break
    return CpuInfo(model=model, logical_cores=os.cpu_count())


def read_memory_info(meminfo_path: Path = Path("/proc/meminfo")) -> MemoryInfo:
    """Parse `/proc/meminfo` into GiB values."""
    raw = _read_text(meminfo_path)
    if not raw:
        return MemoryInfo()

    kib_values: dict[str, int] = {}
    for line in raw.splitlines():
        key, sep, rest = line.partition(":")
        if not sep:
            continue
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            kib_values[key] = int(parts[0])

    def _to_gib(kib_key: str) -> float | None:
        val = kib_values.get(kib_key)
        return round(val / (1024 * 1024), 2) if val is not None else None

    return MemoryInfo(
        total_gib=_to_gib("MemTotal"),
        available_gib=_to_gib("MemAvailable"),
        swap_total_gib=_to_gib("SwapTotal"),
    )


def read_disk_info(target_path: Path) -> DiskInfo:
    """Measure disk usage for the filesystem containing `target_path`."""
    probe = target_path if target_path.exists() else Path.cwd()
    usage = shutil.disk_usage(probe)
    gib = 1024**3
    used_percent = round((usage.used / usage.total) * 100.0, 1) if usage.total else 0.0
    return DiskInfo(
        path=str(probe.resolve()),
        total_gib=round(usage.total / gib, 2),
        used_gib=round(usage.used / gib, 2),
        free_gib=round(usage.free / gib, 2),
        used_percent=used_percent,
    )


def read_power_status(power_supply_dir: Path = Path("/sys/class/power_supply")) -> PowerStatus:
    """Inspect Linux `/sys/class/power_supply/*/online` entries for AC power state."""
    if not power_supply_dir.is_dir():
        return PowerStatus()

    supplies: list[PowerSupplyEntry] = []
    for entry in sorted(power_supply_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        supply_type = _read_text(entry / "type")
        raw_online = _read_text(entry / "online")
        status = _read_text(entry / "status")

        online: bool | None = None
        if raw_online == "1":
            online = True
        elif raw_online == "0":
            online = False

        supplies.append(
            PowerSupplyEntry(
                name=entry.name,
                supply_type=supply_type,
                online=online,
                status=status,
            )
        )

    external_online = [
        s.online for s in supplies if s.online is not None and s.supply_type != "Battery"
    ]
    on_ac_power: bool | None
    if any(state is True for state in external_online):
        on_ac_power = True
    elif any(state is False for state in external_online):
        on_ac_power = False
    else:
        on_ac_power = None

    battery_status = next(
        (s.status for s in supplies if s.supply_type == "Battery" and s.status),
        None,
    )
    return PowerStatus(
        on_ac_power=on_ac_power,
        battery_status=battery_status,
        supplies=supplies,
    )


def read_gpu_info() -> tuple[bool, list[GpuInfo]]:
    """Query `nvidia-smi` for GPU name, VRAM, and driver version."""
    result = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if result is None:
        return False, []
    if result.returncode != 0:
        return True, []

    gpus: list[GpuInfo] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        name, total_raw, free_raw, driver = parts
        try:
            gpus.append(
                GpuInfo(
                    name=name,
                    memory_total_mib=int(total_raw),
                    memory_free_mib=int(free_raw),
                    driver_version=driver,
                )
            )
        except ValueError:
            continue
    return True, gpus


def read_toolchain_info(settings: Settings) -> ToolchainInfo:
    """Gather Python, uv, SQLite, git, and GitHub CLI status without exposing tokens."""
    uv_res = _run_cmd(["uv", "--version"])
    uv_version = uv_res.stdout.strip() if uv_res and uv_res.returncode == 0 else None

    git_res = _run_cmd(["git", "--version"])
    git_version = git_res.stdout.strip() if git_res and git_res.returncode == 0 else None

    git_branch: str | None = None
    git_dirty: bool | None = None
    branch_res = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    if branch_res and branch_res.returncode == 0:
        git_branch = branch_res.stdout.strip() or None
        status_res = _run_cmd(["git", "status", "--porcelain"])
        if status_res and status_res.returncode == 0:
            git_dirty = bool(status_res.stdout.strip())

    gh_res = _run_cmd(["gh", "--version"])
    gh_version: str | None = None
    if gh_res and gh_res.returncode == 0 and gh_res.stdout.strip():
        gh_version = gh_res.stdout.splitlines()[0].strip()

    gh_authenticated: bool | None = None
    gh_account: str | None = None
    if gh_version is not None:
        auth_res = _run_cmd(["gh", "auth", "status"])
        if auth_res is not None:
            gh_authenticated = auth_res.returncode == 0
            combined = f"{auth_res.stdout}\n{auth_res.stderr}"
            match = _GH_USER_RE.search(combined)
            if match:
                gh_account = match.group(1)

    return ToolchainInfo(
        python_version=platform.python_version(),
        python_executable=os.path.realpath(sys.executable),
        uv_version=uv_version,
        sqlite_version=sqlite3.sqlite_version,
        git_version=git_version,
        git_branch=git_branch,
        git_dirty=git_dirty,
        gh_version=gh_version,
        gh_authenticated=gh_authenticated,
        gh_account=gh_account,
        github_token_configured=settings.has_github_token,
    )


def collect_package_statuses() -> list[PackageStatus]:
    """Inspect installed core, eval, and optional ML packages."""
    groups: list[tuple[str, tuple[str, ...]]] = [
        ("core", CORE_PACKAGES),
        ("eval", EVAL_PACKAGES),
        ("ml", ML_PACKAGES),
    ]
    statuses: list[PackageStatus] = []
    for group_name, pkg_names in groups:
        for pkg in pkg_names:
            try:
                version = importlib.metadata.version(pkg)
                statuses.append(
                    PackageStatus(name=pkg, group=group_name, installed=True, version=version)
                )
            except importlib.metadata.PackageNotFoundError:
                statuses.append(
                    PackageStatus(name=pkg, group=group_name, installed=False, version=None)
                )
    return statuses


def build_doctor_report(settings: Settings | None = None) -> DoctorReport:
    """Collect all system diagnostics into a structured `DoctorReport`."""
    cfg = settings or get_settings()
    nvidia_available, gpus = read_gpu_info()
    return DoctorReport(
        os_platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu=read_cpu_info(),
        memory=read_memory_info(),
        disk=read_disk_info(cfg.data_dir),
        gpus=gpus,
        nvidia_smi_available=nvidia_available,
        power=read_power_status(),
        toolchain=read_toolchain_info(cfg),
        db_path=str(cfg.db_path),
        authorize_training=cfg.authorize_training,
        packages=collect_package_statuses(),
    )


def render_doctor_report(report: DoctorReport, console: Console) -> None:
    """Render `DoctorReport` to a Rich console."""
    summary = Table(show_header=False, box=None, padding=(0, 2))
    summary.add_column("Check", style="bold cyan", no_wrap=True)
    summary.add_column("Details")

    cpu_desc = f"{report.cpu.logical_cores or '?'} logical cores"
    if report.cpu.model:
        cpu_desc = f"{report.cpu.model} ({cpu_desc})"

    mem_desc = (
        f"{report.memory.available_gib} GiB available / {report.memory.total_gib} GiB total"
        if report.memory.total_gib is not None
        else "unavailable"
    )
    if report.memory.swap_total_gib is not None:
        mem_desc += f" (swap: {report.memory.swap_total_gib} GiB)"

    disk_style = "red" if report.disk.used_percent >= 90.0 else "green"
    disk_desc = (
        f"[{disk_style}]{report.disk.free_gib} GiB free[/{disk_style}] / "
        f"{report.disk.total_gib} GiB total ({report.disk.used_percent}% used)"
    )

    if report.power.on_ac_power is True:
        power_desc = "[green]AC online[/green]"
    elif report.power.on_ac_power is False:
        power_desc = "[yellow]On battery (AC offline — training blocked)[/yellow]"
    else:
        power_desc = "[dim]Unknown (no sysfs AC online indicator)[/dim]"
    if report.power.battery_status:
        power_desc += f" · Battery: {report.power.battery_status}"

    if report.gpus:
        gpu_desc = "; ".join(
            (
                f"{g.name} ({g.memory_free_mib}/{g.memory_total_mib} MiB free, "
                f"driver {g.driver_version})"
            )
            for g in report.gpus
        )
    elif report.nvidia_smi_available:
        gpu_desc = "[yellow]nvidia-smi present, no GPU reported[/yellow]"
    else:
        gpu_desc = "[dim]nvidia-smi not found[/dim]"

    tc = report.toolchain
    git_desc = tc.git_version or "[red]not found[/red]"
    if tc.git_branch:
        dirty_label = "dirty" if tc.git_dirty else "clean"
        git_desc += f" · branch `{tc.git_branch}` ({dirty_label})"

    if tc.gh_version:
        auth_label = (
            f"[green]authenticated ({tc.gh_account or 'active'})[/green]"
            if tc.gh_authenticated
            else "[yellow]not authenticated[/yellow]"
        )
        gh_desc = f"{tc.gh_version} · {auth_label}"
    else:
        gh_desc = "[dim]not found[/dim]"

    token_desc = "[green]configured[/green]" if tc.github_token_configured else "[dim]unset[/dim]"
    train_auth = (
        "[yellow]true[/yellow]" if report.authorize_training else "[green]false (guarded)[/green]"
    )

    summary.add_row("OS", report.os_platform)
    summary.add_row("CPU", cpu_desc)
    summary.add_row("Memory", mem_desc)
    summary.add_row("Disk", disk_desc)
    summary.add_row("Power", power_desc)
    summary.add_row("GPU", gpu_desc)
    summary.add_row("Python", f"{tc.python_version} ({tc.python_executable})")
    summary.add_row("uv", tc.uv_version or "[red]not found[/red]")
    summary.add_row("SQLite", f"{tc.sqlite_version} (db_path={report.db_path})")
    summary.add_row("Git", git_desc)
    summary.add_row("GitHub CLI", gh_desc)
    summary.add_row("GITHUB_TOKEN", token_desc)
    summary.add_row("Training Auth", train_auth)

    console.print(Panel(summary, title="[bold]ripot doctor[/bold]", expand=False))

    pkg_table = Table(title="Python Packages", show_lines=False)
    pkg_table.add_column("Group", style="cyan")
    pkg_table.add_column("Package")
    pkg_table.add_column("Status")
    pkg_table.add_column("Version")

    for pkg in report.packages:
        if pkg.installed:
            status_cell = "[green]installed[/green]"
        elif pkg.group == "ml":
            status_cell = "[dim]optional (not installed)[/dim]"
        elif pkg.group == "eval":
            status_cell = "[yellow]optional (not installed)[/yellow]"
        else:
            status_cell = "[red]missing[/red]"
        pkg_table.add_row(pkg.group, pkg.name, status_cell, pkg.version or "-")

    console.print(pkg_table)


def doctor_command(
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON diagnostics instead of formatted tables.",
    ),
) -> None:
    """Inspect system hardware, power state, toolchain, and installed dependencies."""
    report = build_doctor_report()
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        return
    render_doctor_report(report, Console())
