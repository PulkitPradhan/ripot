# Environment & Hardware Specification

Verified system inspection recorded for Phase 1 foundation setup:

| Component | Verified Value |
| --- | --- |
| **OS** | Arch Linux (omarchy) |
| **CPU** | AMD Ryzen 7 250 w/ Radeon 780M Graphics (8 cores / 16 threads) |
| **RAM** | 14 GiB total (~6.4 GiB available at inspection; 29 GiB swap) |
| **Disk** | `/dev/mapper/omarchy_root` — 222G total, 204G used, 18G available (93% used) |
| **GPU** | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB VRAM (~6823 MiB free) |
| **GPU Driver / CUDA** | Driver / KMD `615.78.08`, CUDA UMD Version `13.4` |
| **Power State** | On battery (`ACAD/online = 0`), P8/P4 (~6–10 W draw, 50 W battery cap); previously observed AC dynamic range ~85–100 W |
| **System Python** | `3.14.8` |
| **uv-managed Python** | `cpython-3.12.15-linux-x86_64-gnu` |
| **uv** | `0.13.5` |
| **git** | `2.56.0` |
| **gh** | `2.106.0` (authenticated as `PulkitPradhan`, scopes `gist, read:org, repo, workflow`) |

## Dependency & Disk Policy

- Because `/dev/mapper/omarchy_root` only has **18G available (93% used)**, large CUDA and ML packages (`torch`, `transformers`, `bitsandbytes`, etc.) are isolated under `[project.optional-dependencies].ml` in `pyproject.toml` and are **not** installed into `.venv` during Phase 1.
- Standard Phase 1 environment setup uses:
  ```bash
  uv sync --python 3.12 --extra eval
  ```
- Note on `unsloth`: if `unsloth` is used in later fine-tuning gates, install it in an isolated training environment or dedicated dependency group so `uv.lock` remains clean and conflict-free across CPU/CI environments.
