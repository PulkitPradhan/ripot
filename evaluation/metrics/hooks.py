"""Latency, memory, and optional GPU VRAM profiling hooks for inference evaluation."""

from __future__ import annotations

import importlib
import resource
import time
import tracemalloc
from collections.abc import Callable, Sequence, Sized
from typing import Any, overload

import numpy as np
from pydantic import BaseModel, ConfigDict


class ResourceMetrics(BaseModel):
    """Measured latency, throughput, RAM, and optional VRAM resource profile."""

    model_config = ConfigDict(extra="forbid")

    sample_count: int
    total_wall_seconds: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    samples_per_sec: float
    tracemalloc_peak_mb: float
    rss_peak_mb: float | None = None
    rss_delta_mb: float | None = None
    peak_vram_mb: float | None = None


def _read_rss_mb() -> float | None:
    try:
        max_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except OSError:
        return None
    return float(max_rss_kib) / 1024.0


def _try_get_torch_cuda() -> Any | None:
    try:
        torch_mod = importlib.import_module("torch")
    except ImportError:
        return None
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return None
    try:
        if not cuda.is_available():
            return None
    except Exception:
        return None
    return cuda


@overload
def measure_inference_resources[T](
    fn: Callable[[], T],
    *,
    items: None = None,
) -> tuple[T, ResourceMetrics]: ...


@overload
def measure_inference_resources[ItemT, T](
    fn: Callable[[ItemT], T],
    *,
    items: Sequence[ItemT],
) -> tuple[list[T], ResourceMetrics]: ...


def measure_inference_resources(
    fn: Callable[..., Any],
    *,
    items: Sequence[Any] | None = None,
) -> tuple[Any, ResourceMetrics]:
    """Measure wall-clock latency, throughput, RAM, and optional VRAM around ``fn``.

    When ``items`` is provided, ``fn(item)`` is invoked per item to measure true
    per-sample latency quantiles (``mean_ms``, ``p50_ms``, ``p95_ms``). When ``items``
    is ``None``, ``fn()`` is invoked once as a batch call and sample count is inferred
    from ``len(result)`` when ``result`` is sized.
    """
    rss_before = _read_rss_mb()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    cuda = _try_get_torch_cuda()
    if cuda is not None:
        try:
            cuda.reset_peak_memory_stats()
        except Exception:
            cuda = None

    per_item_ms: list[float] = []
    wall_start = time.perf_counter()

    try:
        if items is not None:
            outputs: list[Any] = []
            for item in items:
                t0 = time.perf_counter()
                outputs.append(fn(item))
                per_item_ms.append((time.perf_counter() - t0) * 1000.0)
            result: Any = outputs
            sample_count = len(items)
        else:
            result = fn()
            if isinstance(result, Sized) and not isinstance(result, (str, bytes)):
                sample_count = len(result)
            else:
                sample_count = 1
    finally:
        wall_elapsed = max(time.perf_counter() - wall_start, 0.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

    rss_after = _read_rss_mb()
    rss_peak_mb = round(rss_after, 4) if rss_after is not None else None
    rss_delta_mb = (
        round(max(rss_after - rss_before, 0.0), 4)
        if rss_after is not None and rss_before is not None
        else None
    )

    peak_vram_mb: float | None = None
    if cuda is not None:
        try:
            peak_vram_mb = round(float(cuda.max_memory_allocated()) / (1024.0 * 1024.0), 4)
        except Exception:
            peak_vram_mb = None

    if items is not None:
        if per_item_ms:
            arr = np.asarray(per_item_ms, dtype=np.float64)
            mean_ms = float(np.mean(arr))
            p50_ms = float(np.percentile(arr, 50))
            p95_ms = float(np.percentile(arr, 95))
        else:
            mean_ms = 0.0
            p50_ms = 0.0
            p95_ms = 0.0
    else:
        if sample_count > 0:
            mean_ms = (wall_elapsed * 1000.0) / sample_count
            p50_ms = mean_ms
            p95_ms = mean_ms
        else:
            mean_ms = 0.0
            p50_ms = 0.0
            p95_ms = 0.0

    samples_per_sec = (
        (sample_count / wall_elapsed) if (sample_count > 0 and wall_elapsed > 0.0) else 0.0
    )

    metrics = ResourceMetrics(
        sample_count=sample_count,
        total_wall_seconds=round(wall_elapsed, 6),
        mean_ms=round(mean_ms, 4),
        p50_ms=round(p50_ms, 4),
        p95_ms=round(p95_ms, 4),
        samples_per_sec=round(samples_per_sec, 4),
        tracemalloc_peak_mb=round(peak_bytes / (1024.0 * 1024.0), 4),
        rss_peak_mb=rss_peak_mb,
        rss_delta_mb=rss_delta_mb,
        peak_vram_mb=peak_vram_mb,
    )
    return (result, metrics)
