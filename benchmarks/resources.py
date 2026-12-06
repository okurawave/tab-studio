"""Process RSS and optional CUDA VRAM sampling for benchmark runs.

``peak_vram_mb`` is null, with an explicit note, when the process has no CUDA device.
"""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

CPU_VRAM_NOTE = "CUDA is not available; peak_vram_mb is null on this CPU environment."
_STATUS_PATH = Path("/proc/self/status")


def read_status_kb(field: str) -> float | None:
    """Read a KiB field such as ``VmRSS`` or ``VmHWM`` from ``/proc/self/status``."""
    if not _STATUS_PATH.is_file():
        return None
    prefix = f"{field}:"
    try:
        for line in _STATUS_PATH.read_text(encoding="utf-8").splitlines():
            if line.startswith(prefix):
                return float(line.split()[1])
    except OSError:
        return None
    return None


def current_rss_mb() -> float | None:
    kb = read_status_kb("VmRSS")
    if kb is None:
        return None
    return kb / 1024.0


def process_hwm_mb() -> float | None:
    kb = read_status_kb("VmHWM")
    if kb is None:
        return None
    return kb / 1024.0


def _cuda_backend() -> str:
    if torch is not None:
        try:
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and bool(cuda.is_available()):
                return "torch"
        except Exception:
            return "none"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "none"
    if result.returncode == 0 and result.stdout.strip():
        return "nvidia-smi"
    return "none"


def _sample_vram_mb(backend: str) -> float | None:
    if backend == "torch" and torch is not None:
        try:
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        except Exception:
            return None
    if backend == "nvidia-smi":
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0:
            return None
        values: list[float] = []
        for line in result.stdout.splitlines():
            text = line.strip().split(",")[0].strip()
            if not text or text.lower() == "[n/a]":
                continue
            try:
                values.append(float(text))
            except ValueError:
                continue
        if not values:
            return None
        return max(values)
    return None


class ResourceMonitor:
    """Sample process RSS (and CUDA memory, when a device is present) during a case."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rss_samples: list[float] = []
        self._vram_samples: list[float] = []
        self._start_rss_mb: float | None = None
        self._start_vram_mb: float | None = None
        self._cuda_backend = "none"
        self._lock = threading.Lock()

    def __enter__(self) -> ResourceMonitor:
        self._cuda_backend = _cuda_backend()
        if self._cuda_backend == "torch" and torch is not None:
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                self._cuda_backend = "none"
        self._sample()
        with self._lock:
            self._start_rss_mb = self._rss_samples[-1] if self._rss_samples else None
            self._start_vram_mb = self._vram_samples[-1] if self._vram_samples else None
        self._thread = threading.Thread(target=self._loop, name="benchmark-resource-monitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            rss_samples = list(self._rss_samples)
            vram_samples = list(self._vram_samples)
            start_rss = self._start_rss_mb
            start_vram = self._start_vram_mb
        peak_rss = max(rss_samples) if rss_samples else start_rss
        increment = None
        if peak_rss is not None and start_rss is not None:
            increment = max(0.0, peak_rss - start_rss)
        if self._cuda_backend == "none":
            peak_vram = None
            vram_note = CPU_VRAM_NOTE
        else:
            peak_vram = max(vram_samples) if vram_samples else None
            if peak_vram is None:
                vram_note = CPU_VRAM_NOTE
            else:
                vram_note = None
                if start_vram is not None and self._cuda_backend == "nvidia-smi":
                    peak_vram = max(peak_vram, start_vram)
        hwm = process_hwm_mb()
        return {
            "peak_ram_mb": {
                "peak_rss_mb": _round_mb(peak_rss),
                "increment_mb": _round_mb(increment),
                "start_rss_mb": _round_mb(start_rss),
                "process_hwm_mb": _round_mb(hwm),
            },
            "peak_vram_mb": _round_mb(peak_vram),
            "peak_vram_note": vram_note,
            "cuda_backend": self._cuda_backend if peak_vram is not None else "none",
        }

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def _sample(self) -> None:
        rss = current_rss_mb()
        vram = _sample_vram_mb(self._cuda_backend)
        with self._lock:
            if rss is not None:
                self._rss_samples.append(rss)
            if vram is not None:
                self._vram_samples.append(vram)


def aggregate_run_resources(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Suite-level RSS peak (max across cases) and VRAM peak, or an explicit CPU null."""
    peaks: list[float] = []
    increments: list[float] = []
    vrams: list[float] = []
    note: str | None = None
    for case in case_results:
        ram = case.get("peak_ram_mb")
        if isinstance(ram, dict):
            if isinstance(ram.get("peak_rss_mb"), (int, float)) and not isinstance(ram.get("peak_rss_mb"), bool):
                peaks.append(float(ram["peak_rss_mb"]))
            if isinstance(ram.get("increment_mb"), (int, float)) and not isinstance(ram.get("increment_mb"), bool):
                increments.append(float(ram["increment_mb"]))
        vram = case.get("peak_vram_mb")
        if isinstance(vram, (int, float)) and not isinstance(vram, bool):
            vrams.append(float(vram))
        elif case.get("peak_vram_note"):
            note = str(case["peak_vram_note"])
    return {
        "peak_ram_mb": {
            "peak_rss_mb": _round_mb(max(peaks) if peaks else None),
            "increment_mb": _round_mb(max(increments) if increments else None),
        },
        "peak_vram_mb": _round_mb(max(vrams) if vrams else None),
        "peak_vram_note": None if vrams else (note or CPU_VRAM_NOTE),
    }


def _round_mb(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 3)
