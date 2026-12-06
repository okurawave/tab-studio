"""Process RSS and optional CUDA VRAM sampling for benchmark runs.

``peak_vram_mb`` is null, with an explicit note, when the process has no CUDA device.
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

CPU_VRAM_NOTE = "CUDA is not available; peak_vram_mb is null on this CPU environment."
TORCH_VRAM_NOTE = (
    "peak_vram_mb is the PyTorch caching-allocator peak only and does not include "
    "ONNX Runtime CUDA allocations. nvidia-smi was not available for a process-wide measurement."
)
HTTP_RESOURCE_NOTE = (
    "Resource sampling is unavailable for HTTP transport; client process RSS is not the API "
    "server's analysis memory, so peak_ram_mb and peak_vram_mb are null."
)
IN_PROCESS_MODE = "in-process-testclient"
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


def _env_device() -> str:
    return os.environ.get("TABSTUDIO_ML_DEVICE", "auto").strip().lower() or "auto"


def _torch_cuda_available() -> bool:
    if torch is None:
        return False
    try:
        cuda = getattr(torch, "cuda", None)
        return cuda is not None and bool(cuda.is_available())
    except Exception:
        return False


def _cuda_measurement_requested() -> bool:
    """True when this process may allocate CUDA memory for transcription or separation.

    ONNX Runtime is not imported here. Loading it changes process-wide numeric
    libraries enough to move DSP fingering. CUDA use is inferred from PyTorch, or
    from an explicit ``cuda`` / ``gpu`` device plus a working ``nvidia-smi``.
    """
    preference = _env_device()
    if preference == "cpu":
        return False
    if _torch_cuda_available():
        return preference in {"auto", "cuda", "gpu"}
    if preference in {"cuda", "gpu"}:
        return _query_process_vram_mb() is not None
    return False


def _query_process_vram_mb() -> float | None:
    """This process's GPU memory in MiB, including ONNX Runtime allocations.

    ``None`` means nvidia-smi could not be queried. ``0.0`` means the query succeeded
    and this process currently has no compute-app allocation.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    pid = os.getpid()
    total = 0.0
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            row_pid = int(parts[0])
            megabytes = float(parts[1])
        except ValueError:
            continue
        if row_pid == pid:
            total += megabytes
    return total


def _cuda_backend() -> str:
    if not _cuda_measurement_requested():
        return "none"
    if _query_process_vram_mb() is not None:
        return "nvidia-smi"
    if _torch_cuda_available():
        return "torch"
    return "none"


def _unavailable_vram_note() -> str:
    return CPU_VRAM_NOTE


def _sample_vram_mb(backend: str) -> float | None:
    if backend == "nvidia-smi":
        return _query_process_vram_mb()
    if backend == "torch" and torch is not None:
        try:
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        except Exception:
            return None
    if backend == "none":
        return None
    raise AssertionError(f"Unhandled CUDA measurement backend: {backend}")


def resources_for_remote_transport() -> dict[str, Any]:
    """Explicit nulls for a live HTTP server. Client RSS is not analysis memory."""
    return {
        "peak_ram_mb": None,
        "peak_vram_mb": None,
        "peak_vram_note": HTTP_RESOURCE_NOTE,
        "cuda_backend": "none",
    }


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
        self._vram_note: str | None = CPU_VRAM_NOTE
        self._lock = threading.Lock()

    def __enter__(self) -> ResourceMonitor:
        self._cuda_backend = _cuda_backend()
        if self._cuda_backend == "torch" and torch is not None:
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                self._cuda_backend = "none"
        if self._cuda_backend == "nvidia-smi":
            self._vram_note = None
        elif self._cuda_backend == "torch":
            self._vram_note = TORCH_VRAM_NOTE
        elif self._cuda_backend == "none":
            self._vram_note = _unavailable_vram_note()
        else:
            raise AssertionError(f"Unhandled CUDA measurement backend: {self._cuda_backend}")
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
            vram_note = self._vram_note or CPU_VRAM_NOTE
        elif self._cuda_backend == "nvidia-smi":
            peak_vram = max(vram_samples) if vram_samples else None
            if peak_vram is None:
                vram_note = _unavailable_vram_note()
            else:
                vram_note = None
                if start_vram is not None:
                    peak_vram = max(peak_vram, start_vram)
        elif self._cuda_backend == "torch":
            peak_vram = max(vram_samples) if vram_samples else None
            vram_note = TORCH_VRAM_NOTE
        else:
            raise AssertionError(f"Unhandled CUDA measurement backend: {self._cuda_backend}")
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
