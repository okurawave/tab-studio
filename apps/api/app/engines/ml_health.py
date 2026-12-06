"""Cached ML backend health probing and CPU/GPU device selection."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from app.config import (
    configured_ml_device,
    configured_separation_backend,
    configured_transcription_backend,
)
from app.engines.basic_pitch_onnx import (
    BasicPitchOnnxHealth,
    probe_basic_pitch_onnx,
    select_onnx_providers,
)
from app.engines.optional_imports import command_available, module_available, optional_module

logger = logging.getLogger(__name__)

_demucs_probe_lock = threading.Lock()
_cached_demucs_probe: DemucsHealth | None = None


@dataclass(frozen=True)
class DemucsHealth:
    package_available: bool
    model_ready: bool
    inference_verified: bool
    device: str
    reason: str | None = None


@dataclass(frozen=True)
class RhythmHealth:
    backend: str
    package_available: bool
    reason: str | None = None


@dataclass(frozen=True)
class MlRuntimeSnapshot:
    device: str
    onnx_runtime_available: bool
    onnx_providers: list[str]
    default_transcription_backend: str
    default_separation_backend: str
    transcription: BasicPitchOnnxHealth
    separation: DemucsHealth
    rhythm: RhythmHealth
    capabilities: dict[str, bool]


def reset_ml_health_caches() -> None:
    global _cached_demucs_probe
    with _demucs_probe_lock:
        _cached_demucs_probe = None


def detect_torch_device(preferred: str | None = None) -> str:
    """Detect best available PyTorch compute device: cuda, mps, or cpu."""
    pref = (preferred or configured_ml_device()).strip().lower()
    torch = optional_module("torch")
    if torch is None:
        return "cpu"

    cuda_ok = False
    try:
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False

    mps_ok = False
    try:
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        mps_ok = bool(mps_backend is not None and mps_backend.is_available())
    except Exception:
        mps_ok = False

    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        return "cuda" if cuda_ok else "cpu"
    if pref == "mps":
        return "mps" if mps_ok else "cpu"

    if cuda_ok:
        return "cuda"
    if mps_ok:
        return "mps"
    return "cpu"


def detect_ml_device(preferred: str | None = None) -> str:
    """Return the primary ML accelerator device across PyTorch and ONNX Runtime."""
    torch_device = detect_torch_device(preferred)
    if torch_device != "cpu":
        return torch_device
    _providers, onnx_device = select_onnx_providers(preferred)
    return onnx_device


def _demucs_checkpoint_cached() -> bool:
    torch = optional_module("torch")
    if torch is None:
        return False
    hub = getattr(torch, "hub", None)
    if hub is None or not hasattr(hub, "get_dir"):
        return False
    try:
        checkpoints_dir = Path(hub.get_dir()) / "checkpoints"
        if not checkpoints_dir.is_dir():
            return False
        return any(checkpoints_dir.glob("*.th"))
    except Exception:
        return False


def probe_demucs_health(*, refresh: bool = False) -> DemucsHealth:
    global _cached_demucs_probe
    with _demucs_probe_lock:
        if not refresh and _cached_demucs_probe is not None:
            return _cached_demucs_probe

    has_demucs = module_available("demucs")
    torch = optional_module("torch")
    if not has_demucs or torch is None:
        missing: list[str] = []
        if not has_demucs:
            missing.append("demucs")
        if torch is None:
            missing.append("torch")
        result = DemucsHealth(
            package_available=False,
            model_ready=False,
            inference_verified=False,
            device="cpu",
            reason=(
                f"{', '.join(missing)} not installed "
                "(install optional extra: pip install -e '.[separation]')."
            ),
        )
        return _store_demucs_probe(result)

    device = detect_torch_device()
    try:
        pretrained = optional_module("demucs.pretrained")
        apply_mod = optional_module("demucs.apply")
        if pretrained is None or apply_mod is None:
            raise RuntimeError("demucs submodules could not be imported")
        probe_tensor = torch.zeros((1, 2, 16), dtype=torch.float32, device=device)
        _ = float(probe_tensor.sum().item())
    except Exception as exc:
        result = DemucsHealth(
            package_available=True,
            model_ready=False,
            inference_verified=False,
            device=device,
            reason=f"Demucs/PyTorch runtime probe failed on {device}: {exc}",
        )
        return _store_demucs_probe(result)

    cached = _demucs_checkpoint_cached()
    result = DemucsHealth(
        package_available=True,
        model_ready=cached,
        inference_verified=True,
        device=device,
        reason=(
            None
            if cached
            else "Demucs pretrained weights are not cached locally yet (will download on first separation)."
        ),
    )
    return _store_demucs_probe(result)


def _store_demucs_probe(result: DemucsHealth) -> DemucsHealth:
    global _cached_demucs_probe
    with _demucs_probe_lock:
        _cached_demucs_probe = result
    return result


def probe_rhythm_health() -> RhythmHealth:
    if module_available("librosa"):
        return RhythmHealth(
            backend="librosa-beat-chroma",
            package_available=True,
            reason=None,
        )
    return RhythmHealth(
        backend="autocorrelation-chroma",
        package_available=False,
        reason="librosa is not installed; using scipy/numpy autocorrelation fallback.",
    )


def collect_ml_runtime_health(*, refresh: bool = False, allow_download: bool = False) -> MlRuntimeSnapshot:
    transcription = probe_basic_pitch_onnx(allow_download=allow_download, refresh=refresh)
    separation = probe_demucs_health(refresh=refresh)
    rhythm = probe_rhythm_health()
    device = (
        transcription.device
        if transcription.device != "cpu"
        else separation.device
    )
    capabilities = {
        "demucs": separation.package_available and separation.inference_verified,
        "basicPitch": transcription.inference_verified,
        "librosa": rhythm.package_available,
        "ytDlp": module_available("yt_dlp"),
        "ffmpeg": command_available("ffmpeg"),
    }
    return MlRuntimeSnapshot(
        device=device,
        onnx_runtime_available=transcription.package_available,
        onnx_providers=transcription.providers,
        default_transcription_backend=configured_transcription_backend(),
        default_separation_backend=configured_separation_backend(),
        transcription=transcription,
        separation=separation,
        rhythm=rhythm,
        capabilities=capabilities,
    )


def warmup_ml_health() -> MlRuntimeSnapshot | None:
    """Populate the cached ML health probes on startup without failing boot."""
    try:
        return collect_ml_runtime_health(refresh=False, allow_download=False)
    except Exception:
        logger.exception("ML runtime health warmup failed")
        return None
