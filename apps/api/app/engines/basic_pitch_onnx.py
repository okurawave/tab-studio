"""TensorFlow-free Basic Pitch inference using ONNX Runtime."""

from __future__ import annotations

import importlib.util
import logging
import os
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from app.config import (
    configured_basic_pitch_auto_download,
    configured_basic_pitch_model_path,
    configured_basic_pitch_model_url,
    configured_ml_device,
    default_model_cache_dir,
)
from app.engines.dsp import ensure_stereo, hz_to_midi, resample_audio
from app.engines.optional_imports import optional_module

logger = logging.getLogger(__name__)

AUDIO_SAMPLE_RATE = 22050
FFT_HOP = 256
AUDIO_WINDOW_LENGTH = 2
ANNOTATIONS_FPS = AUDIO_SAMPLE_RATE // FFT_HOP
ANNOT_N_FRAMES = ANNOTATIONS_FPS * AUDIO_WINDOW_LENGTH
AUDIO_N_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_WINDOW_LENGTH - FFT_HOP
DEFAULT_OVERLAPPING_FRAMES = 30
OVERLAP_LEN = DEFAULT_OVERLAPPING_FRAMES * FFT_HOP
HOP_SIZE = AUDIO_N_SAMPLES - OVERLAP_LEN

MIDI_OFFSET = 21
ANNOTATIONS_N_SEMITONES = 88
MAX_FREQ_IDX = ANNOTATIONS_N_SEMITONES - 1
N_FREQ_BINS_CONTOURS = ANNOTATIONS_N_SEMITONES * 3
MAGIC_ALIGNMENT_OFFSET = 0.0018

DEFAULT_ONSET_THRESHOLD = 0.5
DEFAULT_FRAME_THRESHOLD = 0.3
DEFAULT_MINIMUM_NOTE_LENGTH_MS = 127.7
DEFAULT_ENERGY_TOLERANCE = 11
DEFAULT_BATCH_SIZE = 8

_OUTPUT_NAMES = (
    "StatefulPartitionedCall:1",  # note
    "StatefulPartitionedCall:2",  # onset
    "StatefulPartitionedCall:0",  # contour
)
_INPUT_NAME = "serving_default_input_2:0"

_download_lock = threading.Lock()
_session_lock = threading.Lock()
_probe_lock = threading.Lock()

_cached_session_key: tuple[str, int, tuple[str, ...]] | None = None
_cached_session: Any = None
_cached_probe_key: tuple[Any, ...] | None = None
_cached_probe_result: BasicPitchOnnxHealth | None = None


class BasicPitchOnnxError(RuntimeError):
    """Raised when Basic Pitch ONNX cannot prepare or execute inference."""


@dataclass(frozen=True)
class BasicPitchOnnxHealth:
    package_available: bool
    onnx_model_ready: bool
    model_loaded: bool
    inference_verified: bool
    model_path: str | None
    device: str
    providers: list[str]
    reason: str | None = None


def invalidate_probe_cache() -> None:
    global _cached_probe_key, _cached_probe_result
    with _probe_lock:
        _cached_probe_key = None
        _cached_probe_result = None


def reset_runtime_caches() -> None:
    """Clear cached ONNX session and health probe state (useful for tests)."""
    global _cached_session_key, _cached_session
    with _session_lock:
        _cached_session_key = None
        _cached_session = None
    invalidate_probe_cache()


def default_cached_model_path() -> Path:
    return default_model_cache_dir() / "basic-pitch" / "nmp.onnx"


def _bundled_basic_pitch_onnx() -> Path | None:
    spec = importlib.util.find_spec("basic_pitch")
    if spec is None or not spec.submodule_search_locations:
        return None
    for location in spec.submodule_search_locations:
        candidate = Path(location) / "saved_models" / "icassp_2022" / "nmp.onnx"
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate.resolve()
    return None


def _is_valid_model_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 1024


def find_local_model_path(explicit_path: Path | str | None = None) -> tuple[Path | None, Path, bool]:
    """Return (existing_path_or_none, target_path, is_explicit)."""
    configured = Path(explicit_path).expanduser().resolve() if explicit_path is not None else configured_basic_pitch_model_path()
    if configured is not None:
        return (configured if _is_valid_model_file(configured) else None), configured, True

    cached = default_cached_model_path()
    if _is_valid_model_file(cached):
        return cached, cached, False

    bundled = _bundled_basic_pitch_onnx()
    if bundled is not None:
        return bundled, bundled, False

    return None, cached, False


def _download_model(url: str, destination: Path, timeout_s: float = 30.0) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _download_lock:
        if _is_valid_model_file(destination):
            return destination
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=".nmp-",
                suffix=".onnx.tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": "tab-studio/0.1 (basic-pitch-onnx)"},
                )
                with urllib.request.urlopen(request, timeout=timeout_s) as response:
                    data = response.read()
                if len(data) <= 1024:
                    raise BasicPitchOnnxError(
                        f"Downloaded Basic Pitch ONNX file from {url} was unexpectedly small ({len(data)} bytes)."
                    )
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, destination)
            tmp_path = None
        except BasicPitchOnnxError:
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise BasicPitchOnnxError(
                f"Failed to download Basic Pitch ONNX model from {url}: {exc}"
            ) from exc
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    invalidate_probe_cache()
    return destination


def ensure_model_path(
    *,
    model_path: Path | str | None = None,
    auto_download: bool | None = None,
) -> Path:
    """Resolve the local Basic Pitch ONNX model path, downloading to cache when allowed."""
    existing, target, is_explicit = find_local_model_path(model_path)
    if existing is not None:
        return existing
    if is_explicit:
        raise BasicPitchOnnxError(
            f"Configured Basic Pitch ONNX model file does not exist or is invalid: {target}"
        )
    allow_dl = configured_basic_pitch_auto_download() if auto_download is None else auto_download
    if not allow_dl:
        raise BasicPitchOnnxError(
            f"Basic Pitch ONNX model is not cached at {target} and auto-download is disabled "
            "(set TABSTUDIO_BASIC_PITCH_MODEL_PATH or TABSTUDIO_BASIC_PITCH_AUTO_DOWNLOAD=1)."
        )
    url = configured_basic_pitch_model_url()
    return _download_model(url, target)


def select_onnx_providers(device_preference: str | None = None) -> tuple[list[str], str]:
    """Return (onnxruntime providers list, normalized device string)."""
    ort = optional_module("onnxruntime")
    if ort is None:
        return [], "cpu"
    available = list(ort.get_available_providers())
    pref = (device_preference or configured_ml_device()).strip().lower()

    if pref == "cpu":
        providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else available[:1]
        return providers, "cpu"
    if pref == "cuda":
        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider"]
            if "CPUExecutionProvider" in available:
                providers.append("CPUExecutionProvider")
            return providers, "cuda"
        providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else available[:1]
        return providers, "cpu"
    if pref == "mps":
        if "CoreMLExecutionProvider" in available:
            providers = ["CoreMLExecutionProvider"]
            if "CPUExecutionProvider" in available:
                providers.append("CPUExecutionProvider")
            return providers, "mps"
        providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else available[:1]
        return providers, "cpu"

    if "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider"]
        if "CPUExecutionProvider" in available:
            providers.append("CPUExecutionProvider")
        return providers, "cuda"
    if "CoreMLExecutionProvider" in available:
        providers = ["CoreMLExecutionProvider"]
        if "CPUExecutionProvider" in available:
            providers.append("CPUExecutionProvider")
        return providers, "mps"
    providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else available[:1]
    return providers, "cpu"


def _load_session(model_file: Path, providers: list[str]) -> Any:
    global _cached_session_key, _cached_session
    ort = optional_module("onnxruntime")
    if ort is None:
        raise BasicPitchOnnxError(
            "onnxruntime is not installed (install optional extra: pip install -e '.[onnx]')."
        )
    mtime_ns = model_file.stat().st_mtime_ns
    key = (str(model_file), mtime_ns, tuple(providers))
    with _session_lock:
        if _cached_session is not None and _cached_session_key == key:
            return _cached_session
        session_options = ort.SessionOptions()
        session_options.log_severity_level = 3
        try:
            session = ort.InferenceSession(
                str(model_file),
                sess_options=session_options,
                providers=providers or ["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise BasicPitchOnnxError(
                f"Failed to load Basic Pitch ONNX model at {model_file}: {exc}"
            ) from exc
        _validate_session_io(session, model_file)
        _cached_session_key = key
        _cached_session = session
        return session


def _validate_session_io(session: Any, model_file: Path) -> None:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if not inputs:
        raise BasicPitchOnnxError(f"ONNX model {model_file} has no inputs.")
    output_names = {item.name for item in outputs}
    missing = [name for name in _OUTPUT_NAMES if name not in output_names]
    if missing:
        raise BasicPitchOnnxError(
            f"ONNX model {model_file} is missing expected Basic Pitch outputs {missing}."
        )


def _session_input_name(session: Any) -> str:
    names = [item.name for item in session.get_inputs()]
    if _INPUT_NAME in names:
        return _INPUT_NAME
    return names[0]


def _resample_to_model_rate(mono: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == AUDIO_SAMPLE_RATE:
        return np.asarray(mono, dtype=np.float32)
    librosa = optional_module("librosa")
    if librosa is not None:
        return np.asarray(
            librosa.resample(mono.astype(np.float32), orig_sr=sample_rate, target_sr=AUDIO_SAMPLE_RATE),
            dtype=np.float32,
        )
    return resample_audio(mono.astype(np.float32), sample_rate, AUDIO_SAMPLE_RATE)


def prepare_windows(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, int]:
    """Convert arbitrary audio array into Basic Pitch (N, 43844, 1) float32 windows."""
    stereo = ensure_stereo(audio)
    mono = stereo.mean(axis=1).astype(np.float32)
    resampled = _resample_to_model_rate(mono, sample_rate)
    original_length = int(resampled.shape[0])
    if original_length == 0:
        return np.zeros((0, AUDIO_N_SAMPLES, 1), dtype=np.float32), 0

    padded = np.concatenate(
        [np.zeros((OVERLAP_LEN // 2,), dtype=np.float32), resampled]
    )
    windows: list[np.ndarray] = []
    for start in range(0, padded.shape[0], HOP_SIZE):
        chunk = padded[start : start + AUDIO_N_SAMPLES]
        if len(chunk) < AUDIO_N_SAMPLES:
            chunk = np.pad(chunk, (0, AUDIO_N_SAMPLES - len(chunk)))
        windows.append(chunk)
    batch = np.stack(windows, axis=0).astype(np.float32)
    return batch[:, :, np.newaxis], original_length


def _unwrap_output(output: np.ndarray, audio_original_length: int) -> np.ndarray:
    n_olap = DEFAULT_OVERLAPPING_FRAMES // 2
    if n_olap > 0:
        output = output[:, n_olap:-n_olap, :]
    unwrapped = output.reshape(output.shape[0] * output.shape[1], output.shape[2])
    n_expected_windows = audio_original_length / HOP_SIZE
    n_frames_per_window = ANNOT_N_FRAMES - DEFAULT_OVERLAPPING_FRAMES
    expected_frames = max(1, int(n_expected_windows * n_frames_per_window))
    return unwrapped[:expected_frames, :]


def run_onnx_inference(
    audio: np.ndarray,
    sample_rate: int,
    *,
    model_path: Path | str | None = None,
    auto_download: bool | None = None,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Run Basic Pitch ONNX inference and return unwrapped note/onset/contour matrices."""
    if optional_module("onnxruntime") is None:
        raise BasicPitchOnnxError(
            "onnxruntime is not installed (install optional extra: pip install -e '.[onnx]')."
        )
    resolved_model = ensure_model_path(model_path=model_path, auto_download=auto_download)
    providers, _resolved_device = select_onnx_providers(device)
    session = _load_session(resolved_model, providers)
    windows, original_length = prepare_windows(audio, sample_rate)
    if windows.shape[0] == 0:
        return {
            "note": np.zeros((0, ANNOTATIONS_N_SEMITONES), dtype=np.float32),
            "onset": np.zeros((0, ANNOTATIONS_N_SEMITONES), dtype=np.float32),
            "contour": np.zeros((0, N_FREQ_BINS_CONTOURS), dtype=np.float32),
        }

    input_name = _session_input_name(session)
    notes_chunks: list[np.ndarray] = []
    onsets_chunks: list[np.ndarray] = []
    contours_chunks: list[np.ndarray] = []
    for offset in range(0, windows.shape[0], DEFAULT_BATCH_SIZE):
        batch = np.ascontiguousarray(windows[offset : offset + DEFAULT_BATCH_SIZE], dtype=np.float32)
        try:
            note_out, onset_out, contour_out = session.run(list(_OUTPUT_NAMES), {input_name: batch})
        except Exception as exc:
            raise BasicPitchOnnxError(f"ONNX inference failed: {exc}") from exc
        notes_chunks.append(np.asarray(note_out, dtype=np.float32))
        onsets_chunks.append(np.asarray(onset_out, dtype=np.float32))
        contours_chunks.append(np.asarray(contour_out, dtype=np.float32))

    return {
        "note": _unwrap_output(np.concatenate(notes_chunks, axis=0), original_length),
        "onset": _unwrap_output(np.concatenate(onsets_chunks, axis=0), original_length),
        "contour": _unwrap_output(np.concatenate(contours_chunks, axis=0), original_length),
    }


def _constrain_frequency(
    onsets: np.ndarray,
    frames: np.ndarray,
    min_freq: float | None,
    max_freq: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    onsets_out = onsets.copy()
    frames_out = frames.copy()
    n_freqs = onsets_out.shape[1]
    min_idx = 0
    max_idx = n_freqs
    if min_freq is not None and min_freq > 0:
        min_idx = int(np.clip(round(hz_to_midi(min_freq) - MIDI_OFFSET), 0, n_freqs))
    if max_freq is not None and max_freq > 0:
        max_idx = int(np.clip(round(hz_to_midi(max_freq) - MIDI_OFFSET), 0, n_freqs))
    if min_idx > 0:
        onsets_out[:, :min_idx] = 0.0
        frames_out[:, :min_idx] = 0.0
    if max_idx < n_freqs:
        onsets_out[:, max_idx:] = 0.0
        frames_out[:, max_idx:] = 0.0
    return onsets_out, frames_out


def _infer_onsets(onsets: np.ndarray, frames: np.ndarray, n_diff: int = 2) -> np.ndarray:
    diffs: list[np.ndarray] = []
    for n in range(1, n_diff + 1):
        padded = np.concatenate([np.zeros((n, frames.shape[1]), dtype=np.float32), frames], axis=0)
        diffs.append(padded[n:, :] - padded[:-n, :])
    frame_diff = np.min(diffs, axis=0)
    frame_diff[frame_diff < 0] = 0.0
    frame_diff[:n_diff, :] = 0.0
    max_diff = float(np.max(frame_diff)) if frame_diff.size else 0.0
    max_onset = float(np.max(onsets)) if onsets.size else 0.0
    if max_diff > 1e-8 and max_onset > 0.0:
        frame_diff = max_onset * frame_diff / max_diff
        return np.maximum(onsets, frame_diff)
    return onsets


def _model_frames_to_time(n_frames: int) -> np.ndarray:
    indices = np.arange(n_frames, dtype=np.float64)
    original_times = indices * (FFT_HOP / AUDIO_SAMPLE_RATE)
    window_numbers = np.floor(indices / ANNOT_N_FRAMES)
    window_offset = (FFT_HOP / AUDIO_SAMPLE_RATE) * (
        ANNOT_N_FRAMES - (AUDIO_N_SAMPLES / FFT_HOP)
    ) + MAGIC_ALIGNMENT_OFFSET
    return np.maximum(0.0, original_times - (window_offset * window_numbers))


def decode_notes(
    output: dict[str, np.ndarray],
    *,
    onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
    frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
    minimum_note_length_ms: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
    min_freq: float | None = None,
    max_freq: float | None = None,
    infer_onsets: bool = True,
    melodia_trick: bool = True,
    energy_tol: int = DEFAULT_ENERGY_TOLERANCE,
) -> list[tuple[float, float, int, float]]:
    """Decode Basic Pitch ONNX frame/onset matrices into (start_s, end_s, pitch_midi, amplitude)."""
    frames = np.asarray(output["note"], dtype=np.float32)
    onsets = np.asarray(output["onset"], dtype=np.float32)
    n_frames = frames.shape[0]
    if n_frames < 2:
        return []

    min_note_len = max(1, int(round(minimum_note_length_ms / 1000.0 * (AUDIO_SAMPLE_RATE / FFT_HOP))))
    onsets, frames = _constrain_frequency(onsets, frames, min_freq, max_freq)
    if infer_onsets:
        onsets = _infer_onsets(onsets, frames)

    peak_thresh_mat = np.zeros_like(onsets)
    peaks = signal.argrelmax(onsets, axis=0)
    peak_thresh_mat[peaks] = onsets[peaks]

    onset_idx = np.where(peak_thresh_mat >= onset_threshold)
    onset_time_idx = onset_idx[0][::-1]
    onset_freq_idx = onset_idx[1][::-1]

    remaining_energy = frames.copy()
    frame_events: list[tuple[int, int, int, float]] = []

    for note_start_idx, freq_idx in zip(onset_time_idx, onset_freq_idx):
        start_i = int(note_start_idx)
        freq_i = int(freq_idx)
        if start_i >= n_frames - 1:
            continue

        i = start_i + 1
        k = 0
        while i < n_frames - 1 and k < energy_tol:
            if remaining_energy[i, freq_i] < frame_threshold:
                k += 1
            else:
                k = 0
            i += 1
        end_i = i - k

        if end_i - start_i <= min_note_len:
            continue

        remaining_energy[start_i:end_i, freq_i] = 0.0
        if freq_i < MAX_FREQ_IDX:
            remaining_energy[start_i:end_i, freq_i + 1] = 0.0
        if freq_i > 0:
            remaining_energy[start_i:end_i, freq_i - 1] = 0.0

        amplitude = float(np.mean(frames[start_i:end_i, freq_i]))
        frame_events.append((start_i, end_i, freq_i + MIDI_OFFSET, amplitude))

    if melodia_trick:
        energy_shape = remaining_energy.shape
        while float(np.max(remaining_energy)) > frame_threshold:
            i_mid_raw, freq_idx_raw = np.unravel_index(int(np.argmax(remaining_energy)), energy_shape)
            i_mid = int(i_mid_raw)
            freq_i = int(freq_idx_raw)
            remaining_energy[i_mid, freq_i] = 0.0

            i = i_mid + 1
            k = 0
            while i < n_frames - 1 and k < energy_tol:
                if remaining_energy[i, freq_i] < frame_threshold:
                    k += 1
                else:
                    k = 0
                remaining_energy[i, freq_i] = 0.0
                if freq_i < MAX_FREQ_IDX:
                    remaining_energy[i, freq_i + 1] = 0.0
                if freq_i > 0:
                    remaining_energy[i, freq_i - 1] = 0.0
                i += 1
            end_i = max(i_mid, i - 1 - k)

            i = i_mid - 1
            k = 0
            while i > 0 and k < energy_tol:
                if remaining_energy[i, freq_i] < frame_threshold:
                    k += 1
                else:
                    k = 0
                remaining_energy[i, freq_i] = 0.0
                if freq_i < MAX_FREQ_IDX:
                    remaining_energy[i, freq_i + 1] = 0.0
                if freq_i > 0:
                    remaining_energy[i, freq_i - 1] = 0.0
                i -= 1
            start_i = max(0, i + 1 + k)

            if end_i - start_i <= min_note_len:
                continue

            amplitude = float(np.mean(frames[start_i:end_i, freq_i]))
            frame_events.append((start_i, end_i, freq_i + MIDI_OFFSET, amplitude))

    times_s = _model_frames_to_time(n_frames)
    notes: list[tuple[float, float, int, float]] = []
    for start_i, end_i, pitch_midi, amplitude in frame_events:
        safe_start = min(max(start_i, 0), n_frames - 1)
        safe_end = min(max(end_i, safe_start), n_frames - 1)
        start_s = float(times_s[safe_start])
        end_s = max(start_s + 0.05, float(times_s[safe_end]))
        notes.append((start_s, end_s, int(pitch_midi), max(0.05, min(1.0, float(amplitude)))))
    notes.sort(key=lambda item: (item[0], item[2]))
    return notes


def transcribe_audio_onnx(
    audio: np.ndarray,
    sample_rate: int,
    *,
    min_freq: float | None = None,
    max_freq: float | None = None,
    onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
    frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
    minimum_note_length_ms: float = DEFAULT_MINIMUM_NOTE_LENGTH_MS,
    model_path: Path | str | None = None,
    auto_download: bool | None = None,
    device: str | None = None,
) -> list[tuple[float, float, int, float]]:
    """End-to-end Basic Pitch ONNX transcription from waveform to note events."""
    output = run_onnx_inference(
        audio,
        sample_rate,
        model_path=model_path,
        auto_download=auto_download,
        device=device,
    )
    return decode_notes(
        output,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length_ms=minimum_note_length_ms,
        min_freq=min_freq,
        max_freq=max_freq,
    )


def probe_basic_pitch_onnx(
    *,
    allow_download: bool = False,
    refresh: bool = False,
    model_path: Path | str | None = None,
    device: str | None = None,
) -> BasicPitchOnnxHealth:
    """Verify onnxruntime availability, ONNX model file readiness, session loading, and dummy inference."""
    global _cached_probe_key, _cached_probe_result

    ort = optional_module("onnxruntime")
    providers, resolved_device = select_onnx_providers(device)
    existing, target, is_explicit = find_local_model_path(model_path)
    mtime_ns = existing.stat().st_mtime_ns if existing is not None else None
    cache_key = (
        ort is not None,
        str(existing or target),
        mtime_ns,
        tuple(providers),
        allow_download,
        configured_basic_pitch_auto_download(),
    )

    with _probe_lock:
        if not refresh and _cached_probe_result is not None and _cached_probe_key == cache_key:
            return _cached_probe_result

    if ort is None:
        result = BasicPitchOnnxHealth(
            package_available=False,
            onnx_model_ready=existing is not None,
            model_loaded=False,
            inference_verified=False,
            model_path=str(existing) if existing is not None else None,
            device="cpu",
            providers=[],
            reason="onnxruntime is not installed (install optional extra: pip install -e '.[onnx]').",
        )
        return _store_probe(cache_key, result)

    resolved_file = existing
    if resolved_file is None:
        if is_explicit:
            result = BasicPitchOnnxHealth(
                package_available=True,
                onnx_model_ready=False,
                model_loaded=False,
                inference_verified=False,
                model_path=str(target),
                device=resolved_device,
                providers=providers,
                reason=f"Configured Basic Pitch ONNX model file is missing or invalid: {target}",
            )
            return _store_probe(cache_key, result)
        if allow_download and configured_basic_pitch_auto_download():
            try:
                resolved_file = ensure_model_path(model_path=model_path, auto_download=True)
            except BasicPitchOnnxError as exc:
                result = BasicPitchOnnxHealth(
                    package_available=True,
                    onnx_model_ready=False,
                    model_loaded=False,
                    inference_verified=False,
                    model_path=str(target),
                    device=resolved_device,
                    providers=providers,
                    reason=str(exc),
                )
                return _store_probe(cache_key, result)
        else:
            auto_hint = (
                "will auto-download on first transcription"
                if configured_basic_pitch_auto_download()
                else "auto-download is disabled"
            )
            result = BasicPitchOnnxHealth(
                package_available=True,
                onnx_model_ready=False,
                model_loaded=False,
                inference_verified=False,
                model_path=str(target),
                device=resolved_device,
                providers=providers,
                reason=f"Basic Pitch ONNX model not found at {target} ({auto_hint}).",
            )
            return _store_probe(cache_key, result)

    try:
        session = _load_session(resolved_file, providers)
    except BasicPitchOnnxError as exc:
        result = BasicPitchOnnxHealth(
            package_available=True,
            onnx_model_ready=True,
            model_loaded=False,
            inference_verified=False,
            model_path=str(resolved_file),
            device=resolved_device,
            providers=providers,
            reason=str(exc),
        )
        return _store_probe(cache_key, result)

    try:
        dummy = np.zeros((1, AUDIO_N_SAMPLES, 1), dtype=np.float32)
        note_out, onset_out, contour_out = session.run(
            list(_OUTPUT_NAMES), {_session_input_name(session): dummy}
        )
        expected_note = (1, ANNOT_N_FRAMES, ANNOTATIONS_N_SEMITONES)
        expected_contour = (1, ANNOT_N_FRAMES, N_FREQ_BINS_CONTOURS)
        if (
            tuple(note_out.shape) != expected_note
            or tuple(onset_out.shape) != expected_note
            or tuple(contour_out.shape) != expected_contour
        ):
            raise BasicPitchOnnxError(
                f"Unexpected ONNX output shapes: note={note_out.shape}, "
                f"onset={onset_out.shape}, contour={contour_out.shape}"
            )
        if not (
            np.all(np.isfinite(note_out))
            and np.all(np.isfinite(onset_out))
            and np.all(np.isfinite(contour_out))
        ):
            raise BasicPitchOnnxError("Basic Pitch ONNX probe produced non-finite output values.")
    except Exception as exc:
        result = BasicPitchOnnxHealth(
            package_available=True,
            onnx_model_ready=True,
            model_loaded=True,
            inference_verified=False,
            model_path=str(resolved_file),
            device=resolved_device,
            providers=providers,
            reason=f"Basic Pitch ONNX inference probe failed: {exc}",
        )
        return _store_probe(cache_key, result)

    result = BasicPitchOnnxHealth(
        package_available=True,
        onnx_model_ready=True,
        model_loaded=True,
        inference_verified=True,
        model_path=str(resolved_file),
        device=resolved_device,
        providers=providers,
        reason=None,
    )
    final_key = (
        True,
        str(resolved_file),
        resolved_file.stat().st_mtime_ns,
        tuple(providers),
        allow_download,
        configured_basic_pitch_auto_download(),
    )
    return _store_probe(final_key, result)


def _store_probe(key: tuple[Any, ...], result: BasicPitchOnnxHealth) -> BasicPitchOnnxHealth:
    global _cached_probe_key, _cached_probe_result
    with _probe_lock:
        _cached_probe_key = key
        _cached_probe_result = result
    return result
