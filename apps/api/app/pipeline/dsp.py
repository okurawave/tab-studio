from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

TARGET_SAMPLE_RATE = 44100


def get_torch_device() -> tuple[str, str | None]:
    """Return ('cuda:0', gpu_name) if CUDA is available via PyTorch, else ('cpu', None)."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0", str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return "cpu", None


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert audio array of shape (N,), (C, N), or (N, C) to 1D float32 mono."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            return np.mean(arr, axis=0, dtype=np.float32)
        return np.mean(arr, axis=1, dtype=np.float32)
    raise ValueError(f"Unsupported audio shape: {arr.shape}")


def to_stereo(audio: np.ndarray) -> np.ndarray:
    """Ensure audio has shape (2, N) float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.ndim == 2:
        if arr.shape[0] == 2:
            return arr
        if arr.shape[1] == 2 and arr.shape[0] != 2:
            return arr.T.copy()
        if arr.shape[0] == 1:
            return np.repeat(arr, 2, axis=0)
        if arr.shape[1] == 1:
            return np.repeat(arr.T, 2, axis=0)
        mono = to_mono(arr)
        return np.stack([mono, mono], axis=0)
    raise ValueError(f"Unsupported audio shape: {arr.shape}")


def normalize_peak(audio: np.ndarray, peak: float = 0.92) -> np.ndarray:
    """Peak-normalize audio if its peak exceeds zero."""
    arr = np.asarray(audio, dtype=np.float32)
    max_val = float(np.max(np.abs(arr))) if arr.size else 0.0
    if max_val <= 1e-8:
        return arr.copy()
    return (arr * (peak / max_val)).astype(np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D (N,) or 2D (C, N) audio using polyphase filtering."""
    if orig_sr == target_sr or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    factor = gcd(orig_sr, target_sr)
    up = target_sr // factor
    down = orig_sr // factor
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return signal.resample_poly(arr, up, down).astype(np.float32)
    channels = [signal.resample_poly(arr[c], up, down) for c in range(arr.shape[0])]
    return np.stack(channels, axis=0).astype(np.float32)


def load_audio(
    path: Path | str,
    target_sr: int | None = TARGET_SAMPLE_RATE,
    mono: bool = False,
) -> tuple[np.ndarray, int]:
    """Load audio file as float32. Returns (samples,) if mono else (2, samples)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    # soundfile returns (frames, channels); transpose to (channels, frames)
    audio = data.T.astype(np.float32, copy=False)
    if target_sr is not None and sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr
    if mono:
        return to_mono(audio), int(sr)
    return to_stereo(audio), int(sr)


def save_wav(
    path: Path | str,
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """Write audio array ((N,) or (C, N)) to 16-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
        arr = arr.T
    arr = np.clip(arr, -0.99, 0.99)
    sf.write(str(out_path), arr, int(sample_rate), subtype="PCM_16")
    return out_path


def highpass_filter(
    audio: np.ndarray,
    sr: int,
    cutoff_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth high-pass filter."""
    nyquist = 0.5 * sr
    norm = min(0.99, max(1e-4, cutoff_hz / nyquist))
    sos = signal.butter(order, norm, btype="highpass", output="sos")
    arr = np.asarray(audio, dtype=np.float32)
    axis = -1
    if arr.shape[axis] < 16:
        return arr.copy()
    return signal.sosfiltfilt(sos, arr, axis=axis).astype(np.float32)


def bandpass_filter(
    audio: np.ndarray,
    sr: int,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter."""
    nyquist = 0.5 * sr
    low = min(0.98, max(1e-4, low_hz / nyquist))
    high = min(0.99, max(low + 1e-4, high_hz / nyquist))
    sos = signal.butter(order, [low, high], btype="bandpass", output="sos")
    arr = np.asarray(audio, dtype=np.float32)
    axis = -1
    if arr.shape[axis] < 16:
        return arr.copy()
    return signal.sosfiltfilt(sos, arr, axis=axis).astype(np.float32)


def stft_complex(
    mono: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute STFT returning (freqs_hz, times_sec, complex_spec)."""
    nperseg = min(n_fft, max(64, len(mono)))
    noverlap = max(0, nperseg - min(hop_length, nperseg - 1))
    freqs, times, zxx = signal.stft(
        mono.astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=n_fft,
        padded=True,
        boundary="zeros",
    )
    return freqs, times, zxx


def hpss_separate(
    mono: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    kernel_size: int = 17,
    power: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic median-filter HPSS returning (harmonic, percussive) 1D signals."""
    if mono.size < 256:
        return mono.astype(np.float32), np.zeros_like(mono, dtype=np.float32)
    nperseg = min(n_fft, len(mono))
    noverlap = max(0, nperseg - min(hop_length, nperseg - 1))
    _, _, zxx = signal.stft(
        mono.astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=n_fft,
        padded=True,
        boundary="zeros",
    )
    mag = np.abs(zxx)
    k_time = max(3, kernel_size | 1)
    k_freq = max(3, kernel_size | 1)
    harm_mag = ndimage.median_filter(mag, size=(1, k_time), mode="reflect")
    perc_mag = ndimage.median_filter(mag, size=(k_freq, 1), mode="reflect")
    eps = 1e-10
    h_pow = np.power(harm_mag, power)
    p_pow = np.power(perc_mag, power)
    denom = h_pow + p_pow + eps
    h_mask = h_pow / denom
    p_mask = p_pow / denom

    _, harm = signal.istft(
        zxx * h_mask,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=n_fft,
        boundary=True,
    )
    _, perc = signal.istft(
        zxx * p_mask,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=n_fft,
        boundary=True,
    )
    n = len(mono)
    return harm[:n].astype(np.float32), perc[:n].astype(np.float32)


def band_energy_ratio(mono: np.ndarray, sr: int, low_hz: float, high_hz: float) -> float:
    """Compute fraction of total spectral power inside [low_hz, high_hz]."""
    if mono.size < 64:
        return 0.0
    freqs, _, zxx = stft_complex(mono, sr, n_fft=4096, hop_length=1024)
    power = np.abs(zxx) ** 2
    total = float(np.sum(power)) + 1e-12
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    return float(np.sum(power[mask, :]) / total)


def onset_strength_envelope(
    mono: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute log-compressed spectral flux onset strength envelope."""
    _, times, zxx = stft_complex(mono, sr, n_fft=n_fft, hop_length=hop_length)
    mag = np.log1p(10.0 * np.abs(zxx))
    if mag.shape[1] < 2:
        return times.astype(np.float64), np.zeros(mag.shape[1], dtype=np.float32)
    diff = np.diff(mag, axis=1, prepend=mag[:, :1])
    flux = np.mean(np.maximum(0.0, diff), axis=0)
    # Remove slow baseline drift
    if flux.size >= 9:
        baseline = ndimage.median_filter(flux, size=9)
        flux = np.maximum(0.0, flux - 0.5 * baseline)
    max_val = float(np.max(flux)) if flux.size else 0.0
    if max_val > 1e-8:
        flux = flux / max_val
    return times.astype(np.float64), flux.astype(np.float32)
