from __future__ import annotations

from math import gcd

import numpy as np
from scipy import ndimage, signal

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_hz(midi: float) -> float:
    return float(440.0 * 2.0 ** ((midi - 69.0) / 12.0))


def hz_to_midi(freq: float) -> float:
    if freq <= 0:
        return 0.0
    return float(69.0 + 12.0 * np.log2(freq / 440.0))


def note_label(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{NOTE_NAMES[midi % 12]}{octave}"


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        return np.stack([data, data], axis=1)
    if data.shape[1] == 1:
        return np.repeat(data, 2, axis=1)
    if data.shape[1] > 2:
        return data[:, :2]
    return data


def match_length(audio: np.ndarray, length: int) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        if len(data) >= length:
            return data[:length]
        return np.pad(data, (0, length - len(data)))
    if data.shape[0] >= length:
        return data[:length]
    return np.pad(data, ((0, length - data.shape[0]), (0, 0)))


def peak_normalize(audio: np.ndarray, peak: float = 0.9) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    current = float(np.max(np.abs(data))) if data.size else 0.0
    if current < 1e-8:
        return data
    if current > peak or current < 0.2:
        return (data * (peak / current)).astype(np.float32)
    return data


def resample_audio(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return np.asarray(audio, dtype=np.float32)
    divisor = gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // divisor
    down = int(source_rate) // divisor
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        return signal.resample_poly(data, up, down).astype(np.float32)
    columns = [signal.resample_poly(data[:, channel], up, down) for channel in range(data.shape[1])]
    length = min(len(column) for column in columns)
    return np.stack([column[:length] for column in columns], axis=1).astype(np.float32)


def sos_filter(audio: np.ndarray, sample_rate: int, cutoff: float | tuple[float, float], btype: str) -> np.ndarray:
    nyquist = sample_rate / 2
    if isinstance(cutoff, tuple):
        low = max(10.0, min(cutoff[0], nyquist * 0.95))
        high = max(low + 10.0, min(cutoff[1], nyquist * 0.98))
        wn: float | list[float] = [low, high]
    else:
        wn = max(10.0, min(cutoff, nyquist * 0.95))
    sos = signal.butter(4, wn, btype=btype, fs=sample_rate, output="sos")
    data = np.asarray(audio, dtype=np.float32)
    try:
        if data.ndim == 1:
            return signal.sosfiltfilt(sos, data).astype(np.float32)
        filtered = [signal.sosfiltfilt(sos, data[:, channel]) for channel in range(data.shape[1])]
        return np.stack(filtered, axis=1).astype(np.float32)
    except ValueError:
        if data.ndim == 1:
            return signal.sosfilt(sos, data).astype(np.float32)
        filtered = [signal.sosfilt(sos, data[:, channel]) for channel in range(data.shape[1])]
        return np.stack(filtered, axis=1).astype(np.float32)


def stft_complex(mono: np.ndarray, sample_rate: int, nperseg: int = 2048, hop: int = 512):
    frequencies, times, spectrum = signal.stft(
        mono.astype(np.float32),
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=nperseg - hop,
        boundary="zeros",
        padded=True,
    )
    return frequencies, times, spectrum


def istft_complex(spectrum: np.ndarray, sample_rate: int, nperseg: int = 2048, hop: int = 512) -> np.ndarray:
    _, audio = signal.istft(
        spectrum,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=nperseg - hop,
        boundary=True,
    )
    return audio.astype(np.float32)


def harmonic_percussive_masks(magnitude: np.ndarray, size: int = 17) -> tuple[np.ndarray, np.ndarray]:
    safe = np.maximum(magnitude, 0)
    harmonic = ndimage.median_filter(safe, size=(1, size), mode="nearest")
    percussive = ndimage.median_filter(safe, size=(size, 1), mode="nearest")
    total = harmonic + percussive + 1e-8
    return harmonic / total, percussive / total
