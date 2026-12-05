from __future__ import annotations

import numpy as np
from scipy import signal

from app.engines.dsp import ensure_stereo


def waveform_peaks(audio: np.ndarray, buckets: int) -> list[float]:
    stereo = ensure_stereo(audio)
    mono = np.max(np.abs(stereo), axis=1)
    count = max(1, int(buckets))
    if mono.size == 0:
        return [0.0] * count
    edges = np.linspace(0, mono.size, count + 1).astype(int)
    peaks = np.zeros(count, dtype=np.float32)
    for index in range(count):
        start = int(edges[index])
        end = max(int(edges[index + 1]), start + 1)
        chunk = mono[start:end]
        peaks[index] = float(np.max(chunk)) if chunk.size else 0.0
    maximum = float(np.max(peaks)) if peaks.size else 0.0
    if maximum > 0:
        peaks = peaks / maximum
    return [float(np.clip(value, 0.0, 1.0)) for value in peaks]


def log_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    frames: int,
    bins: int,
    min_freq_hz: float = 40.0,
    max_freq_hz: float | None = None,
) -> tuple[list[list[float]], float, float]:
    stereo = ensure_stereo(audio)
    mono = stereo.mean(axis=1).astype(np.float32)
    frame_count = max(1, int(frames))
    bin_count = max(1, int(bins))
    nyquist = sample_rate / 2
    low = max(20.0, min_freq_hz)
    high = min(nyquist * 0.98, max_freq_hz or min(8000.0, nyquist * 0.9))
    if high <= low:
        high = min(nyquist * 0.98, low * 4)
    if mono.size < 64:
        empty = [[0.0 for _ in range(bin_count)] for _ in range(frame_count)]
        return empty, low, high
    nperseg = min(2048, max(256, int(2 ** np.floor(np.log2(max(256, len(mono) // 8))))))
    hop = max(1, len(mono) // (frame_count * 2))
    noverlap = min(nperseg - 1, max(0, nperseg - hop))
    frequencies, _times, spectrum = signal.stft(
        mono,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary="zeros",
    )
    magnitude = np.abs(spectrum)
    if magnitude.shape[1] == 0:
        empty = [[0.0 for _ in range(bin_count)] for _ in range(frame_count)]
        return empty, low, high
    time_index = np.linspace(0, magnitude.shape[1] - 1, frame_count)
    edges = np.geomspace(low, high, bin_count + 1)
    grid = np.zeros((bin_count, frame_count), dtype=np.float32)
    for frame_index, raw_time in enumerate(time_index):
        left = int(np.floor(raw_time))
        right = min(magnitude.shape[1] - 1, left + 1)
        blend = float(raw_time - left)
        column = (1 - blend) * magnitude[:, left] + blend * magnitude[:, right]
        for bin_index in range(bin_count):
            mask = (frequencies >= edges[bin_index]) & (frequencies < edges[bin_index + 1])
            if not np.any(mask):
                nearest = int(np.argmin(np.abs(frequencies - np.sqrt(edges[bin_index] * edges[bin_index + 1]))))
                value = float(column[nearest])
            else:
                value = float(np.mean(column[mask]))
            grid[bin_index, frame_index] = value
    grid = np.log1p(grid)
    maximum = float(np.max(grid)) if grid.size else 0.0
    if maximum > 0:
        grid = grid / maximum
    magnitudes = [
        [float(np.clip(grid[row, column], 0.0, 1.0)) for row in range(bin_count)]
        for column in range(frame_count)
    ]
    return magnitudes, low, high
