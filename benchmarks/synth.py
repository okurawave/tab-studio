"""Deterministic audio synthesis and YouTube-like codec compression helpers."""

from __future__ import annotations

import math
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy import signal

DEFAULT_SAMPLE_RATE = 44100


def midi_to_hz(midi: int | float) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def write_stereo_wav(path: Path, stereo: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
    """Write a float32 stereo array in [-1, 1] as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def read_stereo_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into float32 stereo array."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if sample_width != 2:
        raise ValueError(f"Unsupported sample width: {sample_width}")
    pcm = np.frombuffer(frames, dtype="<i2")
    if channels > 1:
        pcm = pcm.reshape(-1, channels)
    audio = pcm.astype(np.float32) / 32768.0
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    elif audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    return audio, int(sample_rate)


def synthesize_sine_note(
    midi: int,
    duration_s: float,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    amplitude: float = 0.75,
) -> np.ndarray:
    """Synthesize a clean pure sine tone with short fade-in/out to avoid clicks."""
    count = max(1, int(round(duration_s * sample_rate)))
    t = np.arange(count, dtype=np.float64) / float(sample_rate)
    freq = midi_to_hz(midi)
    tone = np.sin(2.0 * math.pi * freq * t)
    env = np.ones(count, dtype=np.float64)
    attack = min(count // 2, max(1, int(round(0.008 * sample_rate))))
    release = min(count // 2, max(1, int(round(0.020 * sample_rate))))
    if attack > 1:
        env[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float64)
    if release > 1:
        env[-release:] = np.linspace(1.0, 0.0, release, dtype=np.float64)
    return (tone * env * amplitude).astype(np.float32)


def synthesize_karplus_strong(
    midi: int,
    duration_s: float,
    rng: np.random.Generator,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    decay: float = 0.9965,
    brightness: float = 0.5,
    pick_position: float = 0.22,
    palm_mute: bool = False,
) -> np.ndarray:
    """Karplus-Strong plucked string with fractional-delay allpass and pick comb filter.

    Uses a first-order allpass fractional delay to compensate for the 0.5-sample phase
    delay of the 2-point loop lowpass filter so fundamental frequencies stay within a
    few cents of equal-tempered MIDI across standard guitar/bass range.
    """
    freq = midi_to_hz(midi)
    period = float(sample_rate) / freq
    # Loop lowpass y[n] = (1 - a) * x[n] + a * x[n - 1] has group delay = a samples at DC.
    lp_a = 0.5 if not palm_mute else 0.72
    effective_decay = decay if not palm_mute else min(decay, 0.972)

    delay_exact = period - lp_a
    delay_int = max(2, int(math.floor(delay_exact)))
    frac = delay_exact - delay_int
    if frac < 0.05:
        delay_int = max(2, delay_int - 1)
        frac += 1.0
    # First-order Thiran allpass coefficient for fractional delay `frac` in (0, 2).
    ap_coeff = (1.0 - frac) / (1.0 + frac)

    n_samples = max(delay_int + 2, int(round(duration_s * sample_rate)))
    # Excitation: band-shaped noise burst + pick-position comb filter.
    exc = rng.uniform(-1.0, 1.0, size=delay_int).astype(np.float64)
    exc -= float(np.mean(exc))
    if 0.05 < pick_position < 0.95:
        comb_delay = max(1, int(round(pick_position * delay_int)))
        if comb_delay < delay_int:
            comb = exc.copy()
            comb[comb_delay:] -= 0.7 * exc[:-comb_delay]
            exc = comb
    # Gentle excitation smoothing for warm tone controlled by brightness.
    smooth_passes = 1 if brightness >= 0.5 else 2
    for _ in range(smooth_passes):
        exc = 0.5 * (exc + np.roll(exc, 1))
    peak = float(np.max(np.abs(exc)))
    if peak > 1e-9:
        exc /= peak

    ring = exc.copy()
    out = np.zeros(n_samples, dtype=np.float64)
    ptr = 0
    lp_prev = 0.0
    ap_x_prev = 0.0
    ap_y_prev = 0.0

    for i in range(n_samples):
        x = ring[ptr]
        out[i] = x
        lp_out = effective_decay * ((1.0 - lp_a) * x + lp_a * lp_prev)
        lp_prev = x
        ap_out = ap_coeff * lp_out + ap_x_prev - ap_coeff * ap_y_prev
        ap_x_prev = lp_out
        ap_y_prev = ap_out
        ring[ptr] = ap_out
        ptr += 1
        if ptr >= delay_int:
            ptr = 0

    # Apply subtle release fade and palm-mute exponential damping.
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    if palm_mute:
        out *= np.exp(-10.5 * t)
    release = min(n_samples // 3, max(1, int(round(0.018 * sample_rate))))
    if release > 1:
        out[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float64)
    # Remove any DC drift.
    out -= float(np.mean(out))
    out_peak = float(np.max(np.abs(out)))
    if out_peak > 1e-9:
        out /= out_peak
    return out.astype(np.float32)


def apply_overdrive_and_cab(
    audio: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    drive: float = 5.0,
    low_hz: float = 80.0,
    high_hz: float = 4200.0,
) -> np.ndarray:
    """Apply symmetric tanh overdrive followed by a guitar cabinet bandpass filter."""
    driven = np.tanh(np.asarray(audio, dtype=np.float64) * drive)
    nyquist = 0.5 * sample_rate
    low = max(20.0, min(low_hz, nyquist * 0.9))
    high = max(low + 50.0, min(high_hz, nyquist * 0.95))
    sos = signal.butter(3, [low, high], btype="bandpass", fs=sample_rate, output="sos")
    filtered = signal.sosfilt(sos, driven, axis=0)
    peak = float(np.max(np.abs(filtered)))
    if peak > 1e-9:
        filtered = filtered / peak * 0.9
    return filtered.astype(np.float32)


def synthesize_kick(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    count = int(round(0.18 * sample_rate))
    t = np.arange(count, dtype=np.float64) / float(sample_rate)
    freq = np.linspace(145.0, 46.0, count, dtype=np.float64)
    phase = np.cumsum(2.0 * math.pi * freq / float(sample_rate))
    body = np.sin(phase) * np.exp(-10.5 * t)
    click_len = max(1, int(round(0.004 * sample_rate)))
    click = rng.normal(0.0, 0.28, click_len) * np.linspace(1.0, 0.0, click_len)
    body[:click_len] += click
    return (body * 0.9).astype(np.float32)


def synthesize_snare(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    count = int(round(0.16 * sample_rate))
    t = np.arange(count, dtype=np.float64) / float(sample_rate)
    noise = rng.normal(0.0, 1.0, count)
    sos = signal.butter(2, 950.0, btype="highpass", fs=sample_rate, output="sos")
    noise = signal.sosfilt(sos, noise)
    tone = np.sin(2.0 * math.pi * 195.0 * t) * np.exp(-18.0 * t)
    env = np.exp(-15.5 * t)
    return ((noise * 0.45 + tone * 0.35) * env).astype(np.float32)


def synthesize_hihat(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    count = int(round(0.042 * sample_rate))
    t = np.arange(count, dtype=np.float64) / float(sample_rate)
    noise = rng.normal(0.0, 1.0, count)
    sos = signal.butter(2, 6200.0, btype="highpass", fs=sample_rate, output="sos")
    noise = signal.sosfilt(sos, noise)
    return (noise * np.exp(-68.0 * t) * 0.36).astype(np.float32)


def place_mono_into_stereo(
    stereo: np.ndarray,
    mono: np.ndarray,
    start_sample: int,
    gain_l: float,
    gain_r: float,
) -> None:
    """Mix a mono buffer into stereo buffer [N, 2] at start_sample with L/R panning gains."""
    if start_sample >= stereo.shape[0]:
        return
    src_offset = 0
    dst_start = start_sample
    if dst_start < 0:
        src_offset = -dst_start
        dst_start = 0
    available = min(stereo.shape[0] - dst_start, len(mono) - src_offset)
    if available <= 0:
        return
    segment = mono[src_offset : src_offset + available]
    stereo[dst_start : dst_start + available, 0] += segment * np.float32(gain_l)
    stereo[dst_start : dst_start + available, 1] += segment * np.float32(gain_r)


def normalize_stereo(stereo: np.ndarray, target_peak: float = 0.90) -> np.ndarray:
    peak = float(np.max(np.abs(stereo)))
    if peak <= 1e-9:
        return stereo.astype(np.float32)
    return (stereo / peak * target_peak).astype(np.float32)


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def compress_audio_youtube(
    source_wav: Path,
    destination_dir: Path,
    stem_name: str,
    codec: str = "opus",
    bitrate: str = "96k",
) -> tuple[Path | None, str | None, str | None, dict[str, str]]:
    """Simulate YouTube low-bitrate audio re-encoding via ffmpeg (Opus or AAC).

    Returns ``(output_path, mime_type, skip_reason, details)``.
    If ffmpeg is missing or cannot encode, ``output_path`` is ``None`` and ``skip_reason``
    explains why the case was skipped.
    """
    binary = ffmpeg_path()
    if binary is None:
        return (
            None,
            None,
            "ffmpeg is not installed on PATH; skipping YouTube-compressed benchmark case.",
            {"requested_codec": codec, "bitrate": bitrate},
        )

    destination_dir.mkdir(parents=True, exist_ok=True)
    codec_norm = codec.lower().strip()
    candidates: list[tuple[str, str, str, str]] = (
        [
            ("libopus", ".ogg", "audio/ogg", "opus"),
            ("aac", ".m4a", "audio/mp4", "aac"),
        ]
        if codec_norm == "opus"
        else [
            ("aac", ".m4a", "audio/mp4", "aac"),
            ("libopus", ".ogg", "audio/ogg", "opus"),
        ]
    )

    last_error = ""
    for encoder, suffix, mime_type, label in candidates:
        out_path = destination_dir / f"{stem_name}_{label}_{bitrate}{suffix}"
        cmd = [
            binary,
            "-y",
            "-v",
            "error",
            "-i",
            str(source_wav),
            "-vn",
            "-c:a",
            encoder,
            "-b:a",
            bitrate,
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, check=False)
        if result.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            return (
                out_path,
                mime_type,
                None,
                {
                    "encoder": encoder,
                    "codec": label,
                    "bitrate": bitrate,
                    "container": suffix.lstrip("."),
                },
            )
        last_error = result.stderr.decode("utf-8", errors="replace").strip()[-300:]

    return (
        None,
        None,
        f"ffmpeg failed to encode YouTube-compressed audio ({codec}@{bitrate}): {last_error}",
        {"requested_codec": codec, "bitrate": bitrate},
    )
