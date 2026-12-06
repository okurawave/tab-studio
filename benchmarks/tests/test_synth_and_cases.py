"""Unit tests for deterministic audio synthesis and the 6 standard benchmark cases."""

from __future__ import annotations

import math

import numpy as np
import pytest

from benchmarks.cases import STANDARD_CASE_IDS, generate_standard_case
from benchmarks.schema import STANDARD_GUITAR_TUNING
from benchmarks.synth import (
    DEFAULT_SAMPLE_RATE,
    ffmpeg_path,
    midi_to_hz,
    read_stereo_wav,
    synthesize_karplus_strong,
    synthesize_sine_note,
)


def _estimate_peak_hz(signal_1d: np.ndarray, sample_rate: int, fmin: float, fmax: float) -> float:
    n = 1 << 16
    windowed = signal_1d[: min(len(signal_1d), n)] * np.hanning(min(len(signal_1d), n))
    spectrum = np.abs(np.fft.rfft(windowed, n=n))
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    mask = (freqs >= fmin) & (freqs <= fmax)
    idx = int(np.argmax(spectrum[mask]))
    return float(freqs[mask][idx])


def test_karplus_strong_is_deterministic_and_in_tune_across_open_strings() -> None:
    for midi in STANDARD_GUITAR_TUNING:
        expected_hz = midi_to_hz(midi)
        a = synthesize_karplus_strong(midi, 0.8, rng=np.random.default_rng(42))
        b = synthesize_karplus_strong(midi, 0.8, rng=np.random.default_rng(42))
        assert np.array_equal(a, b)
        measured_hz = _estimate_peak_hz(a, DEFAULT_SAMPLE_RATE, expected_hz * 0.85, expected_hz * 1.15)
        cents_error = 1200.0 * math.log2(measured_hz / expected_hz)
        assert abs(cents_error) < 15.0, f"MIDI {midi}: expected {expected_hz:.2f}Hz, got {measured_hz:.2f}Hz ({cents_error:+.1f} cents)"


def test_sine_note_peak_frequency_is_exact() -> None:
    midi = 64  # E4 = 329.63 Hz
    wave = synthesize_sine_note(midi, 0.8)
    measured = _estimate_peak_hz(wave, DEFAULT_SAMPLE_RATE, 250.0, 400.0)
    cents = 1200.0 * math.log2(measured / midi_to_hz(midi))
    assert abs(cents) < 5.0


@pytest.mark.parametrize(
    ("case_id", "expected_notes", "expected_bpm", "expected_voicing_groups"),
    [
        ("sine_basic", 8, 120.0, 0),
        ("ks_clean_mono", 23, 120.0, 0),
        ("ks_arpeggio_chords", 32, 100.0, 4),
        ("ks_overdrive_power", 56, 140.0, 28),
        ("ks_band_mix", 24, 120.0, 4),
    ],
)
def test_standard_wav_cases_structure_and_determinism(
    tmp_path,
    case_id: str,
    expected_notes: int,
    expected_bpm: float,
    expected_voicing_groups: int,
) -> None:
    c1 = generate_standard_case(case_id, tmp_path / "run1")
    c2 = generate_standard_case(case_id, tmp_path / "run2")
    assert c1.status == "ready"
    assert c1.audio_path is not None and c1.audio_path.is_file()
    assert c1.ground_truth.bpm == expected_bpm
    assert len(c1.ground_truth.notes) == expected_notes
    assert len(c1.ground_truth.voicing_groups) == expected_voicing_groups
    assert all(n.string is not None and n.fret is not None for n in c1.ground_truth.notes)
    assert c1.ground_truth.to_dict() == c2.ground_truth.to_dict()

    wav1, sr1 = read_stereo_wav(c1.audio_path)
    wav2, sr2 = read_stereo_wav(c2.audio_path)  # type: ignore[arg-type]
    assert sr1 == sr2 == DEFAULT_SAMPLE_RATE
    assert np.array_equal(wav1, wav2)


def test_youtube_compressed_runs_or_skips_cleanly_when_ffmpeg_absent(tmp_path, monkeypatch) -> None:
    assert "youtube_compressed" in STANDARD_CASE_IDS

    # Without ffmpeg -> cleanly skipped with reason.
    monkeypatch.setattr("benchmarks.synth.ffmpeg_path", lambda: None)
    skipped = generate_standard_case("youtube_compressed", tmp_path / "no_ffmpeg")
    assert skipped.status == "skipped"
    assert skipped.audio_path is None
    assert skipped.skip_reason and "ffmpeg" in skipped.skip_reason.lower()
    assert len(skipped.ground_truth.notes) == 24
    assert len(skipped.ground_truth.voicing_groups) == 4


def test_youtube_compressed_with_ffmpeg_produces_compressed_file(tmp_path) -> None:
    if ffmpeg_path() is None:
        pytest.skip("ffmpeg not installed on PATH")
    case = generate_standard_case("youtube_compressed", tmp_path / "with_ffmpeg", youtube_codec="opus")
    assert case.status == "ready"
    assert case.audio_path is not None and case.audio_path.is_file()
    assert case.audio_path.suffix in {".ogg", ".m4a"}
    assert case.audio_path.stat().st_size > 1000
