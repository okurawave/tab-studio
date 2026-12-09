from __future__ import annotations

from pathlib import Path

import numpy as np

from app.domain.models import GuitarStyleHint
from app.pipeline.dsp import TARGET_SAMPLE_RATE, normalize_peak, save_wav
from app.pipeline.ingest import IngestResult


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _synth_guitar_pluck(
    midi: int,
    duration_sec: float,
    sr: int,
    velocity: float = 0.8,
    acoustic: bool = False,
) -> np.ndarray:
    """Synthesize a clean, harmonically rich plucked guitar note."""
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = _midi_to_hz(midi)

    # Harmonic weights tuned for acoustic vs clean/overdriven electric guitar
    if acoustic:
        harmonics = [
            (1, 1.00, 3.2),
            (2, 0.42, 4.8),
            (3, 0.22, 6.5),
            (4, 0.11, 8.2),
            (5, 0.05, 10.0),
        ]
    else:
        harmonics = [
            (1, 1.00, 2.4),
            (2, 0.50, 3.4),
            (3, 0.30, 4.6),
            (4, 0.16, 6.0),
            (5, 0.08, 7.5),
        ]

    wave = np.zeros(n, dtype=np.float64)
    nyquist = 0.48 * sr
    for k, amp, decay in harmonics:
        fk = f0 * k
        if fk >= nyquist:
            break
        wave += amp * np.sin(2.0 * np.pi * fk * t) * np.exp(-decay * t)

    # Subtle pick attack transient (band-limited 8ms burst)
    attack_len = min(n, int(0.008 * sr))
    if attack_len > 4:
        rng = np.random.default_rng(seed=midi * 1009 + n)
        noise = rng.standard_normal(attack_len) * np.exp(-np.linspace(0.0, 6.0, attack_len))
        wave[:attack_len] += (0.12 if acoustic else 0.18) * noise

    # Smooth 4ms ramp-in and 20ms release to avoid clicks
    ramp_in = min(n, int(0.004 * sr))
    if ramp_in > 1:
        wave[:ramp_in] *= np.linspace(0.0, 1.0, ramp_in)
    ramp_out = min(n, int(0.020 * sr))
    if ramp_out > 1:
        wave[-ramp_out:] *= np.linspace(1.0, 0.0, ramp_out)

    # Mild soft-clipping warmth for electric
    if not acoustic:
        wave = np.tanh(1.35 * wave) / np.tanh(1.35)

    peak = float(np.max(np.abs(wave))) or 1.0
    return ((wave / peak) * velocity).astype(np.float32)


def _synth_kick(sr: int) -> np.ndarray:
    """Punchy sub-bass kick drum (<85Hz energy for band mix classification)."""
    n = int(0.24 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    freq = 50.0 + 95.0 * np.exp(-32.0 * t)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-11.0 * t)
    return (0.75 * np.sin(phase) * env).astype(np.float32)


def _synth_snare(sr: int) -> np.ndarray:
    """Crisp percussive snare hit."""
    n = int(0.18 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(4242)
    noise = rng.standard_normal(n) * np.exp(-22.0 * t)
    body = np.sin(2.0 * np.pi * 185.0 * t) * np.exp(-18.0 * t)
    return (0.42 * noise + 0.25 * body).astype(np.float32)


def _synth_hihat(sr: int) -> np.ndarray:
    n = int(0.055 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(777)
    noise = rng.standard_normal(n)
    # High-pass via first difference
    hp = np.diff(noise, prepend=0.0)
    return (0.16 * hp * np.exp(-55.0 * t)).astype(np.float32)


def _synth_bass_note(midi: int, duration_sec: float, sr: int) -> np.ndarray:
    """Warm sub-bass note (fundamental 41-82Hz)."""
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = _midi_to_hz(midi)
    wave = (
        0.85 * np.sin(2.0 * np.pi * f0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
    ) * np.exp(-2.2 * t)
    ramp = min(n, int(0.01 * sr))
    if ramp > 1:
        wave[:ramp] *= np.linspace(0.0, 1.0, ramp)
        wave[-ramp:] *= np.linspace(1.0, 0.0, ramp)
    return (0.45 * wave).astype(np.float32)


def _mix_into(buf: np.ndarray, sig: np.ndarray, start_sample: int, pan: float = 0.0) -> None:
    """Add mono sig into stereo buf (2, N) with pan in [-1, 1]."""
    if start_sample >= buf.shape[1]:
        return
    end = min(buf.shape[1], start_sample + len(sig))
    seg = sig[: end - start_sample]
    left_gain = float(np.sqrt(0.5 * (1.0 - pan)))
    right_gain = float(np.sqrt(0.5 * (1.0 + pan)))
    buf[0, start_sample:end] += left_gain * seg
    buf[1, start_sample:end] += right_gain * seg


def synthesize_guitar_demo(
    style_hint: GuitarStyleHint | str = GuitarStyleHint.ELECTRIC_BAND,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int, dict[str, object]]:
    """Synthesize a deterministic multi-bar guitar demo (solo acoustic OR electric band mix)."""
    hint = GuitarStyleHint(style_hint) if isinstance(style_hint, str) else style_hint

    if hint == GuitarStyleHint.SOLO_GUITAR:
        bpm = 104.0
        beat_sec = 60.0 / bpm
        num_bars = 4
        total_sec = num_bars * 4 * beat_sec + 0.6
        n_samples = int(round(total_sec * sample_rate))
        stereo = np.zeros((2, n_samples), dtype=np.float32)

        # 4-bar fingerstyle acoustic progression in G major: G -> Em -> C -> D
        # Using notes cleanly playable in Standard tuning (G3/B3/D4/E4/G4, bass >= E2=40)
        bars: list[list[tuple[float, list[int], float]]] = [
            # Bar 1: G major arpeggio
            [
                (0.0, [43, 55, 59], 0.95),
                (0.5, [62], 0.55),
                (1.0, [67], 0.80),
                (1.5, [62], 0.55),
                (2.0, [47, 59], 0.85),
                (2.5, [62], 0.55),
                (3.0, [64], 0.75),
                (3.5, [62], 0.55),
            ],
            # Bar 2: Em arpeggio
            [
                (0.0, [40, 52, 55], 0.95),
                (0.5, [59], 0.55),
                (1.0, [64], 0.80),
                (1.5, [59], 0.55),
                (2.0, [47, 55], 0.85),
                (2.5, [59], 0.55),
                (3.0, [62], 0.75),
                (3.5, [59], 0.55),
            ],
            # Bar 3: C major arpeggio
            [
                (0.0, [48, 52, 55], 0.95),
                (0.5, [60], 0.55),
                (1.0, [64], 0.80),
                (1.5, [60], 0.55),
                (2.0, [48, 55], 0.85),
                (2.5, [60], 0.55),
                (3.0, [62], 0.75),
                (3.5, [60], 0.55),
            ],
            # Bar 4: D major arpeggio
            [
                (0.0, [50, 57, 62], 0.95),
                (0.5, [66], 0.55),
                (1.0, [62], 0.80),
                (1.5, [57], 0.55),
                (2.0, [50, 62, 66], 1.50),
            ],
        ]
        expected_pitches: list[int] = []
        for bar_idx, events in enumerate(bars):
            for beat_pos, pitches, dur_beats in events:
                onset_sec = (bar_idx * 4.0 + beat_pos) * beat_sec
                for strum_i, pitch in enumerate(pitches):
                    expected_pitches.append(pitch)
                    start_idx = int(round((onset_sec + strum_i * 0.008) * sample_rate))
                    pluck = _synth_guitar_pluck(
                        pitch,
                        dur_beats * beat_sec,
                        sample_rate,
                        velocity=0.55 / max(1.0, np.sqrt(len(pitches))),
                        acoustic=True,
                    )
                    _mix_into(stereo, pluck, start_idx, pan=0.05 * (strum_i - 1))

        metadata: dict[str, object] = {
            "title": "Acoustic Fingerstyle Demo (G Major)",
            "artist": "Tab Studio Synth",
            "bpm": bpm,
            "style_hint": hint.value,
            "expected_pitches": sorted(set(expected_pitches)),
        }
        return normalize_peak(stereo, peak=0.90), sample_rate, metadata

    # Electric rock band demo (120 BPM, 4 bars: Em -> C -> G -> D)
    bpm = 120.0
    beat_sec = 60.0 / bpm
    num_bars = 4
    total_sec = num_bars * 4 * beat_sec + 0.5
    n_samples = int(round(total_sec * sample_rate))
    stereo = np.zeros((2, n_samples), dtype=np.float32)

    kick = _synth_kick(sample_rate)
    snare = _synth_snare(sample_rate)
    hihat = _synth_hihat(sample_rate)

    # Bar definitions: (bass_root_midi, guitar_events[(beat_pos, pitches, dur_beats)])
    progression: list[tuple[int, list[tuple[float, list[int], float]]]] = [
        # Bar 1: Em riff
        (
            28,
            [
                (0.0, [52, 59, 64], 0.90),
                (1.0, [64], 0.45),
                (1.5, [67], 0.45),
                (2.0, [64, 59], 0.90),
                (3.0, [62], 0.45),
                (3.5, [59], 0.45),
            ],
        ),
        # Bar 2: C major
        (
            36,
            [
                (0.0, [48, 55, 60], 0.90),
                (1.0, [64], 0.45),
                (1.5, [62], 0.45),
                (2.0, [60, 55], 0.90),
                (3.0, [59], 0.45),
                (3.5, [60], 0.45),
            ],
        ),
        # Bar 3: G major
        (
            31,
            [
                (0.0, [43, 55, 59], 0.90),
                (1.0, [62], 0.45),
                (1.5, [64], 0.45),
                (2.0, [67, 59], 0.90),
                (3.0, [64], 0.45),
                (3.5, [62], 0.45),
            ],
        ),
        # Bar 4: D major
        (
            38,
            [
                (0.0, [50, 57, 62], 0.90),
                (1.0, [66], 0.45),
                (1.5, [64], 0.45),
                (2.0, [62, 57], 1.80),
            ],
        ),
    ]

    expected_pitches = []
    for bar_idx, (bass_midi, guitar_events) in enumerate(progression):
        bar_start = bar_idx * 4.0 * beat_sec
        # Drums: kick on 1 & 3, snare on 2 & 4, eighth-note hi-hats
        for b in range(4):
            t_beat = bar_start + b * beat_sec
            idx = int(round(t_beat * sample_rate))
            if b in (0, 2):
                _mix_into(stereo, kick * 0.72, idx, pan=0.0)
            else:
                _mix_into(stereo, snare * 0.65, idx, pan=0.0)
            _mix_into(stereo, hihat * 0.45, idx, pan=-0.25)
            _mix_into(stereo, hihat * 0.35, int(round((t_beat + 0.5 * beat_sec) * sample_rate)), pan=-0.25)

        # Bass on beats 1 and 3
        for b in (0, 2):
            bass_sig = _synth_bass_note(bass_midi, 1.8 * beat_sec, sample_rate)
            _mix_into(stereo, bass_sig * 0.55, int(round((bar_start + b * beat_sec) * sample_rate)), pan=0.0)

        # Guitar slightly panned right (as in real rock mixes)
        for beat_pos, pitches, dur_beats in guitar_events:
            onset_sec = bar_start + beat_pos * beat_sec
            for strum_i, pitch in enumerate(pitches):
                expected_pitches.append(pitch)
                pluck = _synth_guitar_pluck(
                    pitch,
                    dur_beats * beat_sec,
                    sample_rate,
                    velocity=0.68 / max(1.0, np.sqrt(len(pitches))),
                    acoustic=(hint == GuitarStyleHint.ACOUSTIC_BAND),
                )
                _mix_into(
                    stereo,
                    pluck,
                    int(round((onset_sec + strum_i * 0.006) * sample_rate)),
                    pan=0.22,
                )

    title = (
        "Acoustic Band Demo (Em - C - G - D)"
        if hint == GuitarStyleHint.ACOUSTIC_BAND
        else "Electric Rock Band Demo (Em - C - G - D)"
    )
    metadata = {
        "title": title,
        "artist": "Tab Studio Synth",
        "bpm": bpm,
        "style_hint": hint.value,
        "expected_pitches": sorted(set(expected_pitches)),
    }
    return normalize_peak(stereo, peak=0.90), sample_rate, metadata


def write_demo_audio(
    output_dir: Path | str,
    style_hint: GuitarStyleHint | str = GuitarStyleHint.ELECTRIC_BAND,
) -> IngestResult:
    """Synthesize demo audio directly to `output_dir/full_mix.wav` and return an IngestResult."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio, sr, meta = synthesize_guitar_demo(style_hint=style_hint)
    full_mix_path = save_wav(out_dir / "full_mix.wav", audio, sr)
    duration_ms = float(audio.shape[1] / sr * 1000.0)
    return IngestResult(
        full_mix_path=full_mix_path,
        video_path=None,
        duration_ms=duration_ms,
        sample_rate=sr,
        title=str(meta["title"]),
        artist=str(meta["artist"]),
        has_video=False,
        warnings=[],
    )
