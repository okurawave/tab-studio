"""v3 pipeline upgrade tests covering articulation, track splitting, 32nd/meter quantizing,
bass-assisted chords, double-stop/articulation fingering, and multi-track GP5/MIDI exports.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy import signal

from app.domain.models import (
    PPQ,
    ArticulationKind,
    BeatAnchor,
    ChordSymbol,
    GuitarScore,
    GuitarStyleHint,
    InstrumentSetup,
    Project,
    ProjectStatus,
    RawNoteEvent,
    ScoreBeat,
    ScoreMeasure,
    ScoreTrack,
    TabNote,
    TrackRole,
)
from app.domain.tunings import midi_for_position, setup_from_preset
from app.exporters.gp5 import GP5_VERSION, export_gp5
from app.exporters.midi import export_midi
from app.pipeline.demo import _mix_into, _synth_guitar_pluck
from app.pipeline.dsp import TARGET_SAMPLE_RATE, normalize_peak, save_wav

REPO_ROOT = Path(__file__).resolve().parents[3]
ALPHATAB_MJS = REPO_ROOT / "apps" / "web" / "node_modules" / "@coderline" / "alphatab" / "dist" / "alphaTab.mjs"


# ---------------------------------------------------------------------------
# Deterministic audio synthesis helpers
# ---------------------------------------------------------------------------
def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _uniform_anchors(bpm: float = 120.0, num_beats: int = 16, start_ms: float = 0.0) -> list[BeatAnchor]:
    ms_per_beat = 60000.0 / bpm
    return [BeatAnchor(tick=i * PPQ, time_ms=round(start_ms + i * ms_per_beat, 3)) for i in range(num_beats + 1)]


def _synth_pitch_trajectory_note(
    base_midi: int,
    duration_sec: float,
    sr: int,
    cents_fn,
    *,
    pick_attack: bool = True,
    palm_mute: bool = False,
    seed: int = 101,
) -> np.ndarray:
    """Synthesize a realistic guitar note with continuous phase integration for F0 trajectory `cents_fn(t)`."""
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    cents = np.asarray(cents_fn(t), dtype=np.float64)
    f_t = _midi_to_hz(base_midi) * (2.0 ** (cents / 1200.0))
    phase = 2.0 * np.pi * np.cumsum(f_t) / sr

    if palm_mute:
        # Low fundamental thump with rapid low/mid damping + crisp damped pick transient
        f0 = _midi_to_hz(base_midi)
        wave = np.zeros(n, dtype=np.float64)
        for k in range(1, 45):
            fk = f0 * k
            if fk >= 0.45 * sr:
                break
            if fk < 400.0:
                amp = 1.0 / (k ** 0.7)
                decay = 16.0
            elif fk < 1800.0:
                amp = 0.35 / k
                decay = 40.0
            else:
                amp = 0.55 / (k ** 0.7)
                decay = 95.0  # >1.8kHz drops sharply right after the pick click
            wave += amp * np.sin(k * phase) * np.exp(-decay * t)
    else:
        harmonics = [
            (1, 1.00, 1.8),
            (2, 0.52, 2.5),
            (3, 0.30, 3.3),
            (4, 0.16, 4.2),
            (5, 0.08, 5.4),
        ]
        wave = np.zeros(n, dtype=np.float64)
        for k, amp, decay in harmonics:
            if _midi_to_hz(base_midi) * k >= 0.46 * sr:
                break
            wave += amp * np.sin(k * phase) * np.exp(-decay * t)

    if pick_attack:
        attack_len = min(n, int(0.015 * sr))
        if attack_len > 4:
            rng = np.random.default_rng(seed=seed)
            noise = rng.standard_normal(attack_len) * np.exp(-np.linspace(0.0, 6.0, attack_len))
            wave[:attack_len] += (0.30 if not palm_mute else 0.45) * noise

    ramp_in = min(n, int(0.004 * sr))
    if ramp_in > 1:
        wave[:ramp_in] *= np.linspace(0.0, 1.0, ramp_in)
    ramp_out = min(n, int(0.015 * sr))
    if ramp_out > 1:
        wave[-ramp_out:] *= np.linspace(1.0, 0.0, ramp_out)

    peak = float(np.max(np.abs(wave))) or 1.0
    return (0.85 * wave / peak).astype(np.float32)


def _synth_percussive_dead_note(duration_sec: float, sr: int, seed: int = 909) -> np.ndarray:
    """Synthesize a damped percussive fret-hand mute 'X' strum with flat broadband noise across 300..7000 Hz."""
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(seed=seed)
    noise = rng.standard_normal(n)
    # Bandpass across 220..8500 Hz so 300..7000 Hz flatness stays high (>0.55) with low periodicity
    sos = signal.butter(4, [220.0, 8500.0], btype="bandpass", fs=sr, output="sos")
    bp = signal.sosfilt(sos, noise)
    env = np.exp(-48.0 * t)
    sig = bp * env
    ramp_in = min(n, int(0.002 * sr))
    if ramp_in > 1:
        sig[:ramp_in] *= np.linspace(0.0, 1.0, ramp_in)
    peak = float(np.max(np.abs(sig))) or 1.0
    return (0.78 * sig / peak).astype(np.float32)


def _synth_continuous_legato_phrase(
    segments: list[tuple[int, float]],
    sr: int,
    *,
    seed: int = 240,
) -> np.ndarray:
    """Synthesize a phase-continuous single-string legato phrase (picked first note -> H/P steps)."""
    total_sec = sum(d for _, d in segments)
    n = max(64, int(round(total_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    f_t = np.empty(n, dtype=np.float64)
    cursor = 0
    for idx, (midi, dur) in enumerate(segments):
        seg_len = int(round(dur * sr))
        end_idx = n if idx == len(segments) - 1 else min(n, cursor + seg_len)
        f_t[cursor:end_idx] = _midi_to_hz(midi)
        cursor = end_idx
    phase = 2.0 * np.pi * np.cumsum(f_t) / sr

    wave = np.zeros(n, dtype=np.float64)
    for k, amp, decay in ((1, 1.00, 1.4), (2, 0.50, 2.0), (3, 0.28, 2.6), (4, 0.15, 3.4)):
        wave += amp * np.sin(k * phase) * np.exp(-decay * t)

    # Sharp pick attack ONLY on note 0; subsequent H/P notes preserve continuous vibration without pick transient
    att_len = min(n, int(0.012 * sr))
    if att_len > 4:
        rng = np.random.default_rng(seed=seed)
        wave[:att_len] += 0.30 * rng.standard_normal(att_len) * np.exp(-np.linspace(0.0, 6.0, att_len))

    ramp_in = min(n, int(0.004 * sr))
    if ramp_in > 1:
        wave[:ramp_in] *= np.linspace(0.0, 1.0, ramp_in)
    ramp_out = min(n, int(0.015 * sr))
    if ramp_out > 1:
        wave[-ramp_out:] *= np.linspace(1.0, 0.0, ramp_out)
    peak = float(np.max(np.abs(wave))) or 1.0
    return (0.85 * wave / peak).astype(np.float32)


def _place_mono(buf: np.ndarray, sig: np.ndarray, start_sec: float, sr: int, gain: float = 1.0) -> None:
    start_idx = max(0, int(round(start_sec * sr)))
    end_idx = min(buf.shape[1], start_idx + len(sig))
    if end_idx > start_idx:
        seg = sig[: end_idx - start_idx] * gain
        buf[0, start_idx:end_idx] += seg
        buf[1, start_idx:end_idx] += seg


# ---------------------------------------------------------------------------
# 1. Conservative Acoustic Articulation Tests (`articulation.py` & `ensemble.py`)
# ---------------------------------------------------------------------------
def test_articulation_bends_vs_vibrato_non_confusion(tmp_path: Path) -> None:
    from app.pipeline.articulation import annotate_guitar_articulations

    sr = TARGET_SAMPLE_RATE
    buf = np.zeros((2, int(round(4.0 * sr))), dtype=np.float32)

    # (a) Half-step bend (+105 cents, held >= 200ms)
    def half_bend_c(t: np.ndarray) -> np.ndarray:
        c = np.zeros_like(t)
        mask_rise = (t >= 0.08) & (t < 0.24)
        c[mask_rise] = 105.0 * (t[mask_rise] - 0.08) / 0.16
        c[t >= 0.24] = 105.0
        return c

    # (b) Full-step bend (+200 cents, held >= 250ms)
    def full_bend_c(t: np.ndarray) -> np.ndarray:
        c = np.zeros_like(t)
        mask_rise = (t >= 0.08) & (t < 0.26)
        c[mask_rise] = 200.0 * (t[mask_rise] - 0.08) / 0.18
        c[t >= 0.26] = 200.0
        return c

    # (c) Bend & release (+105 cents -> holds -> returns cleanly to 0 cents)
    def release_bend_c(t: np.ndarray) -> np.ndarray:
        c = np.zeros_like(t)
        r = (t >= 0.08) & (t < 0.22)
        h = (t >= 0.22) & (t < 0.42)
        d = (t >= 0.42) & (t < 0.58)
        c[r] = 105.0 * (t[r] - 0.08) / 0.14
        c[h] = 105.0
        c[d] = 105.0 * (1.0 - (t[d] - 0.42) / 0.16)
        return c

    # (d) Pure 5.5 Hz ±35 cents vibrato (MUST be vibrato and NEVER bend!)
    def vibrato_c(t: np.ndarray) -> np.ndarray:
        ramp = np.clip((t - 0.06) / 0.06, 0.0, 1.0)
        return 35.0 * ramp * np.sin(2.0 * np.pi * 5.5 * np.maximum(0.0, t - 0.06))

    _place_mono(buf, _synth_pitch_trajectory_note(64, 0.62, sr, half_bend_c, seed=11), 0.10, sr)
    _place_mono(buf, _synth_pitch_trajectory_note(67, 0.65, sr, full_bend_c, seed=12), 0.90, sr)
    _place_mono(buf, _synth_pitch_trajectory_note(62, 0.78, sr, release_bend_c, seed=13), 1.75, sr)
    _place_mono(buf, _synth_pitch_trajectory_note(69, 0.85, sr, vibrato_c, seed=14), 2.75, sr)

    wav_path = save_wav(tmp_path / "bends_vibrato.wav", normalize_peak(buf, 0.90), sr)
    raw = [
        RawNoteEvent(onset_sec=0.10, offset_sec=0.70, pitch_midi=64, confidence=0.92),
        RawNoteEvent(onset_sec=0.90, offset_sec=1.53, pitch_midi=67, confidence=0.92),
        RawNoteEvent(onset_sec=1.75, offset_sec=2.50, pitch_midi=62, confidence=0.92),
        RawNoteEvent(onset_sec=2.75, offset_sec=3.58, pitch_midi=69, confidence=0.92),
    ]
    annotated = annotate_guitar_articulations(raw, wav_path)
    assert len(annotated) == 4

    n_half, n_full, n_rel, n_vib = annotated
    assert ArticulationKind.BEND in n_half.articulations
    assert n_half.bend_semitones == pytest.approx(0.5, abs=0.1)
    assert n_half.bend_release is False

    assert ArticulationKind.BEND in n_full.articulations
    assert n_full.bend_semitones == pytest.approx(1.0, abs=0.1)
    assert n_full.bend_release is False

    assert ArticulationKind.BEND in n_rel.articulations
    assert n_rel.bend_semitones == pytest.approx(0.5, abs=0.1)
    assert n_rel.bend_release is True

    assert ArticulationKind.VIBRATO in n_vib.articulations
    assert ArticulationKind.BEND not in n_vib.articulations


def test_articulation_picked_vs_legato_palm_mute_and_dead_note(tmp_path: Path) -> None:
    from app.pipeline.articulation import annotate_guitar_articulations

    sr = TARGET_SAMPLE_RATE
    # 1. Normal picked notes vs legato hammer-on / pull-off
    buf_pick = np.zeros((2, int(round(2.8 * sr))), dtype=np.float32)
    flat_c = lambda t: np.zeros_like(t)

    # (e) Three cleanly picked sequential notes with sharp pick transients and gaps
    _place_mono(buf_pick, _synth_pitch_trajectory_note(60, 0.22, sr, flat_c, pick_attack=True, seed=21), 0.10, sr)
    _place_mono(buf_pick, _synth_pitch_trajectory_note(62, 0.22, sr, flat_c, pick_attack=True, seed=22), 0.34, sr)
    _place_mono(buf_pick, _synth_pitch_trajectory_note(64, 0.22, sr, flat_c, pick_attack=True, seed=23), 0.58, sr)

    # (f) Legato phrase on one continuous vibrating string: picked 60 -> H 62 -> P 60
    legato_wave = _synth_continuous_legato_phrase([(60, 0.26), (62, 0.25), (60, 0.27)], sr, seed=24)
    _place_mono(buf_pick, legato_wave, 1.20, sr, gain=0.95)

    wav_pick = save_wav(tmp_path / "pick_vs_legato.wav", normalize_peak(buf_pick, 0.90), sr)
    raw_pick = [
        RawNoteEvent(onset_sec=0.10, offset_sec=0.31, pitch_midi=60, confidence=0.90),
        RawNoteEvent(onset_sec=0.34, offset_sec=0.55, pitch_midi=62, confidence=0.90),
        RawNoteEvent(onset_sec=0.58, offset_sec=0.80, pitch_midi=64, confidence=0.90),
        RawNoteEvent(onset_sec=1.20, offset_sec=1.45, pitch_midi=60, confidence=0.90),
        RawNoteEvent(onset_sec=1.46, offset_sec=1.70, pitch_midi=62, confidence=0.86),
        RawNoteEvent(onset_sec=1.71, offset_sec=1.97, pitch_midi=60, confidence=0.84),
    ]
    ann_pick = annotate_guitar_articulations(raw_pick, wav_pick, detect_dead_notes=False)
    # Picked notes MUST NOT be false-tagged H/P/tap
    for picked_note in ann_pick[:3]:
        assert ArticulationKind.HAMMER_ON not in picked_note.articulations
        assert ArticulationKind.PULL_OFF not in picked_note.articulations
        assert ArticulationKind.TAP not in picked_note.articulations

    assert ArticulationKind.HAMMER_ON in ann_pick[4].articulations
    assert ArticulationKind.PULL_OFF in ann_pick[5].articulations

    # 2. (g) Palm-muted low thump vs open ringing string
    buf_pm = np.zeros((2, int(round(1.6 * sr))), dtype=np.float32)
    _place_mono(buf_pm, _synth_pitch_trajectory_note(40, 0.25, sr, flat_c, pick_attack=True, palm_mute=True, seed=31), 0.10, sr)
    _place_mono(buf_pm, _synth_pitch_trajectory_note(40, 0.60, sr, flat_c, pick_attack=True, palm_mute=False, seed=32), 0.65, sr)
    wav_pm = save_wav(tmp_path / "palm_mute.wav", normalize_peak(buf_pm, 0.90), sr)
    raw_pm = [
        RawNoteEvent(onset_sec=0.10, offset_sec=0.35, pitch_midi=40, confidence=0.90),
        RawNoteEvent(onset_sec=0.65, offset_sec=1.22, pitch_midi=40, confidence=0.92),
    ]
    ann_pm = annotate_guitar_articulations(raw_pm, wav_pm, detect_dead_notes=False)
    assert ArticulationKind.PALM_MUTE in ann_pm[0].articulations
    assert ArticulationKind.PALM_MUTE not in ann_pm[1].articulations

    # 3. (h) Dead-note percussive transient via annotate_guitar_articulations (detect_dead_notes=True)
    buf_dead = np.zeros((2, int(round(1.4 * sr))), dtype=np.float32)
    _place_mono(buf_dead, _synth_pitch_trajectory_note(52, 0.24, sr, flat_c, pick_attack=True, seed=41), 0.10, sr, gain=0.80)
    _place_mono(buf_dead, _synth_percussive_dead_note(0.055, sr, seed=42), 0.55, sr, gain=0.95)
    _place_mono(buf_dead, _synth_pitch_trajectory_note(55, 0.28, sr, flat_c, pick_attack=True, seed=43), 0.90, sr, gain=0.80)
    wav_dead = save_wav(tmp_path / "dead_note.wav", normalize_peak(buf_dead, 0.90), sr)

    existing_pitched = [
        RawNoteEvent(onset_sec=0.10, offset_sec=0.34, pitch_midi=52, confidence=0.90, source_program_kind="guitar"),
        RawNoteEvent(onset_sec=0.90, offset_sec=1.18, pitch_midi=55, confidence=0.90, source_program_kind="guitar"),
    ]
    events = annotate_guitar_articulations(existing_pitched, wav_dead, detect_dead_notes=True)

    dead_events = [
        e for e in events
        if ArticulationKind.DEAD_NOTE in e.articulations or e.articulation_hint == "dead_note"
    ]
    assert len(dead_events) >= 1
    assert any(abs(e.onset_sec - 0.55) <= 0.08 for e in dead_events)
    assert not any(abs(e.onset_sec - 0.10) <= 0.05 for e in dead_events)
    assert not any(abs(e.onset_sec - 0.90) <= 0.05 for e in dead_events)


# ---------------------------------------------------------------------------
# 2. Multi-Guitar Stream Splitter (`track_splitter.py`)
# ---------------------------------------------------------------------------
def test_track_splitter_band_split_and_solo_protection() -> None:
    from app.pipeline.track_splitter import split_guitar_streams

    bpm = 120.0
    anchors = _uniform_anchors(bpm, 20)

    # (a) Band track: 4 bars of simultaneous Lead melody (high register + bend/vibrato + right pan)
    #     and 4-note Rhythm chord strums (low/mid + left pan), plus 2 bars where Lead rests
    band_notes: list[RawNoteEvent] = []
    # Bars 1..4 (0.0..8.0s): simultaneous Rhythm 4-note strums + Lead high melody
    for bar in range(4):
        bar_t = bar * 2.0
        for beat in range(4):
            t = bar_t + beat * 0.5
            # 4-note Rhythm chord strum panned left (-0.45)
            for p in (40, 47, 52, 55):
                band_notes.append(
                    RawNoteEvent(
                        onset_sec=t,
                        offset_sec=t + 0.42,
                        pitch_midi=p,
                        confidence=0.80,
                        pan=-0.45,
                        articulations=[ArticulationKind.PALM_MUTE] if beat in (1, 3) else [],
                    )
                )
            # High Lead melody note panned right (+0.35) with bend/vibrato
            lead_p = 71 + (beat % 3) * 2
            arts = [ArticulationKind.BEND] if beat == 2 else ([ArticulationKind.VIBRATO] if beat == 3 else [])
            band_notes.append(
                RawNoteEvent(
                    onset_sec=t + 0.02,
                    offset_sec=t + 0.44,
                    pitch_midi=lead_p,
                    confidence=0.92,
                    pan=0.35,
                    articulations=arts,
                    bend_semitones=1.0 if beat == 2 else None,
                )
            )
    # Bars 5..6 (8.0..12.0s): Lead RESTS completely while Rhythm plays power-chord / 4-note riff
    for bar in range(4, 6):
        bar_t = bar * 2.0
        for beat in range(4):
            t = bar_t + beat * 0.5
            for p in (45, 52, 57, 60):
                band_notes.append(
                    RawNoteEvent(
                        onset_sec=t,
                        offset_sec=t + 0.42,
                        pitch_midi=p,
                        confidence=0.84,
                        pan=-0.40,
                    )
                )

    res = split_guitar_streams(band_notes, anchors, bpm=bpm, mix_classification="band_mix", time_signature=(4, 4))
    assert res.is_multi_guitar is True
    assert res.overlap_bar_ratio >= 0.40
    assert len(res.lead_notes) >= 12
    assert len(res.rhythm_notes) >= 24

    # Lead should contain high melodic notes (>= 71) and NOT 4-note low chord bass E2(40)
    assert all(n.pitch_midi >= 64 for n in res.lead_notes)
    # Rhythm should retain the 4-note strums (including bars 1..6 low notes)
    assert any(n.pitch_midi == 40 for n in res.rhythm_notes)
    assert any(8.0 <= n.onset_sec < 12.0 for n in res.rhythm_notes)

    # Main統合 must use Lead during bars 1..4 (no 4-note chord spam underneath lead!) and Rhythm during bars 5..6!
    main_early = [n for n in res.main_notes if n.onset_sec < 7.9]
    main_late = [n for n in res.main_notes if 8.0 <= n.onset_sec < 12.0]
    assert len(main_early) > 0
    assert all(n.pitch_midi >= 64 for n in main_early)
    assert any(n.pitch_midi == 45 for n in main_late)

    # (b) Solo acoustic fingerstyle (bass + melody on 1 guitar) -> MUST NOT split!
    solo_notes: list[RawNoteEvent] = []
    for bar in range(4):
        bar_t = bar * 2.0
        for b_off, ps in [(0.0, [43, 55, 59]), (0.5, [62]), (1.0, [47, 67]), (1.5, [62])]:
            t = bar_t + b_off
            for p in ps:
                solo_notes.append(
                    RawNoteEvent(onset_sec=t, offset_sec=t + 0.42, pitch_midi=p, confidence=0.90, pan=0.0)
                )

    res_solo_hint = split_guitar_streams(solo_notes, anchors, bpm=bpm, mix_classification="solo_guitar")
    assert res_solo_hint.is_multi_guitar is False
    assert res_solo_hint.lead_notes == []
    assert res_solo_hint.rhythm_notes == []
    assert len(res_solo_hint.main_notes) == len(solo_notes)

    # Even under band_mix, playable 1-guitar fingerstyle (<8% overlap bars) stays 1 track!
    res_solo_auto = split_guitar_streams(solo_notes, anchors, bpm=bpm, mix_classification="band_mix")
    assert res_solo_auto.is_multi_guitar is False

    # 1-guitar open chord strums changing G -> C within each bar MUST NOT trigger false multi-guitar split!
    one_guitar_strums: list[RawNoteEvent] = []
    for bar in range(4):
        for b_off, ps in [(0.0, [43, 47, 55, 59, 67]), (1.0, [48, 52, 55, 60, 64])]:
            t = bar * 2.0 + b_off
            for p in ps:
                one_guitar_strums.append(
                    RawNoteEvent(onset_sec=t, offset_sec=t + 0.85, pitch_midi=p, confidence=0.90, pan=0.0)
                )
    res_one_strums = split_guitar_streams(one_guitar_strums, anchors, bpm=bpm, mix_classification="band_mix")
    assert res_one_strums.is_multi_guitar is False


# ---------------------------------------------------------------------------
# 3. Quantizer (32nd tapping, Staccato Rests) & Rhythm/Chords (3/4, 6/8, Bass-root F5)
# ---------------------------------------------------------------------------
def test_quantizer_32nd_tapping_staccato_rests_and_meters() -> None:
    from app.pipeline.quantizer import quantize_raw_notes

    bpm = 120.0  # 1 beat = 0.500s; 16th = 0.125s (240t); 32nd = 0.0625s (120t)
    anchors = _uniform_anchors(bpm, 10)

    # (a) Beat 0: normal 8th/16th strumming -> stays >= 240 ticks
    #     Beat 1 (0.50..1.00s): 8 high-confidence rapid 32nd-note tapping notes (IOI=62.5ms) -> unlocks 120 ticks!
    raw = [
        RawNoteEvent(onset_sec=0.00, offset_sec=0.22, pitch_midi=40, confidence=0.92),
        RawNoteEvent(onset_sec=0.25, offset_sec=0.47, pitch_midi=47, confidence=0.92),
    ]
    tap_pitches = [64, 67, 72, 67, 64, 67, 72, 67]
    for i, p in enumerate(tap_pitches):
        t = 0.50 + i * 0.0625
        raw.append(
            RawNoteEvent(
                onset_sec=t,
                offset_sec=t + 0.055,
                pitch_midi=p,
                confidence=0.90,
                articulations=[ArticulationKind.TAP] if i in (2, 6) else [],
            )
        )

    score = quantize_raw_notes(raw, anchors, bpm=bpm)
    m0 = score.measures[0]
    assert sum(b.duration_tick for b in m0.beats) == 4 * PPQ

    beat0_notes = [b for b in m0.beats if not b.is_rest and b.start_tick < PPQ]
    beat1_notes = [b for b in m0.beats if not b.is_rest and PPQ <= b.start_tick < 2 * PPQ]
    assert all(b.duration_tick >= 240 for b in beat0_notes)
    assert any(b.duration_tick == 120 for b in beat1_notes)
    assert len(beat1_notes) >= 6  # rapid 32nd tapping notes were NOT collapsed!

    # (b) Staccato / dead_note / palm_mute preserves short rests instead of bridging across gaps
    staccato_raw = [
        RawNoteEvent(
            onset_sec=0.00,
            offset_sec=0.08,
            pitch_midi=40,
            confidence=0.90,
            articulations=[ArticulationKind.PALM_MUTE],
        ),
        RawNoteEvent(
            onset_sec=0.25,
            offset_sec=0.31,
            pitch_midi=55,
            confidence=0.85,
            articulations=[ArticulationKind.DEAD_NOTE],
        ),
        RawNoteEvent(
            onset_sec=0.50,
            offset_sec=0.70,
            pitch_midi=40,
            confidence=0.90,
        ),
    ]
    st_score = quantize_raw_notes(staccato_raw, anchors, bpm=bpm)
    st_beats = st_score.measures[0].beats
    assert any(b.is_rest and b.start_tick < 2 * PPQ for b in st_beats)
    # Articulations & metadata propagated onto TabNote
    pm_note = st_beats[0].notes[0]
    assert ArticulationKind.PALM_MUTE in pm_note.articulations

    # (c) 3/4 and 6/8 measure lengths tile cleanly (2880 ticks per measure)
    sc_34 = quantize_raw_notes(staccato_raw, anchors, bpm=bpm, time_signature=(3, 4))
    assert sc_34.time_signature == (3, 4)
    assert all(sum(b.duration_tick for b in m.beats) == 3 * PPQ for m in sc_34.measures)

    sc_68 = quantize_raw_notes(staccato_raw, anchors, bpm=bpm, time_signature=(6, 8))
    assert sc_68.time_signature == (6, 8)
    assert all(sum(b.duration_tick for b in m.beats) == 3 * PPQ for m in sc_68.measures)


def test_rhythm_chords_meter_detection_and_bass_assisted_power_chords(tmp_path: Path) -> None:
    from app.pipeline.rhythm_chords import _detect_time_signature, analyze_rhythm_and_chords

    sr = TARGET_SAMPLE_RATE

    # 1. 3/4 Waltz vs 6/8 Compound vs 4/4 via _detect_time_signature and analyze_rhythm_and_chords
    # 3/4 Waltz (108 BPM, 6 bars, strong beat 1 chord, lighter beats 2 & 3 straight quarters)
    bpm_waltz = 108.0
    beat_w = 60.0 / bpm_waltz
    waltz_buf = np.zeros((2, int(round((6 * 3 * beat_w + 0.4) * sr))), dtype=np.float32)
    for bar in range(6):
        for b in range(3):
            t = 0.05 + (bar * 3 + b) * beat_w
            pitches = [45, 52, 57, 60] if b == 0 else [57, 60]
            vel = 0.88 if b == 0 else 0.48
            for p in pitches:
                _mix_into(waltz_buf, _synth_guitar_pluck(p, 0.42, sr, velocity=vel / np.sqrt(len(pitches))), int(round(t * sr)))
    waltz_mono = np.mean(normalize_peak(waltz_buf, 0.9), axis=0)
    w_beats = np.array([0.05 + i * beat_w for i in range(18)])
    w_dbs = w_beats[::3]
    assert _detect_time_signature(w_beats, w_dbs, waltz_mono, sr) == (3, 4)

    # 6/8 Compound feel (72 dotted-quarter beats/min -> 3 eighth-note arpeggios per dotted-quarter beat, 6 bars)
    bpm_68 = 72.0
    dq_sec = 60.0 / bpm_68  # 0.8333s dotted quarter beat
    eighth_sec = dq_sec / 3.0
    comp_buf = np.zeros((2, int(round((6 * 2 * dq_sec + 0.4) * sr))), dtype=np.float32)
    arp_pitches = [40, 47, 52, 55, 59, 64]
    for bar in range(6):
        for sub in range(6):
            t = 0.05 + (bar * 6 + sub) * eighth_sec
            vel = 0.90 if sub == 0 else (0.72 if sub == 3 else 0.50)
            p = arp_pitches[sub]
            _mix_into(comp_buf, _synth_guitar_pluck(p, 0.25, sr, velocity=vel), int(round(t * sr)))
    comp_mono = np.mean(normalize_peak(comp_buf, 0.9), axis=0)
    # 3-beat grouping per half-bar or 6-beat eighth-note grid with compound 3-subdivision feel
    c_beats = np.array([0.05 + i * dq_sec for i in range(12)])
    c_dbs = c_beats[::2]  # Wait: test both 3-per-bar triplet grid AND 6-eighth grid
    c_beats_3 = np.array([0.05 + i * dq_sec for i in range(12)])
    c_dbs_3 = c_beats_3[::3]
    sig_comp = _detect_time_signature(c_beats_3, c_dbs_3, comp_mono, sr)
    assert sig_comp == (6, 8)

    # 4/4 straight rock pulse -> (4, 4)
    beat_44 = 0.50
    rock_buf = np.zeros((2, int(round(8.5 * sr))), dtype=np.float32)
    for bar in range(4):
        for b in range(4):
            t = 0.05 + (bar * 4 + b) * beat_44
            vel = 0.90 if b == 0 else 0.55
            for p in ([40, 47, 52] if b == 0 else [40, 47]):
                _mix_into(rock_buf, _synth_guitar_pluck(p, 0.35, sr, velocity=vel / 2.0), int(round(t * sr)))
    rock_mono = np.mean(normalize_peak(rock_buf, 0.9), axis=0)
    r_beats = np.array([0.05 + i * beat_44 for i in range(16)])
    r_dbs = r_beats[::4]
    assert _detect_time_signature(r_beats, r_dbs, rock_mono, sr) == (4, 4)

    # 2. Bass-root assisted power-chord (`F5`) chord recognition
    # Guitar plays F5 {41, 48, 53} where strong C3(48)+F3(53) might look ambiguous without F1(29)/F2(41) bass root!
    gtr_buf = np.zeros((2, int(round(4.4 * sr))), dtype=np.float32)
    bass_buf = np.zeros((2, int(round(4.4 * sr))), dtype=np.float32)
    for b in range(8):
        t = 0.05 + b * 0.5
        # Guitar plays F5 (F2=41 weak/overdriven, C3=48, F3=53)
        for p, v in ((41, 0.45), (48, 0.78), (53, 0.72)):
            _mix_into(gtr_buf, _synth_guitar_pluck(p, 0.45, sr, velocity=v), int(round(t * sr)))
        # Clean bass plays F1 (29 -> 43.65 Hz) + F2 (41 -> 87.31 Hz)
        n_b = int(0.45 * sr)
        tt = np.arange(n_b, dtype=np.float64) / sr
        bass_sig = (0.85 * np.sin(2 * np.pi * _midi_to_hz(41) * tt) + 0.35 * np.sin(2 * np.pi * _midi_to_hz(29) * tt)) * np.exp(-2.0 * tt)
        _mix_into(bass_buf, bass_sig.astype(np.float32), int(round(t * sr)))

    gtr_wav = save_wav(tmp_path / "f5_guitar.wav", normalize_peak(gtr_buf, 0.9), sr)
    bass_wav = save_wav(tmp_path / "f5_bass.wav", normalize_peak(bass_buf, 0.9), sr)
    mix_wav = save_wav(tmp_path / "f5_mix.wav", normalize_peak(gtr_buf + 0.8 * bass_buf, 0.9), sr)

    res = analyze_rhythm_and_chords(
        mix_wav,
        prefer_gpu=False,
        allow_beat_this=False,
        time_signature=(4, 4),
        guitar_wav_path=gtr_wav,
        bass_wav_path=bass_wav,
    )
    assert len(res.chords) >= 1
    assert res.chords[0].root_pc == 5  # F
    assert res.chords[0].quality == "5"


# ---------------------------------------------------------------------------
# 4. Biomechanical Fingering Upgrades (`fingering.py`)
# ---------------------------------------------------------------------------
def test_fingering_double_stops_bend_non_open_hp_cleansing_and_harmonics() -> None:
    from app.pipeline.fingering import solve_fingering
    from app.pipeline.quantizer import quantize_raw_notes

    # (a) Double-stop 1-finger barre sliding phrase: 7/7 -> 9/9 -> 11/10 -> 13/12 on Half-Step Down strings 3 & 2
    hsd = setup_from_preset("Half-Step Down", capo_fret=0, is_acoustic=False)
    ds_pairs = [
        (0.0, (61, 65)),  # 3:7, 2:7
        (0.5, (63, 67)),  # 3:9, 2:9
        (1.0, (65, 68)),  # 3:11, 2:10
        (1.5, (67, 70)),  # 3:13, 2:12
    ]
    ds_raw = [
        RawNoteEvent(onset_sec=t, offset_sec=t + 0.42, pitch_midi=p, confidence=0.92)
        for t, pair in ds_pairs
        for p in pair
    ]
    sc_ds = solve_fingering(quantize_raw_notes(ds_raw, _uniform_anchors(120.0, 6), bpm=120.0, setup=hsd), hsd)
    ds_beats = [b for m in sc_ds.measures for b in m.beats if not b.is_rest and len(b.notes) == 2]
    assert len(ds_beats) == 4
    for b in ds_beats:
        assert sorted(n.string_number for n in b.notes) == [2, 3]

    # (b) `bend` note MUST NEVER be assigned `fret == 0` (even when pitch matches open E4=64 / B3=59!)
    std = setup_from_preset("Standard", capo_fret=0, is_acoustic=False)
    bend_raw = [
        RawNoteEvent(onset_sec=0.0, offset_sec=0.45, pitch_midi=62, confidence=0.90),
        RawNoteEvent(
            onset_sec=0.5,
            offset_sec=1.0,
            pitch_midi=64,
            confidence=0.92,
            articulations=[ArticulationKind.BEND],
            bend_semitones=1.0,
        ),
        RawNoteEvent(
            onset_sec=1.0,
            offset_sec=1.5,
            pitch_midi=59,
            confidence=0.92,
            articulations=[ArticulationKind.BEND],
            bend_semitones=0.5,
        ),
    ]
    sc_bend = solve_fingering(quantize_raw_notes(bend_raw, _uniform_anchors(120.0, 6), bpm=120.0, setup=std), std)
    bend_notes = [
        n
        for m in sc_bend.measures
        for b in m.beats
        if not b.is_rest
        for n in b.notes
        if ArticulationKind.BEND in n.articulations
    ]
    assert len(bend_notes) == 2
    assert all(n.fret >= 2 for n in bend_notes)

    # (c) Impossible cross-string H/P tag is cleansed automatically by solve_fingering
    # E2 (40, ONLY playable on string 6) followed by E5 (76, ONLY playable on strings 1..3) with impossible HAMMER_ON
    impossible_score = GuitarScore(
        bpm=120.0,
        setup=std,
        beat_anchors=_uniform_anchors(120.0, 4),
        measures=[
            ScoreMeasure(
                index=0,
                start_tick=0,
                numerator=4,
                denominator=4,
                bpm=120.0,
                beats=[
                    ScoreBeat(
                        start_tick=0,
                        duration_tick=960,
                        notes=[
                            TabNote(note_id="n_a", pitch_midi=40, string_number=6, fret=0, user_locked=True),
                        ],
                    ),
                    ScoreBeat(
                        start_tick=960,
                        duration_tick=960,
                        notes=[
                            TabNote(
                                note_id="n_b",
                                pitch_midi=76,
                                string_number=1,
                                fret=12,
                                articulations=[ArticulationKind.HAMMER_ON],
                                user_locked=False,
                            ),
                        ],
                    ),
                    ScoreBeat(start_tick=1920, duration_tick=1920, is_rest=True, notes=[]),
                ],
            )
        ],
    )
    cleaned = solve_fingering(impossible_score, std)
    nb = next(n for m in cleaned.measures for b in m.beats for n in b.notes if n.note_id == "n_b")
    assert ArticulationKind.HAMMER_ON not in nb.articulations

    # (d) `harmonic` prefers natural harmonic node frets (12, 7, 5, ...)
    # Standard G4=67 -> natural harmonic on string 3 fret 12 (55+12=67), vs non-harmonic (1,3) or (2,8)
    harm_raw = [
        RawNoteEvent(
            onset_sec=0.0,
            offset_sec=0.6,
            pitch_midi=67,
            confidence=0.92,
            articulations=[ArticulationKind.HARMONIC],
        ),
        RawNoteEvent(
            onset_sec=0.7,
            offset_sec=1.3,
            pitch_midi=76,
            confidence=0.92,
            articulations=[ArticulationKind.HARMONIC],
        ),
    ]
    sc_harm = solve_fingering(quantize_raw_notes(harm_raw, _uniform_anchors(120.0, 4), bpm=120.0, setup=std), std)
    harm_notes = [n for m in sc_harm.measures for b in m.beats if not b.is_rest for n in b.notes]
    assert harm_notes[0].fret == 12 and harm_notes[0].string_number == 3
    assert harm_notes[1].fret == 12 and harm_notes[1].string_number == 1


# ---------------------------------------------------------------------------
# 5. Multi-Track GP5.10 (Node AlphaTab ScoreLoader) & Format-1 MIDI Pitch-Wheel Export
# ---------------------------------------------------------------------------
def test_multitrack_gp5_alphatab_loader_and_midi_pitch_wheel(tmp_path: Path) -> None:
    setup = setup_from_preset("Standard", capo_fret=0, is_acoustic=False)
    anchors = _uniform_anchors(120.0, 4)

    # Track 1 (Main): all 9 articulations + half/full/release bends
    main_measure = ScoreMeasure(
        index=0,
        start_tick=0,
        numerator=4,
        denominator=4,
        bpm=120.0,
        chords=[ChordSymbol(tick=0, label="Em", root_pc=4, quality="m")],
        beats=[
            # Beat 0: half-step bend (0.5) + palm mute on bass
            ScoreBeat(
                start_tick=0,
                duration_tick=480,
                notes=[
                    TabNote(
                        note_id="m1",
                        pitch_midi=64,
                        string_number=2,
                        fret=5,
                        articulations=[ArticulationKind.BEND],
                        bend_semitones=0.5,
                        bend_release=False,
                    ),
                    TabNote(
                        note_id="m2",
                        pitch_midi=40,
                        string_number=6,
                        fret=0,
                        articulations=[ArticulationKind.PALM_MUTE],
                    ),
                ],
            ),
            # Beat 1: full-step bend & release (1.0, bend_release=True) + vibrato
            ScoreBeat(
                start_tick=480,
                duration_tick=480,
                notes=[
                    TabNote(
                        note_id="m3",
                        pitch_midi=67,
                        string_number=2,
                        fret=8,
                        articulations=[ArticulationKind.BEND, ArticulationKind.VIBRATO],
                        bend_semitones=1.0,
                        bend_release=True,
                    ),
                ],
            ),
            # Beat 2: tap + slide
            ScoreBeat(
                start_tick=960,
                duration_tick=480,
                notes=[
                    TabNote(
                        note_id="m4",
                        pitch_midi=76,
                        string_number=1,
                        fret=12,
                        articulations=[ArticulationKind.TAP, ArticulationKind.SLIDE],
                        slide_type="shift",
                    ),
                ],
            ),
            # Beat 3: hammer_on + harmonic + dead_note
            ScoreBeat(
                start_tick=1440,
                duration_tick=480,
                notes=[
                    TabNote(
                        note_id="m5",
                        pitch_midi=69,
                        string_number=1,
                        fret=5,
                        articulations=[ArticulationKind.HAMMER_ON],
                    ),
                    TabNote(
                        note_id="m6",
                        pitch_midi=67,
                        string_number=3,
                        fret=12,
                        articulations=[ArticulationKind.HARMONIC],
                    ),
                    TabNote(
                        note_id="m7",
                        pitch_midi=50,
                        string_number=4,
                        fret=0,
                        articulations=[ArticulationKind.DEAD_NOTE],
                    ),
                ],
            ),
            # Beat 4: destination note on string 1 so AlphaTab preserves hammer-on origin on Beat 3
            ScoreBeat(
                start_tick=1920,
                duration_tick=480,
                notes=[
                    TabNote(
                        note_id="m8",
                        pitch_midi=71,
                        string_number=1,
                        fret=7,
                        articulations=[ArticulationKind.PULL_OFF],
                    ),
                ],
            ),
            ScoreBeat(start_tick=2400, duration_tick=1440, is_rest=True, notes=[]),
        ],
    )

    lead_measure = ScoreMeasure(
        index=0,
        start_tick=0,
        numerator=4,
        denominator=4,
        bpm=120.0,
        beats=[
            ScoreBeat(
                start_tick=0,
                duration_tick=960,
                notes=[
                    TabNote(
                        note_id="l1",
                        pitch_midi=74,
                        string_number=1,
                        fret=10,
                        articulations=[ArticulationKind.BEND, ArticulationKind.VIBRATO],
                        bend_semitones=1.0,
                    ),
                ],
            ),
            ScoreBeat(start_tick=960, duration_tick=2880, is_rest=True, notes=[]),
        ],
    )

    rhythm_measure = ScoreMeasure(
        index=0,
        start_tick=0,
        numerator=4,
        denominator=4,
        bpm=120.0,
        beats=[
            ScoreBeat(
                start_tick=0,
                duration_tick=960,
                notes=[
                    TabNote(
                        note_id="r1",
                        pitch_midi=40,
                        string_number=6,
                        fret=0,
                        articulations=[ArticulationKind.PALM_MUTE],
                    ),
                    TabNote(
                        note_id="r2",
                        pitch_midi=47,
                        string_number=5,
                        fret=2,
                        articulations=[ArticulationKind.PALM_MUTE],
                    ),
                ],
            ),
            ScoreBeat(start_tick=960, duration_tick=2880, is_rest=True, notes=[]),
        ],
    )

    def _score(m: ScoreMeasure) -> GuitarScore:
        return GuitarScore(ppq=960, bpm=120.0, time_signature=(4, 4), setup=setup, beat_anchors=anchors, measures=[m])

    tracks = [
        ScoreTrack(track_id="trk_main", role=TrackRole.MAIN, name="Main統合", score=_score(main_measure)),
        ScoreTrack(track_id="trk_lead", role=TrackRole.LEAD, name="Lead Guitar", score=_score(lead_measure)),
        ScoreTrack(track_id="trk_rhythm", role=TrackRole.RHYTHM, name="Rhythm Guitar", score=_score(rhythm_measure)),
    ]
    project = Project(
        project_id="proj_v3_export",
        title="Multi-Track Articulation Suite",
        artist="Verifier",
        status=ProjectStatus.READY,
        tracks=tracks,
        active_track_id="trk_main",
        score=tracks[0].score,
    )

    # 1. Export GP5.10 and validate with real @coderline/alphatab ScoreLoader
    gp5_bytes = export_gp5(project)
    assert gp5_bytes.startswith(bytes([len(GP5_VERSION)]) + GP5_VERSION.encode("latin-1"))

    if not ALPHATAB_MJS.is_file() or shutil.which("node") is None:
        pytest.skip("Node or @coderline/alphatab not installed for ScoreLoader verification")

    gp5_path = tmp_path / "multitrack_v3.gp5"
    gp5_path.write_bytes(gp5_bytes)

    node_script = """
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
const [alphatabPath, gp5Path] = process.argv.slice(1);
const m = await import(pathToFileURL(alphatabPath).href);
const bytes = new Uint8Array(fs.readFileSync(gp5Path));
const score = m.importer.ScoreLoader.loadScoreFromBytes(bytes, new m.Settings());
const summary = {
  tracks: score.tracks.map(t => ({
    name: t.name,
    barCount: t.staves[0].bars.length,
    beats: t.staves[0].bars[0].voices[0].beats.map(b => ({
      isRest: b.isRest,
      tap: b.tap,
      notes: b.notes.map(n => ({
        fret: n.fret,
        isDead: n.isDead,
        isPalmMute: n.isPalmMute,
        isHammerPullOrigin: n.isHammerPullOrigin,
        vibrato: n.vibrato,
        harmonicType: n.harmonicType,
        slideOutType: n.slideOutType,
        slideInType: n.slideInType,
        bendType: n.bendType,
        bendPoints: (n.bendPoints || []).map(p => [p.offset, p.value]),
      }))
    }))
  }))
};
console.log(JSON.stringify(summary));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script, str(ALPHATAB_MJS), str(gp5_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert len(parsed["tracks"]) == 3
    t_main, t_lead, t_rhythm = parsed["tracks"]
    assert t_lead["name"].startswith("Lead")
    assert t_rhythm["name"].startswith("Rhythm")

    b0, b1, b2, b3, _b4, b5 = t_main["beats"]
    assert b5["isRest"] is True

    # Beat 0: half-step bend (bendType=2 Bend, peak/end value 2 = 50 GP units) + palm mute on fret 0
    bend_half = next(n for n in b0["notes"] if n["fret"] == 5)
    pm_bass = next(n for n in b0["notes"] if n["fret"] == 0)
    assert bend_half["bendType"] == 2
    assert bend_half["bendPoints"][0][1] == 0
    assert bend_half["bendPoints"][-1][1] == 2
    assert max(p[1] for p in bend_half["bendPoints"]) == 2
    assert pm_bass["isPalmMute"] is True

    # Beat 1: full-step bend & release (bendType=4 BendRelease, 4-point curve returning to 0, peak value 4) + vibrato
    bend_full_rel = b1["notes"][0]
    assert bend_full_rel["bendType"] == 4
    assert [p[1] for p in bend_full_rel["bendPoints"]] == [0, 4, 4, 0]
    assert bend_full_rel["vibrato"] > 0

    # Beat 2: tap + slide
    assert b2["tap"] is True
    assert b2["notes"][0]["slideOutType"] > 0 or b2["notes"][0]["slideInType"] > 0

    # Beat 3: hammer-on + harmonic + dead_note
    assert any(n["isHammerPullOrigin"] for n in b3["notes"])
    assert any(n["harmonicType"] == 1 for n in b3["notes"])
    assert any(n["isDead"] for n in b3["notes"])

    # Rhythm track beat 0 has palm_mute flags
    assert all(n["isPalmMute"] for n in t_rhythm["beats"][0]["notes"])

    # 2. Export Format-1 MIDI and verify multi-track + pitch-wheel bytes
    midi_bytes = export_midi(project)
    assert midi_bytes[:4] == b"MThd"
    hdr_len, fmt, n_tracks, division = struct.unpack(">IHHH", midi_bytes[4:14])
    assert hdr_len == 6
    assert fmt == 1
    assert n_tracks == 4  # 1 tempo track + 3 guitar tracks
    assert division == 960

    pos = 14
    chunks: list[bytes] = []
    for _ in range(n_tracks):
        assert midi_bytes[pos : pos + 4] == b"MTrk"
        chunk_len = struct.unpack(">I", midi_bytes[pos + 4 : pos + 8])[0]
        chunks.append(midi_bytes[pos + 8 : pos + 8 + chunk_len])
        pos += 8 + chunk_len
    assert pos == len(midi_bytes)

    _tempo, ch_main, ch_lead, ch_rhythm = chunks
    # Distinct MIDI channels 0, 1, 2 for the 3 tracks
    assert b"\xc0" in ch_main
    assert b"\xc1" in ch_lead
    assert b"\xc2" in ch_rhythm
    # Pitch wheel events (0xE0 on main ch 0, 0xE1 on lead ch 1) including center reset (0x00, 0x40)
    assert b"\xe0" in ch_main
    assert b"\xe0\x00\x40" in ch_main
    assert b"\xe1" in ch_lead
    assert b"\xe1\x00\x40" in ch_lead


# ---------------------------------------------------------------------------
# 6. Hybrid Ensemble Fusion (Bleed Veto, Bass-Low, Lead Aux Solo, Pan/Timbre)
# ---------------------------------------------------------------------------
def test_hybrid_ensemble_bleed_veto_bass_low_solo_recovery_and_pan_timbre(tmp_path: Path) -> None:
    from app.pipeline.transcriber.ensemble import HybridEnsembleTranscriber
    from app.pipeline.transcriber.oss_backends import BasicPitchTranscriber, YourMT3Transcriber

    sr = TARGET_SAMPLE_RATE
    dur = 3.8
    n_samp = int(round(dur * sr))
    stereo = np.zeros((2, n_samp), dtype=np.float32)
    flat_c = lambda t: np.zeros_like(t)

    def _add_panned(sig: np.ndarray, start_sec: float, g_l: float, g_r: float) -> None:
        i0 = int(round(start_sec * sr))
        i1 = min(n_samp, i0 + len(sig))
        if i1 > i0:
            seg = sig[: i1 - i0]
            stereo[0, i0:i1] += seg * g_l
            stereo[1, i0:i1] += seg * g_r

    # 0.10..0.48s: left-panned Drop-D low notes (D2=38, Eb2=39)
    _add_panned(_synth_pitch_trajectory_note(38, 0.25, sr, flat_c, seed=1), 0.10, 0.90, 0.18)
    _add_panned(_synth_pitch_trajectory_note(39, 0.25, sr, flat_c, seed=2), 0.28, 0.90, 0.18)
    # 0.60..1.05s: low-level piano bleed window (weak guitar stem)
    # 1.30..1.90s: right-panned lead G4=67 with vibrato
    _add_panned(_synth_pitch_trajectory_note(67, 0.55, sr, flat_c, seed=3), 1.30, 0.18, 0.92)
    # 2.50..3.45s: dropout lead solo interval present in guitar + guitar_lead_aux (E5=76, F#5=78)
    lead_solo_1 = _synth_pitch_trajectory_note(76, 0.35, sr, flat_c, seed=4)
    lead_solo_2 = _synth_pitch_trajectory_note(78, 0.38, sr, flat_c, seed=5)
    _add_panned(lead_solo_1, 2.55, 0.25, 0.88)
    _add_panned(lead_solo_2, 2.95, 0.25, 0.88)

    guitar_wav = save_wav(tmp_path / "guitar.wav", normalize_peak(stereo, 0.90), sr)

    lead_aux_buf = np.zeros((2, n_samp), dtype=np.float32)
    _place_mono(lead_aux_buf, lead_solo_1, 2.55, sr, gain=0.90)
    _place_mono(lead_aux_buf, lead_solo_2, 2.95, sr, gain=0.90)
    lead_aux_wav = save_wav(tmp_path / "guitar_lead_aux.wav", normalize_peak(lead_aux_buf, 0.90), sr)

    env_times = np.linspace(0.0, dur, 77, dtype=np.float32)
    g_env = np.full_like(env_times, 0.18)
    p_env = np.full_like(env_times, 0.01)
    # Between 0.55s and 1.15s: keyboard bleed dominates over guitar stem
    bleed_mask = (env_times >= 0.55) & (env_times <= 1.15)
    g_env[bleed_mask] = 0.014
    p_env[bleed_mask] = 0.24
    b_env = np.where((env_times >= 0.05) & (env_times <= 0.50), 0.16, 0.02).astype(np.float32)
    env_npz = tmp_path / "stem_envelopes.npz"
    np.savez(
        env_npz,
        times=env_times,
        guitar=g_env,
        piano=p_env,
        other=np.zeros_like(env_times),
        vocals=np.zeros_like(env_times),
        bass=b_env,
        guitar_mid_hi=g_env * 0.5,
        other_mid_hi=np.zeros_like(env_times),
    )

    frame_dt = 0.010
    n_frames = int(round(dur / frame_dt)) + 5
    note_probs = np.zeros((n_frames, 88), dtype=np.float32)
    onset_probs = np.zeros((n_frames, 88), dtype=np.float32)
    contour_probs = np.zeros((n_frames, 264), dtype=np.float32)

    def _activate(midi: int, t0: float, t1: float, val: float) -> None:
        f0 = max(0, int(round(t0 / frame_dt)))
        f1 = min(n_frames, int(round(t1 / frame_dt)))
        col = midi - 21
        if 0 <= col < 88:
            note_probs[f0:f1, col] = val
            onset_probs[f0 : min(n_frames, f0 + 2), col] = val

    _activate(38, 0.10, 0.32, 0.44)
    _activate(39, 0.28, 0.48, 0.42)
    _activate(67, 1.30, 1.82, 0.80)

    ymt_mock_events = [
        RawNoteEvent(onset_sec=0.10, offset_sec=0.33, pitch_midi=38, confidence=0.82, source_program_kind="bass_low"),
        RawNoteEvent(onset_sec=0.28, offset_sec=0.49, pitch_midi=39, confidence=0.80, source_program_kind="bass_low"),
        RawNoteEvent(onset_sec=0.65, offset_sec=1.00, pitch_midi=60, confidence=0.72, source_program_kind="bleed_candidate"),
        RawNoteEvent(onset_sec=0.66, offset_sec=1.00, pitch_midi=64, confidence=0.71, source_program_kind="bleed_candidate"),
        RawNoteEvent(onset_sec=0.66, offset_sec=1.00, pitch_midi=67, confidence=0.70, source_program_kind="bleed_candidate"),
        RawNoteEvent(onset_sec=1.30, offset_sec=1.84, pitch_midi=67, confidence=0.90, source_program_kind="guitar"),
    ]

    bp_calls: list[str] = []

    def _fake_bp(wav_path, prefer_gpu=True, **kwargs):
        p = Path(wav_path)
        bp_calls.append(p.name)
        if p.name.startswith("lead_seg_"):
            # Auxiliary segment recovers solo notes E5=76 & F#5=78 (window starts ~2.20s)
            n_aux = max(40, int(round(1.6 / frame_dt)))
            aux_np = np.zeros((n_aux, 88), dtype=np.float32)
            aux_op = np.zeros((n_aux, 88), dtype=np.float32)
            aux_cp = np.zeros((n_aux, 264), dtype=np.float32)
            # Detect segment start offset directly from wave length vs end
            # lead_seg starts around core_start - 0.35s = 2.20s, so 2.55s -> ~0.35s, 2.95s -> ~0.75s
            return (
                [
                    RawNoteEvent(onset_sec=0.35, offset_sec=0.68, pitch_midi=76, confidence=0.82),
                    RawNoteEvent(onset_sec=0.75, offset_sec=1.10, pitch_midi=78, confidence=0.80),
                ],
                (aux_np, aux_op, aux_cp, frame_dt),
                "cpu",
            )
        return (
            [RawNoteEvent(onset_sec=1.30, offset_sec=1.82, pitch_midi=67, confidence=0.85)],
            (note_probs, onset_probs, contour_probs, frame_dt),
            "cpu",
        )

    with (
        patch.object(YourMT3Transcriber, "is_available", return_value=True),
        patch.object(BasicPitchTranscriber, "is_available", return_value=True),
        patch.object(YourMT3Transcriber, "transcribe", return_value=(ymt_mock_events, "cuda:0")),
        patch.object(BasicPitchTranscriber, "transcribe_with_posteriors", side_effect=_fake_bp),
    ):
        ens = HybridEnsembleTranscriber()
        fused, dev = ens.transcribe(
            guitar_wav,
            prefer_gpu=True,
            lead_aux_path=lead_aux_wav,
            stem_envelopes_path=env_npz,
        )

    assert dev == "cuda:0"
    assert any(name.startswith("lead_seg_") for name in bp_calls)
    pitches = {e.pitch_midi for e in fused}
    # 1. bass_low Drop-D notes preserved
    assert 38 in pitches and 39 in pitches
    # 2. piano bleed cluster around 0.65s vetoed
    assert not any(0.55 <= e.onset_sec <= 1.15 for e in fused if e.pitch_midi in (60, 64, 67))
    # 3. guitar core note retained and right-panned + timbre populated
    g4 = next(e for e in fused if e.pitch_midi == 67 and 1.20 <= e.onset_sec <= 1.45)
    assert g4.pan is not None and g4.pan > 0.35
    assert g4.timbre_brightness is not None and 0.0 <= g4.timbre_brightness <= 1.0
    d2 = next(e for e in fused if e.pitch_midi == 38 and e.onset_sec < 0.25)
    assert d2.pan is not None and d2.pan < -0.35
    # 4. lead_aux solo dropout recovered
    assert 76 in pitches and 78 in pitches


# ---------------------------------------------------------------------------
# 7. Multi-Track Project Router Patch & Setup Sync
# ---------------------------------------------------------------------------
def test_multitrack_router_patch_and_setup_sync(tmp_path: Path) -> None:
    from app.routers.projects import patch_project_score
    from app.routers.schemas import SelectTrackPatch, SetSetupPatch, UpdateNotePatch
    from app.storage.repository import ProjectRepository

    repo = ProjectRepository(tmp_path / "projects")
    setup = setup_from_preset("Standard", capo_fret=0, is_acoustic=False)
    anchors = _uniform_anchors(120.0, 4)

    def _make_score(note_id: str, pitch: int, string_no: int, fret: int) -> GuitarScore:
        return GuitarScore(
            setup=setup.model_copy(deep=True),
            bpm=120.0,
            time_signature=(4, 4),
            beat_anchors=anchors,
            measures=[
                ScoreMeasure(
                    index=0,
                    start_tick=0,
                    numerator=4,
                    denominator=4,
                    bpm=120.0,
                    beats=[
                        ScoreBeat(
                            start_tick=0,
                            duration_tick=1920,
                            notes=[TabNote(note_id=note_id, pitch_midi=pitch, string_number=string_no, fret=fret)],
                        )
                    ],
                )
            ],
        )

    main_sc = _make_score("main_n1", 64, 2, 5)
    lead_sc = _make_score("lead_n1", 76, 1, 12)
    rhy_sc = _make_score("rhy_n1", 40, 6, 0)

    proj = Project(
        project_id="proj_test_mt",
        title="MultiTrack Sync",
        status=ProjectStatus.READY,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        score=main_sc,
        tracks=[
            ScoreTrack(track_id="trk_main", name="Main", role=TrackRole.MAIN, score=main_sc),
            ScoreTrack(track_id="trk_lead", name="Lead", role=TrackRole.LEAD, score=lead_sc),
            ScoreTrack(track_id="trk_rhythm", name="Rhythm", role=TrackRole.RHYTHM, score=rhy_sc),
        ],
        active_track_id="trk_main",
    )
    repo.save(proj)
    req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(repository=repo)))

    # 1. SelectTrackPatch switches active track and syncs top-level score
    after_sel = patch_project_score("proj_test_mt", SelectTrackPatch(track_id="trk_lead"), req)  # type: ignore[arg-type]
    assert after_sel.active_track_id == "trk_lead"
    assert after_sel.score.measures[0].beats[0].notes[0].note_id == "lead_n1"

    # 2. UpdateNotePatch with explicit track_id edits Main track cleanly with bend/slide & user_locked
    after_upd = patch_project_score(
        "proj_test_mt",
        UpdateNotePatch(
            note_id="main_n1",
            track_id="trk_main",
            articulations=[ArticulationKind.BEND],
            bend_semitones=1.0,
            bend_release=True,
            slide_type="shift",
        ),
        req,  # type: ignore[arg-type]
    )
    main_track = next(t for t in after_upd.tracks if t.track_id == "trk_main")
    lead_track = next(t for t in after_upd.tracks if t.track_id == "trk_lead")
    m_note = main_track.score.measures[0].beats[0].notes[0]
    assert m_note.user_locked is True
    assert m_note.bend_semitones == 1.0 and m_note.bend_release is True and m_note.slide_type == "shift"
    # Active track (Lead) must stay untouched
    assert lead_track.score.measures[0].beats[0].notes[0].user_locked is False

    # 3. SetSetupPatch propagates across all tracks while preserving user_locked note fret
    drop_d = setup_from_preset("Drop D", capo_fret=0, is_acoustic=False)
    after_setup = patch_project_score(
        "proj_test_mt",
        SetSetupPatch(
            tuning_name=drop_d.tuning_name,
            open_strings_midi=drop_d.open_strings_midi,
            capo_fret=0,
            is_acoustic=False,
        ),
        req,  # type: ignore[arg-type]
    )
    for t in after_setup.tracks:
        assert t.score.setup.tuning_name == "Drop D"
    rhy_note = next(t for t in after_setup.tracks if t.track_id == "trk_rhythm").score.measures[0].beats[0].notes[0]
    assert rhy_note.pitch_midi == 40 and rhy_note.fret == 2  # E2=40 moves from fret 0 -> 2 on Drop D string 6
    main_note_after = next(t for t in after_setup.tracks if t.track_id == "trk_main").score.measures[0].beats[0].notes[0]
    assert main_note_after.user_locked is True and main_note_after.fret == 5
