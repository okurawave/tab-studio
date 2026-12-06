"""Standard deterministic 6-case benchmark suite for Tab Studio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.schema import (
    STANDARD_BASS_TUNING,
    STANDARD_GUITAR_TUNING,
    BenchmarkCase,
    ChordAnnotation,
    GroundTruthAnnotation,
    GroundTruthNote,
    derive_voicing_groups,
    open_midi_for_string,
)
from benchmarks.synth import (
    DEFAULT_SAMPLE_RATE,
    apply_overdrive_and_cab,
    compress_audio_youtube,
    normalize_stereo,
    place_mono_into_stereo,
    synthesize_hihat,
    synthesize_karplus_strong,
    synthesize_kick,
    synthesize_sine_note,
    synthesize_snare,
    write_stereo_wav,
)

STANDARD_CASE_IDS: tuple[str, ...] = (
    "sine_basic",
    "ks_clean_mono",
    "ks_arpeggio_chords",
    "ks_overdrive_power",
    "ks_band_mix",
    "youtube_compressed",
)

BASE_SEEDS: dict[str, int] = {
    "sine_basic": 1001,
    "ks_clean_mono": 2001,
    "ks_arpeggio_chords": 3001,
    "ks_overdrive_power": 4001,
    "ks_band_mix": 5001,
    "youtube_compressed": 5001,
}

PREROLL_MS = 100.0
TAIL_MS = 450.0


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    description: str
    bpm: float
    bars: int
    tags: tuple[str, ...]


STANDARD_CASE_SPECS: dict[str, CaseSpec] = {
    "sine_basic": CaseSpec(
        case_id="sine_basic",
        description="Pure sine-wave mid-register guitar melody (120 BPM, basic sanity check)",
        bpm=120.0,
        bars=2,
        tags=("synthetic", "sine", "monophonic", "sanity"),
    ),
    "ks_clean_mono": CaseSpec(
        case_id="ks_clean_mono",
        description="Karplus-Strong clean monophonic Em pentatonic riff (120 BPM, E2-G4)",
        bpm=120.0,
        bars=4,
        tags=("synthetic", "karplus-strong", "clean", "monophonic", "clean_mono"),
    ),
    "ks_arpeggio_chords": CaseSpec(
        case_id="ks_arpeggio_chords",
        description="Karplus-Strong arpeggio and 4-voice chords Em-C-G-D (100 BPM)",
        bpm=100.0,
        bars=4,
        tags=("synthetic", "karplus-strong", "clean", "polyphonic", "chords", "chords_arpeggio"),
    ),
    "ks_overdrive_power": CaseSpec(
        case_id="ks_overdrive_power",
        description="Overdriven power-chord rock riff with palm mutes (140 BPM)",
        bpm=140.0,
        bars=4,
        tags=("synthetic", "karplus-strong", "overdrive", "polyphonic", "power-chords"),
    ),
    "ks_band_mix": CaseSpec(
        case_id="ks_band_mix",
        description="Band mix with right-panned guitar, Karplus-Strong bass, and drums (120 BPM)",
        bpm=120.0,
        bars=4,
        tags=("synthetic", "karplus-strong", "band-mix", "band_mix", "polyphonic", "chords"),
    ),
    "youtube_compressed": CaseSpec(
        case_id="youtube_compressed",
        description="YouTube-equivalent low-bitrate compressed variant of ks_band_mix (Opus/AAC via ffmpeg)",
        bpm=120.0,
        bars=4,
        tags=("synthetic", "compressed", "youtube", "band-mix", "polyphonic"),
    ),
}


def _beat_ms(bpm: float) -> float:
    return 60_000.0 / bpm


def _beats_for_bars(bpm: float, bars: int, beats_per_bar: int = 4, preroll_ms: float = PREROLL_MS) -> list[float]:
    step = _beat_ms(bpm)
    return [round(preroll_ms + i * step, 4) for i in range(bars * beats_per_bar)]


def _note(
    onset_ms: float,
    duration_ms: float,
    string: int,
    fret: int,
    voice: int = 0,
    tuning: tuple[int, ...] = STANDARD_GUITAR_TUNING,
) -> GroundTruthNote:
    midi = open_midi_for_string(tuning, string) + fret
    return GroundTruthNote(
        onset_ms=round(onset_ms, 4),
        offset_ms=round(onset_ms + duration_ms, 4),
        midi=midi,
        string=string,
        fret=fret,
        voice=voice,
    )


def _bar_chords(symbols: list[str], bpm: float, preroll_ms: float = PREROLL_MS) -> list[ChordAnnotation]:
    bar_ms = _beat_ms(bpm) * 4.0
    return [
        ChordAnnotation(
            symbol=symbol,
            start_ms=round(preroll_ms + idx * bar_ms, 4),
            end_ms=round(preroll_ms + (idx + 1) * bar_ms, 4),
        )
        for idx, symbol in enumerate(symbols)
    ]


def _render_sine_basic(seed: int, sample_rate: int = DEFAULT_SAMPLE_RATE) -> tuple[np.ndarray, GroundTruthAnnotation]:
    spec = STANDARD_CASE_SPECS["sine_basic"]
    bpm = spec.bpm
    beat = _beat_ms(bpm)
    # 8 clean quarter notes in E3..G4 (above 160Hz HPF as a clean pipeline sanity check).
    pattern: list[tuple[float, float, int, int]] = [
        (0.0, 0.85, 4, 2),   # E3 (52)
        (1.0, 0.85, 3, 0),   # G3 (55)
        (2.0, 0.85, 3, 2),   # A3 (57)
        (3.0, 0.85, 2, 0),   # B3 (59)
        (4.0, 0.85, 2, 3),   # D4 (62)
        (5.0, 0.85, 1, 0),   # E4 (64)
        (6.0, 0.85, 1, 3),   # G4 (67)
        (7.0, 0.90, 1, 0),   # E4 (64)
    ]
    notes = [_note(PREROLL_MS + start * beat, dur * beat, s, f, voice=0) for start, dur, s, f in pattern]
    duration_ms = PREROLL_MS + spec.bars * 4.0 * beat + TAIL_MS
    total_samples = int(round(duration_ms / 1000.0 * sample_rate))
    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    for gt_note in notes:
        mono = synthesize_sine_note(gt_note.midi, gt_note.duration_ms / 1000.0, sample_rate=sample_rate)
        start_sample = int(round(gt_note.onset_ms / 1000.0 * sample_rate))
        place_mono_into_stereo(stereo, mono, start_sample, 0.8, 0.8)

    stereo = normalize_stereo(stereo, 0.85)
    chords = _bar_chords(["Em", "Em"], bpm)
    annotation = GroundTruthAnnotation(
        case_id=spec.case_id,
        description=spec.description,
        bpm=bpm,
        beats_ms=_beats_for_bars(bpm, spec.bars),
        duration_ms=round(total_samples / float(sample_rate) * 1000.0, 4),
        sample_rate=sample_rate,
        instrument_kind="Guitar",
        tuning_pitches=list(STANDARD_GUITAR_TUNING),
        notes=notes,
        chords=chords,
        voicing_groups=[],
        seed=seed,
        tags=list(spec.tags),
        metadata={"synthesis": "pure-sine", "preroll_ms": PREROLL_MS},
    )
    return stereo, annotation


def _render_ks_clean_mono(seed: int, sample_rate: int = DEFAULT_SAMPLE_RATE) -> tuple[np.ndarray, GroundTruthAnnotation]:
    spec = STANDARD_CASE_SPECS["ks_clean_mono"]
    bpm = spec.bpm
    beat = _beat_ms(bpm)
    rng = np.random.default_rng(seed)

    # Em pentatonic ascending & descending across all 6 strings (23 notes).
    pattern: list[tuple[float, float, int, int]] = [
        # Bar 1
        (0.0, 0.90, 6, 0),
        (1.0, 0.90, 6, 3),
        (2.0, 0.45, 5, 0),
        (2.5, 0.45, 5, 2),
        (3.0, 0.45, 4, 0),
        (3.5, 0.45, 4, 2),
        # Bar 2
        (4.0, 0.90, 3, 0),
        (5.0, 0.90, 3, 2),
        (6.0, 0.45, 2, 0),
        (6.5, 0.45, 2, 3),
        (7.0, 0.90, 1, 0),
        # Bar 3
        (8.0, 0.45, 1, 3),
        (8.5, 0.45, 1, 0),
        (9.0, 0.45, 2, 3),
        (9.5, 0.45, 2, 0),
        (10.0, 0.90, 3, 2),
        (11.0, 0.90, 3, 0),
        # Bar 4
        (12.0, 0.45, 4, 2),
        (12.5, 0.45, 4, 0),
        (13.0, 0.45, 5, 2),
        (13.5, 0.45, 5, 0),
        (14.0, 0.90, 6, 3),
        (15.0, 0.95, 6, 0),
    ]
    notes = [_note(PREROLL_MS + start * beat, dur * beat, s, f, voice=0) for start, dur, s, f in pattern]
    duration_ms = PREROLL_MS + spec.bars * 4.0 * beat + TAIL_MS
    total_samples = int(round(duration_ms / 1000.0 * sample_rate))
    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    for gt_note in notes:
        mono = synthesize_karplus_strong(
            gt_note.midi,
            gt_note.duration_ms / 1000.0,
            rng=rng,
            sample_rate=sample_rate,
            decay=0.9965,
            brightness=0.55,
            pick_position=0.22,
        )
        start_sample = int(round(gt_note.onset_ms / 1000.0 * sample_rate))
        place_mono_into_stereo(stereo, mono, start_sample, 0.75, 0.75)

    stereo = normalize_stereo(stereo, 0.90)
    chords = _bar_chords(["Em", "Em", "Em", "Em"], bpm)
    annotation = GroundTruthAnnotation(
        case_id=spec.case_id,
        description=spec.description,
        bpm=bpm,
        beats_ms=_beats_for_bars(bpm, spec.bars),
        duration_ms=round(total_samples / float(sample_rate) * 1000.0, 4),
        sample_rate=sample_rate,
        instrument_kind="Guitar",
        tuning_pitches=list(STANDARD_GUITAR_TUNING),
        notes=notes,
        chords=chords,
        voicing_groups=[],
        seed=seed,
        tags=list(spec.tags),
        metadata={"synthesis": "karplus-strong-clean", "preroll_ms": PREROLL_MS, "pan": "center"},
    )
    return stereo, annotation


def _render_ks_arpeggio_chords(
    seed: int, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> tuple[np.ndarray, GroundTruthAnnotation]:
    spec = STANDARD_CASE_SPECS["ks_arpeggio_chords"]
    bpm = spec.bpm
    beat = _beat_ms(bpm)
    rng = np.random.default_rng(seed)
    strum_ms = 6.0

    # Em - C - G - D: 4 arpeggio eighth notes + 4-voice strummed half-note chord per bar (32 notes).
    bars_spec: list[tuple[str, list[tuple[int, int]]]] = [
        ("Em", [(6, 0), (4, 2), (3, 0), (2, 0)]),
        ("C", [(5, 3), (4, 2), (3, 0), (2, 1)]),
        ("G", [(6, 3), (4, 0), (3, 0), (2, 0)]),
        ("D", [(4, 0), (3, 2), (2, 3), (1, 2)]),
    ]
    notes: list[GroundTruthNote] = []
    for bar_idx, (_symbol, positions) in enumerate(bars_spec):
        bar_start_ms = PREROLL_MS + bar_idx * 4.0 * beat
        # Beats 1-2: arpeggio eighth notes (ring slightly like open acoustic arpeggio).
        for step_idx, (string_idx, fret) in enumerate(positions):
            onset = bar_start_ms + step_idx * 0.5 * beat
            dur = 0.48 * beat
            notes.append(_note(onset, dur, string_idx, fret, voice=0))
        # Beat 3: 4-voice downstroke strummed chord held for ~1.85 beats.
        chord_onset = bar_start_ms + 2.0 * beat
        chord_dur = 1.85 * beat
        for voice_idx, (string_idx, fret) in enumerate(positions):
            onset = chord_onset + voice_idx * strum_ms
            notes.append(_note(onset, chord_dur - voice_idx * strum_ms, string_idx, fret, voice=voice_idx))

    duration_ms = PREROLL_MS + spec.bars * 4.0 * beat + TAIL_MS
    total_samples = int(round(duration_ms / 1000.0 * sample_rate))
    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    for gt_note in notes:
        mono = synthesize_karplus_strong(
            gt_note.midi,
            gt_note.duration_ms / 1000.0,
            rng=rng,
            sample_rate=sample_rate,
            decay=0.9972,
            brightness=0.52,
            pick_position=0.20,
        )
        start_sample = int(round(gt_note.onset_ms / 1000.0 * sample_rate))
        gain = 0.42 if gt_note.voice > 0 or gt_note.duration_ms > beat else 0.55
        place_mono_into_stereo(stereo, mono, start_sample, gain, gain)

    stereo = normalize_stereo(stereo, 0.90)
    chords = _bar_chords([symbol for symbol, _ in bars_spec], bpm)
    voicing_groups = derive_voicing_groups(notes, chords, strum_window_ms=35.0)
    annotation = GroundTruthAnnotation(
        case_id=spec.case_id,
        description=spec.description,
        bpm=bpm,
        beats_ms=_beats_for_bars(bpm, spec.bars),
        duration_ms=round(total_samples / float(sample_rate) * 1000.0, 4),
        sample_rate=sample_rate,
        instrument_kind="Guitar",
        tuning_pitches=list(STANDARD_GUITAR_TUNING),
        notes=notes,
        chords=chords,
        voicing_groups=voicing_groups,
        seed=seed,
        tags=list(spec.tags),
        metadata={"synthesis": "karplus-strong-clean", "strum_ms": strum_ms, "preroll_ms": PREROLL_MS},
    )
    return stereo, annotation


def _render_ks_overdrive_power(
    seed: int, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> tuple[np.ndarray, GroundTruthAnnotation]:
    spec = STANDARD_CASE_SPECS["ks_overdrive_power"]
    bpm = spec.bpm
    beat = _beat_ms(bpm)
    rng = np.random.default_rng(seed)

    # Power chords: root + fifth pairs (string, fret) x 2 voices.
    e5 = ((6, 0), (5, 2))
    g5 = ((6, 3), (5, 5))
    a5 = ((5, 0), (4, 2))
    b5 = ((5, 2), (4, 4))
    c5 = ((5, 3), (4, 5))
    d5 = ((5, 5), (4, 7))

    # 28 power-chord hits across 4 bars (56 notes total).
    hits: list[tuple[float, float, tuple[tuple[int, int], tuple[int, int]], bool]] = [
        # Bar 1: E5 x4 (alternating palm mute), G5 x2, A5 quarter
        (0.0, 0.45, e5, False),
        (0.5, 0.42, e5, True),
        (1.0, 0.45, e5, False),
        (1.5, 0.42, e5, True),
        (2.0, 0.45, g5, False),
        (2.5, 0.45, g5, False),
        (3.0, 0.90, a5, False),
        # Bar 2: A5 x4, G5 x2, E5 quarter
        (4.0, 0.45, a5, False),
        (4.5, 0.42, a5, True),
        (5.0, 0.45, a5, False),
        (5.5, 0.42, a5, True),
        (6.0, 0.45, g5, False),
        (6.5, 0.45, g5, False),
        (7.0, 0.90, e5, False),
        # Bar 3: C5 x4, D5 x3
        (8.0, 0.45, c5, False),
        (8.5, 0.42, c5, True),
        (9.0, 0.45, c5, False),
        (9.5, 0.42, c5, True),
        (10.0, 0.45, d5, False),
        (10.5, 0.45, d5, False),
        (11.0, 0.90, d5, False),
        # Bar 4: B5 x2, A5 x2, G5 x2, E5 quarter
        (12.0, 0.45, b5, False),
        (12.5, 0.45, b5, False),
        (13.0, 0.45, a5, False),
        (13.5, 0.45, a5, False),
        (14.0, 0.45, g5, False),
        (14.5, 0.45, g5, False),
        (15.0, 0.92, e5, False),
    ]

    notes: list[GroundTruthNote] = []
    duration_ms = PREROLL_MS + spec.bars * 4.0 * beat + TAIL_MS
    total_samples = int(round(duration_ms / 1000.0 * sample_rate))
    raw_mono = np.zeros(total_samples, dtype=np.float32)

    for beat_pos, beat_dur, chord_pair, palm_mute in hits:
        onset_ms = PREROLL_MS + beat_pos * beat
        dur_ms = beat_dur * beat
        for voice_idx, (string_idx, fret) in enumerate(chord_pair):
            gt_note = _note(onset_ms, dur_ms, string_idx, fret, voice=voice_idx)
            notes.append(gt_note)
            pluck = synthesize_karplus_strong(
                gt_note.midi,
                dur_ms / 1000.0,
                rng=rng,
                sample_rate=sample_rate,
                decay=0.9960,
                brightness=0.65,
                pick_position=0.16,
                palm_mute=palm_mute,
            )
            start_sample = int(round(onset_ms / 1000.0 * sample_rate))
            end_sample = min(total_samples, start_sample + len(pluck))
            if end_sample > start_sample:
                raw_mono[start_sample:end_sample] += pluck[: end_sample - start_sample] * np.float32(0.55)

    driven = apply_overdrive_and_cab(raw_mono, sample_rate=sample_rate, drive=5.0, low_hz=80.0, high_hz=4200.0)
    stereo = np.stack([driven, driven], axis=1)
    stereo = normalize_stereo(stereo, 0.90)

    chords = _bar_chords(["E5", "A5", "C5", "E5"], bpm)
    voicing_groups = derive_voicing_groups(notes, chords, strum_window_ms=20.0)
    annotation = GroundTruthAnnotation(
        case_id=spec.case_id,
        description=spec.description,
        bpm=bpm,
        beats_ms=_beats_for_bars(bpm, spec.bars),
        duration_ms=round(total_samples / float(sample_rate) * 1000.0, 4),
        sample_rate=sample_rate,
        instrument_kind="Guitar",
        tuning_pitches=list(STANDARD_GUITAR_TUNING),
        notes=notes,
        chords=chords,
        voicing_groups=voicing_groups,
        seed=seed,
        tags=list(spec.tags),
        metadata={
            "synthesis": "karplus-strong-overdrive",
            "drive": 5.0,
            "cabinet_bandpass_hz": [80.0, 4200.0],
            "preroll_ms": PREROLL_MS,
        },
    )
    return stereo, annotation


def _render_ks_band_mix(seed: int, sample_rate: int = DEFAULT_SAMPLE_RATE) -> tuple[np.ndarray, GroundTruthAnnotation]:
    spec = STANDARD_CASE_SPECS["ks_band_mix"]
    bpm = spec.bpm
    beat = _beat_ms(bpm)
    rng = np.random.default_rng(seed)
    strum_ms = 5.0

    # Guitar: Em - C - G - D, 3 arpeggio notes + 3-voice chord per bar (24 guitar notes).
    guitar_bars: list[tuple[str, list[tuple[float, float, int, int]], list[tuple[int, int]]]] = [
        ("Em", [(0.0, 0.85, 4, 2), (1.0, 0.45, 3, 0), (1.5, 0.45, 2, 0)], [(4, 2), (3, 0), (2, 0)]),
        ("C", [(0.0, 0.85, 4, 2), (1.0, 0.45, 3, 0), (1.5, 0.45, 2, 1)], [(5, 3), (4, 2), (3, 0)]),
        ("G", [(0.0, 0.85, 3, 0), (1.0, 0.45, 2, 0), (1.5, 0.45, 2, 3)], [(4, 0), (3, 0), (2, 0)]),
        ("D", [(0.0, 0.85, 3, 2), (1.0, 0.45, 2, 3), (1.5, 0.45, 1, 2)], [(4, 0), (3, 2), (2, 3)]),
    ]
    # Bass: 4 quarter notes per bar (16 notes total) on 4-string standard bass.
    bass_bars: list[list[tuple[int, int]]] = [
        [(4, 0), (4, 0), (3, 2), (4, 0)],   # Em: E1, E1, B1, E1
        [(3, 3), (3, 3), (2, 5), (3, 3)],   # C:  C2, C2, G2, C2
        [(4, 3), (4, 3), (3, 5), (4, 3)],   # G:  G1, G1, D2, G1
        [(3, 5), (3, 5), (2, 7), (3, 5)],   # D:  D2, D2, A2, D2
    ]

    duration_ms = PREROLL_MS + spec.bars * 4.0 * beat + TAIL_MS
    total_samples = int(round(duration_ms / 1000.0 * sample_rate))

    guitar_mono = np.zeros(total_samples, dtype=np.float32)
    guitar_notes: list[GroundTruthNote] = []
    for bar_idx, (_symbol, singles, chord_pos) in enumerate(guitar_bars):
        bar_start_ms = PREROLL_MS + bar_idx * 4.0 * beat
        for beat_off, beat_dur, string_idx, fret in singles:
            gt_note = _note(bar_start_ms + beat_off * beat, beat_dur * beat, string_idx, fret, voice=0)
            guitar_notes.append(gt_note)
            pluck = synthesize_karplus_strong(
                gt_note.midi,
                gt_note.duration_ms / 1000.0,
                rng=rng,
                sample_rate=sample_rate,
                decay=0.9968,
                brightness=0.58,
                pick_position=0.20,
            )
            start_sample = int(round(gt_note.onset_ms / 1000.0 * sample_rate))
            end_sample = min(total_samples, start_sample + len(pluck))
            if end_sample > start_sample:
                guitar_mono[start_sample:end_sample] += pluck[: end_sample - start_sample] * np.float32(0.60)
        chord_onset = bar_start_ms + 2.0 * beat
        chord_dur = 1.80 * beat
        for voice_idx, (string_idx, fret) in enumerate(chord_pos):
            onset = chord_onset + voice_idx * strum_ms
            gt_note = _note(onset, chord_dur - voice_idx * strum_ms, string_idx, fret, voice=voice_idx)
            guitar_notes.append(gt_note)
            pluck = synthesize_karplus_strong(
                gt_note.midi,
                gt_note.duration_ms / 1000.0,
                rng=rng,
                sample_rate=sample_rate,
                decay=0.9970,
                brightness=0.55,
                pick_position=0.20,
            )
            start_sample = int(round(gt_note.onset_ms / 1000.0 * sample_rate))
            end_sample = min(total_samples, start_sample + len(pluck))
            if end_sample > start_sample:
                guitar_mono[start_sample:end_sample] += pluck[: end_sample - start_sample] * np.float32(0.42)

    guitar_processed = apply_overdrive_and_cab(
        guitar_mono, sample_rate=sample_rate, drive=1.8, low_hz=80.0, high_hz=4800.0
    )

    stereo = np.zeros((total_samples, 2), dtype=np.float32)
    # Right-panned guitar (L=0.35, R=0.80)
    place_mono_into_stereo(stereo, guitar_processed, 0, 0.35, 0.80)

    # Centered Karplus-Strong bass
    bass_notes: list[GroundTruthNote] = []
    for bar_idx, bar_pattern in enumerate(bass_bars):
        bar_start_ms = PREROLL_MS + bar_idx * 4.0 * beat
        for beat_idx, (string_idx, fret) in enumerate(bar_pattern):
            onset = bar_start_ms + beat_idx * beat
            dur = 0.82 * beat
            gt_bass = _note(onset, dur, string_idx, fret, voice=0, tuning=STANDARD_BASS_TUNING)
            bass_notes.append(gt_bass)
            pluck = synthesize_karplus_strong(
                gt_bass.midi,
                dur / 1000.0,
                rng=rng,
                sample_rate=sample_rate,
                decay=0.9975,
                brightness=0.35,
                pick_position=0.28,
            )
            start_sample = int(round(onset / 1000.0 * sample_rate))
            place_mono_into_stereo(stereo, pluck, start_sample, 0.36, 0.36)

    # Drums: kick on 1 & 3, snare on 2 & 4, eighth-note hi-hat
    for beat_idx in range(spec.bars * 4):
        onset_ms = PREROLL_MS + beat_idx * beat
        start_sample = int(round(onset_ms / 1000.0 * sample_rate))
        pos = beat_idx % 4
        if pos in (0, 2):
            accent = 1.15 if pos == 0 else 1.0
            place_mono_into_stereo(stereo, synthesize_kick(sample_rate, rng) * np.float32(accent), start_sample, 0.36, 0.36)
        if pos in (1, 3):
            place_mono_into_stereo(stereo, synthesize_snare(sample_rate, rng), start_sample, 0.24, 0.28)
        for sub in range(2):
            hat_sample = int(round((onset_ms + sub * 0.5 * beat) / 1000.0 * sample_rate))
            vel = 0.52 if sub == 0 else 0.34
            place_mono_into_stereo(stereo, synthesize_hihat(sample_rate, rng) * np.float32(vel), hat_sample, 0.14, 0.10)

    stereo = normalize_stereo(stereo, 0.90)
    chords = _bar_chords([symbol for symbol, _, _ in guitar_bars], bpm)
    voicing_groups = derive_voicing_groups(guitar_notes, chords, strum_window_ms=30.0)
    annotation = GroundTruthAnnotation(
        case_id=spec.case_id,
        description=spec.description,
        bpm=bpm,
        beats_ms=_beats_for_bars(bpm, spec.bars),
        duration_ms=round(total_samples / float(sample_rate) * 1000.0, 4),
        sample_rate=sample_rate,
        instrument_kind="Guitar",
        tuning_pitches=list(STANDARD_GUITAR_TUNING),
        notes=guitar_notes,
        chords=chords,
        voicing_groups=voicing_groups,
        seed=seed,
        tags=list(spec.tags),
        metadata={
            "synthesis": "karplus-strong-band-mix",
            "guitar_pan": {"left": 0.35, "right": 0.80},
            "guitar_drive": 1.8,
            "preroll_ms": PREROLL_MS,
            "companion_tracks": {
                "bass": {
                    "instrument_kind": "Bass",
                    "tuning_pitches": list(STANDARD_BASS_TUNING),
                    "notes": [n.to_dict() for n in bass_notes],
                }
            },
        },
    )
    return stereo, annotation


def generate_standard_case(
    case_id: str,
    audio_dir: Path,
    *,
    seed_offset: int = 0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    youtube_codec: str = "opus",
    youtube_bitrate: str = "96k",
) -> BenchmarkCase:
    """Generate one standard benchmark case deterministically into ``audio_dir``."""
    if case_id not in STANDARD_CASE_SPECS:
        raise ValueError(f"Unknown standard benchmark case '{case_id}'. Expected one of: {', '.join(STANDARD_CASE_IDS)}")

    seed = BASE_SEEDS[case_id] + int(seed_offset)
    audio_dir.mkdir(parents=True, exist_ok=True)

    if case_id == "youtube_compressed":
        source_stereo, base_gt = _render_ks_band_mix(seed=seed, sample_rate=sample_rate)
        source_wav = audio_dir / "youtube_compressed_source.wav"
        write_stereo_wav(source_wav, source_stereo, sample_rate=sample_rate)
        compressed_path, mime_type, skip_reason, details = compress_audio_youtube(
            source_wav,
            audio_dir,
            stem_name="youtube_compressed",
            codec=youtube_codec,
            bitrate=youtube_bitrate,
        )
        spec = STANDARD_CASE_SPECS["youtube_compressed"]
        gt = GroundTruthAnnotation(
            case_id=spec.case_id,
            description=spec.description,
            bpm=base_gt.bpm,
            beats_ms=list(base_gt.beats_ms),
            duration_ms=base_gt.duration_ms,
            sample_rate=base_gt.sample_rate,
            instrument_kind=base_gt.instrument_kind,
            tuning_pitches=list(base_gt.tuning_pitches),
            time_signature=base_gt.time_signature,
            notes=list(base_gt.notes),
            chords=list(base_gt.chords),
            voicing_groups=list(base_gt.voicing_groups),
            seed=seed,
            tags=list(spec.tags),
            metadata={
                **base_gt.metadata,
                "source_case": "ks_band_mix",
                "compression": details,
            },
        )
        if compressed_path is None:
            return BenchmarkCase(
                case_id=spec.case_id,
                ground_truth=gt,
                audio_path=None,
                audio_mime_type=mime_type or "application/octet-stream",
                status="skipped",
                skip_reason=skip_reason,
                metadata={"compression": details},
            )
        return BenchmarkCase(
            case_id=spec.case_id,
            ground_truth=gt,
            audio_path=compressed_path,
            audio_mime_type=mime_type or "audio/ogg",
            status="ready",
            metadata={"compression": details},
        )

    renderers: dict[str, Any] = {
        "sine_basic": _render_sine_basic,
        "ks_clean_mono": _render_ks_clean_mono,
        "ks_arpeggio_chords": _render_ks_arpeggio_chords,
        "ks_overdrive_power": _render_ks_overdrive_power,
        "ks_band_mix": _render_ks_band_mix,
    }
    stereo, gt = renderers[case_id](seed=seed, sample_rate=sample_rate)
    wav_path = audio_dir / f"{case_id}.wav"
    write_stereo_wav(wav_path, stereo, sample_rate=sample_rate)
    return BenchmarkCase(
        case_id=case_id,
        ground_truth=gt,
        audio_path=wav_path,
        audio_mime_type="audio/wav",
        status="ready",
    )
