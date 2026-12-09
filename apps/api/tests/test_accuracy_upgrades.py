"""Permanent regression tests for Tab Studio accuracy upgrades.

Covers:
1. Downbeat alignment with leading silence vs real pickup anacrusis (`rhythm_chords.py`).
2. Soft music-theory priors & overtone ghost suppression (`music_theory.py`, `quantizer.py`):
   - 100% preservation of high-confidence blues/jazz chromatic passing tones & blue notes.
   - Local sliding-window modulation tracking.
   - Simultaneous overtone ghost suppression (+12/+19/+24) while preserving balanced rock
     octave chords and 3-note power chords.
   - Dotted-8th/8th syncopation and fast 16th-note run preservation.
3. Biomechanical guitar fingering (`fingering.py`):
   - Wound-string (4-6) high-fret penalty vs electric treble solo (12-20f on strings 1-3) preservation.
   - Acoustic body-joint penalty and open-string arpeggio anchor continuity against single-note outliers.
   - Universal idiom voicing bonuses: Standard/Drop-D power chords, 1-string-skip octave chords,
     adjacent-string double-stops.
   - Robust `rank_capo_and_tunings` immune to low-confidence ghost outliers.
   - `user_locked` invariance.
4. Transcriber adapters (`oss_backends.py`, `transcriber/__init__.py`):
   - `GuitarDSPTranscriber` harmonic overtone suppression on clean low-register arpeggios.
   - Mocked `BasicPitchTranscriber` & `YourMT3Transcriber` adapter contract tests + live smoke test.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from app.domain.models import (
    PPQ,
    BeatAnchor,
    ChordSymbol,
    FingeringMode,
    GuitarStyleHint,
    InstrumentSetup,
    RawNoteEvent,
)
from app.domain.tunings import midi_for_position, setup_from_preset
from app.pipeline.demo import _mix_into, _synth_guitar_pluck, synthesize_guitar_demo
from app.pipeline.dsp import TARGET_SAMPLE_RATE, normalize_peak, save_wav
from app.pipeline.fingering import rank_capo_and_tunings, shift_note_string, solve_fingering
from app.pipeline.music_theory import (
    apply_soft_theory_priors,
    estimate_global_key,
    estimate_local_keys,
    get_local_key_at,
    suppress_overtone_ghosts,
)
from app.pipeline.quantizer import quantize_raw_notes
from app.pipeline.rhythm_chords import (
    _beats_to_anchors,
    analyze_rhythm_and_chords,
    build_adjusted_beat_anchors,
    ms_to_tick,
    tick_to_ms,
)
from app.pipeline.transcriber import (
    BasicPitchTranscriber,
    GuitarDSPTranscriber,
    YourMT3Transcriber,
    get_transcriber,
    list_transcribers,
)


def _uniform_anchors(bpm: float = 120.0, num_beats: int = 16, start_ms: float = 0.0) -> list[BeatAnchor]:
    ms_per_beat = 60000.0 / bpm
    return [BeatAnchor(tick=i * PPQ, time_ms=round(start_ms + i * ms_per_beat, 3)) for i in range(num_beats + 1)]


def _synth_chord_pulse(
    sr: int,
    bpm: float,
    lead_sec: float,
    with_pickup: bool = False,
    num_bars: int = 4,
) -> np.ndarray:
    beat_sec = 60.0 / bpm
    total_sec = lead_sec + num_bars * 4 * beat_sec + 0.5
    buf = np.zeros((2, int(round(total_sec * sr))), dtype=np.float32)
    if with_pickup:
        pickup_t = max(0.05, lead_sec - beat_sec)
        for p in (59, 64):
            pluck = _synth_guitar_pluck(p, 0.40, sr, velocity=0.72, acoustic=False)
            _mix_into(buf, pluck, int(round(pickup_t * sr)), pan=0.0)
    chords_seq = [[40, 47, 52, 55], [48, 52, 55, 60], [43, 47, 50, 55], [50, 54, 57, 62]]
    for bar in range(num_bars):
        chord = chords_seq[bar % len(chords_seq)]
        for beat in range(4):
            t = lead_sec + (bar * 4 + beat) * beat_sec
            vel = 0.85 if beat == 0 else 0.52
            notes = chord if beat == 0 else chord[:2]
            for p in notes:
                pluck = _synth_guitar_pluck(p, 0.38, sr, velocity=vel / np.sqrt(len(notes)), acoustic=False)
                _mix_into(buf, pluck, int(round(t * sr)), pan=0.0)
    return normalize_peak(buf, peak=0.90)


# ---------------------------------------------------------------------------
# 1. Downbeat Alignment (Leading Silence vs Real Pickup Anacrusis)
# ---------------------------------------------------------------------------
def test_downbeat_alignment_leading_silence_vs_pickup(tmp_path: Path) -> None:
    sr = TARGET_SAMPLE_RATE
    bpm = 120.0
    beat_sec = 0.5

    # Case A: 0.90s leading silence -> Measure 1 Beat 1 must stay near 900ms (no bogus backfill)
    audio_sil = _synth_chord_pulse(sr, bpm, lead_sec=0.90, with_pickup=False)
    mono_sil = np.mean(audio_sil, axis=0)
    beat_grid = np.arange(0.90, 0.90 + 16 * beat_sec, beat_sec)
    anchors_sil = _beats_to_anchors(
        beat_grid,
        duration_sec=len(mono_sil) / sr,
        bpm=bpm,
        mono=mono_sil,
        sr=sr,
        first_downbeat_sec=0.90,
        time_signature=(4, 4),
    )
    assert anchors_sil[0].tick == 0
    assert abs(anchors_sil[0].time_ms - 900.0) <= 5.0
    # Non-zero first anchor roundtrips cleanly through ms_to_tick / tick_to_ms
    assert ms_to_tick(900.0, anchors_sil, bpm=bpm) == 0
    assert ms_to_tick(1400.0, anchors_sil, bpm=bpm) == PPQ
    assert abs(tick_to_ms(PPQ, anchors_sil, bpm=bpm) - 1400.0) < 1.0

    # End-to-end offline (librosa/DSP) rhythm+chords check: no bogus chords in leading silence
    wav_sil = save_wav(tmp_path / "lead_silence.wav", audio_sil, sr)
    res_sil = analyze_rhythm_and_chords(wav_sil, prefer_gpu=False, allow_beat_this=False)
    assert abs(res_sil.beat_anchors[0].time_ms - 900.0) <= 120.0
    silence_chords = [
        c for c in res_sil.chords if tick_to_ms(c.tick, res_sil.beat_anchors, bpm=res_sil.bpm) < 800.0
    ]
    assert silence_chords == []

    # Case B: Real 1-beat pickup at 0.50s before M1 downbeat at 1.00s -> preserves exact bar phase
    audio_pku = _synth_chord_pulse(sr, bpm, lead_sec=1.00, with_pickup=True)
    mono_pku = np.mean(audio_pku, axis=0)
    beat_grid_pku = np.arange(0.50, 1.00 + 16 * beat_sec, beat_sec)
    anchors_pku = _beats_to_anchors(
        beat_grid_pku,
        duration_sec=len(mono_pku) / sr,
        bpm=bpm,
        mono=mono_pku,
        sr=sr,
        first_downbeat_sec=1.00,
        time_signature=(4, 4),
    )
    pickup_tick = ms_to_tick(500.0, anchors_pku, bpm=bpm)
    downbeat_tick = ms_to_tick(1000.0, anchors_pku, bpm=bpm)
    assert pickup_tick < downbeat_tick
    assert downbeat_tick % (4 * PPQ) == 0
    # build_adjusted_beat_anchors must preserve pickup slope cleanly
    adj, _ = build_adjusted_beat_anchors(anchors_pku, base_bpm=bpm)
    assert ms_to_tick(1000.0, adj, bpm=bpm) == downbeat_tick


# ---------------------------------------------------------------------------
# 2. Soft Music-Theory Priors & Quantizer Polish
# ---------------------------------------------------------------------------
def test_soft_theory_preserves_high_conf_blues_jazz_chromatics_and_filters_overtone_ghosts() -> None:
    chords = [
        ChordSymbol(tick=0, label="A7", root_pc=9, quality="7"),
        ChordSymbol(tick=3840, label="D7", root_pc=2, quality="7"),
    ]
    anchors = _uniform_anchors(120.0, 12)

    # High-confidence blues/jazz line with chromatic passing tones & tritone blue notes
    real_notes = [
        RawNoteEvent(onset_sec=0.00, offset_sec=0.22, pitch_midi=57, confidence=0.88),
        RawNoteEvent(onset_sec=0.25, offset_sec=0.47, pitch_midi=60, confidence=0.86),
        RawNoteEvent(onset_sec=0.50, offset_sec=0.72, pitch_midi=61, confidence=0.85, articulation_hint="hammer_on"),
        RawNoteEvent(onset_sec=0.75, offset_sec=0.97, pitch_midi=62, confidence=0.87),
        RawNoteEvent(onset_sec=1.00, offset_sec=1.22, pitch_midi=63, confidence=0.82, articulation_hint="bend"),
        RawNoteEvent(onset_sec=1.25, offset_sec=1.47, pitch_midi=64, confidence=0.90),
        RawNoteEvent(onset_sec=2.00, offset_sec=2.22, pitch_midi=65, confidence=0.76),  # chromatic F natural over D7
        RawNoteEvent(onset_sec=2.25, offset_sec=2.47, pitch_midi=58, confidence=0.72),  # jazz b9 Bb passing
        RawNoteEvent(onset_sec=2.50, offset_sec=2.95, pitch_midi=57, confidence=0.90),
    ]
    # Simultaneous low-confidence overtone ghosts (+12, +19, +24)
    overtone_ghosts = [
        RawNoteEvent(onset_sec=0.00, offset_sec=0.20, pitch_midi=57 + 19, confidence=0.24),
        RawNoteEvent(onset_sec=0.00, offset_sec=0.20, pitch_midi=57 + 24, confidence=0.20),
        RawNoteEvent(onset_sec=1.25, offset_sec=1.45, pitch_midi=64 + 12, confidence=0.25),
        RawNoteEvent(onset_sec=2.50, offset_sec=2.85, pitch_midi=57 + 19, confidence=0.22),
    ]

    score = quantize_raw_notes(real_notes + overtone_ghosts, anchors, bpm=120.0, chords=chords)
    surviving = [
        (tick_to_ms(b.start_tick, score.beat_anchors, bpm=score.bpm) / 1000.0, n.pitch_midi)
        for m in score.measures
        for b in m.beats
        if not b.is_rest
        for n in b.notes
        if not n.tied_from_prev
    ]

    # 100% of high-confidence real notes (including chromatic Eb, C#, F, Bb) MUST survive exact pitch
    for rn in real_notes:
        assert any(abs(t - rn.onset_sec) <= 0.08 and p == rn.pitch_midi for t, p in surviving), (
            f"Lost high-confidence note MIDI {rn.pitch_midi} at {rn.onset_sec}s"
        )

    # All low-confidence simultaneous overtone ghosts MUST be suppressed
    for gh in overtone_ghosts:
        assert not any(abs(t - gh.onset_sec) <= 0.08 and p == gh.pitch_midi for t, p in surviving), (
            f"Overtone ghost MIDI {gh.pitch_midi} at {gh.onset_sec}s was not suppressed"
        )


def test_overtone_suppression_preserves_balanced_octave_and_power_chords() -> None:
    # Balanced rock octave chord (A3 + A4) and 3-note power chord (E2 + B2 + E3) MUST survive intact
    events = [
        RawNoteEvent(onset_sec=0.0, offset_sec=0.45, pitch_midi=57, confidence=0.90),
        RawNoteEvent(onset_sec=0.0, offset_sec=0.45, pitch_midi=69, confidence=0.84),
        RawNoteEvent(onset_sec=0.5, offset_sec=0.95, pitch_midi=40, confidence=0.92),
        RawNoteEvent(onset_sec=0.5, offset_sec=0.95, pitch_midi=47, confidence=0.88),
        RawNoteEvent(onset_sec=0.5, offset_sec=0.95, pitch_midi=52, confidence=0.85),
    ]
    kept = suppress_overtone_ghosts(events)
    assert [(e.onset_sec, e.pitch_midi) for e in kept] == [(e.onset_sec, e.pitch_midi) for e in events]


def test_local_key_tracks_modulation_and_quantizer_preserves_syncopation() -> None:
    # 12s in C major followed by 12s in F# major
    c_maj = [48, 52, 55, 60, 64, 67, 50, 53, 57, 59]
    fs_maj = [42, 46, 49, 54, 58, 61, 44, 47, 51, 53]
    notes: list[RawNoteEvent] = []
    for i in range(24):
        p = c_maj[i % len(c_maj)]
        notes.append(RawNoteEvent(onset_sec=i * 0.5, offset_sec=i * 0.5 + 0.4, pitch_midi=p, confidence=0.9))
    for i in range(24):
        p = fs_maj[i % len(fs_maj)]
        t = 12.0 + i * 0.5
        notes.append(RawNoteEvent(onset_sec=t, offset_sec=t + 0.4, pitch_midi=p, confidence=0.9))

    gkey = estimate_global_key(notes)
    lkeys = estimate_local_keys(notes, window_sec=10.0, hop_sec=3.0)
    k_early = get_local_key_at(4.0, lkeys, gkey)
    k_late = get_local_key_at(20.0, lkeys, gkey)
    assert k_early.tonic_pc == 0 and k_early.mode == "major"
    assert k_late.tonic_pc == 6 and k_late.mode == "major"

    # Dotted-8th / 8th syncopation (720+720+480+720+720+480 = 3840) at 137 BPM
    bpm = 137.0
    beat_sec = 60.0 / bpm
    offsets_beats = [0.0, 0.75, 1.5, 2.0, 2.75, 3.5]
    durs_beats = [0.75, 0.75, 0.5, 0.75, 0.75, 0.5]
    pitches = [48, 63, 56, 56, 58, 56]
    sync_raw = [
        RawNoteEvent(
            onset_sec=ob * beat_sec,
            offset_sec=(ob + db - 0.05) * beat_sec,
            pitch_midi=p,
            confidence=0.92,
        )
        for ob, db, p in zip(offsets_beats, durs_beats, pitches)
    ]
    sc = quantize_raw_notes(sync_raw, _uniform_anchors(bpm, 8), bpm=bpm)
    non_rest = [b for b in sc.measures[0].beats if not b.is_rest]
    assert [b.start_tick for b in non_rest] == [0, 720, 1440, 1920, 2640, 3360]
    assert [b.duration_tick for b in non_rest] == [720, 720, 480, 720, 720, 480]


# ---------------------------------------------------------------------------
# 3. Guitar Fingering: Wound Penalty vs Treble Solo, Idioms, Anchors, Ranking
# ---------------------------------------------------------------------------
def test_wound_string_penalty_vs_high_treble_lead_solo_preservation() -> None:
    setup = setup_from_preset("Standard", capo_fret=0, is_acoustic=False)

    # A) Low-position open arpeggio with a single outlier high note (E5=76) must NOT yank
    #    surrounding notes onto wound strings >12f!
    arp_pitches = [40, 52, 55, 59, 64, 76, 59, 55, 52, 40, 55, 64]
    raw_arp = [
        RawNoteEvent(onset_sec=i * 0.25, offset_sec=i * 0.25 + 0.22, pitch_midi=p, confidence=0.92)
        for i, p in enumerate(arp_pitches)
    ]
    solved_arp = solve_fingering(quantize_raw_notes(raw_arp, _uniform_anchors(120.0, 8), bpm=120.0, setup=setup), setup)
    arp_notes = [n for m in solved_arp.measures for b in m.beats if not b.is_rest for n in b.notes if not n.tied_from_prev]
    assert all(not (n.string_number >= 4 and n.fret > 7) for n in arp_notes)
    non_outlier = [n for n in arp_notes if n.pitch_midi != 76]
    assert max(n.fret for n in non_outlier) <= 5

    # B) High-register electric lead solo (frets 12-19 on strings 1-3) MUST stay in high box on strings 1-3!
    solo_pitches = [67, 70, 71, 74, 76, 79, 81, 83, 81, 79, 76, 74, 71, 69, 67, 71]
    raw_solo = [
        RawNoteEvent(onset_sec=i * 0.25, offset_sec=i * 0.25 + 0.22, pitch_midi=p, confidence=0.92)
        for i, p in enumerate(solo_pitches)
    ]
    solved_solo = solve_fingering(quantize_raw_notes(raw_solo, _uniform_anchors(120.0, 10), bpm=120.0, setup=setup), setup)
    solo_notes = [n for m in solved_solo.measures for b in m.beats if not b.is_rest for n in b.notes if not n.tied_from_prev]
    assert len(solo_notes) == len(solo_pitches)
    assert all(n.string_number <= 3 for n in solo_notes)
    in_high_box = sum(1 for n in solo_notes if 11 <= n.fret <= 20)
    assert in_high_box >= len(solo_notes) - 1
    assert all(midi_for_position(setup.open_strings_midi, n.string_number, n.fret, 0) == n.pitch_midi for n in solo_notes)


def test_guitar_idiom_voicings_power_octave_and_double_stops() -> None:
    # 1. Standard / Half-Step Down 3-note power chords (F5 & G5) -> (6,5,4) with +0,+2,+2 frets
    hsd = setup_from_preset("Half-Step Down", capo_fret=0, is_acoustic=False)
    pc_raw = [
        RawNoteEvent(onset_sec=0.0, offset_sec=0.45, pitch_midi=p, confidence=0.92) for p in (41, 48, 53)
    ] + [
        RawNoteEvent(onset_sec=0.5, offset_sec=0.95, pitch_midi=p, confidence=0.92) for p in (43, 50, 55)
    ]
    sc_pc = solve_fingering(quantize_raw_notes(pc_raw, _uniform_anchors(120.0, 6), bpm=120.0, setup=hsd), hsd)
    pc_beats = [b for m in sc_pc.measures for b in m.beats if not b.is_rest and len(b.notes) == 3]
    assert len(pc_beats) == 2
    for b in pc_beats:
        by_s = sorted(b.notes, key=lambda n: -n.string_number)
        assert [n.string_number for n in by_s] == [6, 5, 4]
        assert by_s[1].fret - by_s[0].fret == 2 and by_s[2].fret - by_s[0].fret == 2

    # 2. Drop-D barred power chords (D5, F5, G5) + 1-string-skip octave chords
    drop_d = setup_from_preset("Drop D", capo_fret=0, is_acoustic=False)
    dd_raw = (
        [RawNoteEvent(onset_sec=0.0, offset_sec=0.42, pitch_midi=p, confidence=0.92) for p in (38, 45, 50)]
        + [RawNoteEvent(onset_sec=0.5, offset_sec=0.92, pitch_midi=p, confidence=0.92) for p in (41, 48, 53)]
        + [RawNoteEvent(onset_sec=1.0, offset_sec=1.42, pitch_midi=p, confidence=0.92) for p in (43, 50, 55)]
        + [RawNoteEvent(onset_sec=2.0, offset_sec=2.42, pitch_midi=p, confidence=0.92) for p in (48, 60)]
        + [RawNoteEvent(onset_sec=2.5, offset_sec=2.92, pitch_midi=p, confidence=0.92) for p in (50, 62)]
        + [RawNoteEvent(onset_sec=3.0, offset_sec=3.42, pitch_midi=p, confidence=0.92) for p in (52, 64)]
    )
    sc_dd = solve_fingering(quantize_raw_notes(dd_raw, _uniform_anchors(120.0, 10), bpm=120.0, setup=drop_d), drop_d)
    for b in [b for b in sc_dd.measures[0].beats if not b.is_rest and len(b.notes) == 3]:
        by_s = sorted(b.notes, key=lambda n: -n.string_number)
        assert [n.string_number for n in by_s] == [6, 5, 4]
        assert len({n.fret for n in by_s}) == 1  # 1-finger Drop-D barre!
    oct_beats = [b for b in sc_dd.measures[1].beats if not b.is_rest and len(b.notes) == 2]
    assert len(oct_beats) == 3
    for b in oct_beats:
        lo, hi = sorted(b.notes, key=lambda n: n.pitch_midi)
        assert lo.string_number - hi.string_number == 2  # 1-string skip!
        assert hi.fret - lo.fret in (2, 3)

    # 3. Adjacent-string double-stops (3rds/4ths) choose adjacent strings with small fret delta <= 2
    ds_raw = [
        RawNoteEvent(onset_sec=i * 0.5, offset_sec=i * 0.5 + 0.4, pitch_midi=p, confidence=0.9)
        for i, pair in enumerate([(61, 65), (63, 67), (65, 68), (67, 70)])
        for p in pair
    ]
    sc_ds = solve_fingering(quantize_raw_notes(ds_raw, _uniform_anchors(120.0, 8), bpm=120.0, setup=hsd), hsd)
    ds_beats = [b for m in sc_ds.measures for b in m.beats if not b.is_rest and len(b.notes) == 2]
    assert len(ds_beats) == 4
    for b in ds_beats:
        assert abs(b.notes[0].string_number - b.notes[1].string_number) == 1
        assert abs(b.notes[0].fret - b.notes[1].fret) <= 2


def test_rank_capo_and_tunings_robust_to_low_conf_ghost_outliers() -> None:
    # Genuine Standard tuning song in E minor with 2 low-confidence bass-bleed ghosts (MIDI 38)
    # and high overtone ghosts (MIDI 86): Standard Capo 0 MUST still beat Drop D / Whole-Step Down!
    std_notes = [
        RawNoteEvent(onset_sec=i * 0.25, offset_sec=i * 0.25 + 0.22, pitch_midi=p, confidence=0.92)
        for i, p in enumerate([40, 47, 52, 55, 59, 64, 40, 52, 55, 59, 45, 52, 57, 60, 64, 40])
    ] + [
        RawNoteEvent(onset_sec=0.10, offset_sec=0.25, pitch_midi=38, confidence=0.22),
        RawNoteEvent(onset_sec=1.10, offset_sec=1.25, pitch_midi=38, confidence=0.25),
        RawNoteEvent(onset_sec=2.10, offset_sec=2.25, pitch_midi=86, confidence=0.24),
    ]
    chords = [
        ChordSymbol(tick=0, label="Em", root_pc=4, quality="m"),
        ChordSymbol(tick=3840, label="Am", root_pc=9, quality="m"),
    ]
    ranked = rank_capo_and_tunings(std_notes, chords=chords, is_acoustic=False)
    assert ranked[0].tuning_name == "Standard" and ranked[0].capo_fret == 0


# ---------------------------------------------------------------------------
# 4. Transcriber Adapters (DSP Overtone Suppression + Mocked Neural + Live Smoke)
# ---------------------------------------------------------------------------
def test_guitar_dsp_suppresses_overtones_on_clean_low_arpeggio(tmp_path: Path) -> None:
    # Synthesize a clean low-register guitar arpeggio (MIDI 48, 56, 58, 63 — all <= 63)
    sr = TARGET_SAMPLE_RATE
    pitches = [48, 63, 56, 56, 58, 56, 49, 56, 63, 56, 58, 56]
    buf = np.zeros((2, int(round(5.0 * sr))), dtype=np.float32)
    for i, p in enumerate(pitches):
        pluck = _synth_guitar_pluck(p, 0.35, sr, velocity=0.75, acoustic=False)
        _mix_into(buf, pluck, int(round((0.1 + i * 0.36) * sr)), pan=0.0)
    wav_path = save_wav(tmp_path / "clean_arp.wav", normalize_peak(buf, 0.90), sr)

    dsp = GuitarDSPTranscriber()
    events, dev = dsp.transcribe(wav_path, prefer_gpu=False)
    assert dev == "cpu"
    assert len(events) >= 6
    pred_pitches = {e.pitch_midi for e in events}
    # Must recall the core fundamentals
    assert len(pred_pitches & {48, 49, 56, 58, 63}) >= 4
    # Overtone hallucinations (pitch >= 75) must stay minimal (< 15% of notes)
    overtones = [e for e in events if e.pitch_midi >= 75]
    assert len(overtones) / max(1, len(events)) < 0.15


def test_basic_pitch_adapter_mocked_contract(tmp_path: Path) -> None:
    audio, sr, _ = synthesize_guitar_demo(GuitarStyleHint.SOLO_GUITAR)
    wav_path = save_wav(tmp_path / "bp_mock.wav", audio[:, : sr], sr)

    # Synthetic predict() output: (start, end, pitch, amp, pitch_bends)
    fake_note_events = [
        (0.00, 0.30, 57, 0.85, [0.0, 0.2]),           # valid A3
        (0.32, 0.55, 57, 0.60, None),                 # decaying sustain fragment (gap 20ms, lower conf) -> merges!
        (0.60, 0.90, 64, 0.88, [0.0, 0.8, 2.0, 1.5]), # valid E4 with bend span >= 1.5 -> articulation_hint="bend"
        (0.60, 0.85, 64 + 19, 0.40, None),            # weak co-onset +19 overtone ghost -> suppressed!
        (1.00, 1.02, 67, 0.80, None),                 # too short (< 45ms) -> dropped
        (1.10, 1.40, 30, 0.90, None),                 # below guitar range (< 38) -> dropped
        (1.20, 1.50, 95, 0.90, None),                 # above guitar range (> 88) -> dropped
    ]

    bp = BasicPitchTranscriber()
    assert bp.preferred_device() == "cpu"
    with (
        patch.object(bp, "_get_cached_model", return_value=object()),
        patch("basic_pitch.inference.predict", return_value=(None, None, fake_note_events)),
    ):
        events, dev = bp.transcribe(wav_path, prefer_gpu=True)

    assert dev == "cpu"
    assert len(events) == 2
    # Merged sustain A3 spans 0.00..0.55
    assert events[0].pitch_midi == 57
    assert events[0].onset_sec == pytest.approx(0.0, abs=1e-3)
    assert events[0].offset_sec == pytest.approx(0.55, abs=1e-3)
    # E4 has bend articulation hint; +19 ghost was suppressed
    assert events[1].pitch_midi == 64
    assert events[1].articulation_hint == "bend"


def test_yourmt3_adapter_mocked_gm_guitar_extraction_and_dedup(tmp_path: Path) -> None:
    pretty_midi = pytest.importorskip("pretty_midi")

    pm = pretty_midi.PrettyMIDI()
    # Track 1: GM Overdriven Guitar (prog=29)
    gtr = pretty_midi.Instrument(program=29, is_drum=False, name="Guitar")
    gtr.notes.append(pretty_midi.Note(velocity=100, pitch=48, start=0.10, end=0.50))
    gtr.notes.append(pretty_midi.Note(velocity=95, pitch=63, start=0.60, end=1.00))
    gtr.notes.append(pretty_midi.Note(velocity=90, pitch=30, start=0.10, end=0.50))   # out of guitar range
    gtr.notes.append(pretty_midi.Note(velocity=90, pitch=60, start=0.20, end=0.22))   # < 45ms -> dropped
    pm.instruments.append(gtr)

    # Track 2: Drums (must ALWAYS be excluded)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    drums.notes.append(pretty_midi.Note(velocity=110, pitch=48, start=0.30, end=0.50))
    pm.instruments.append(drums)

    # Track 3: Electric Bass (prog=33, excluded when guitar notes exist)
    bass = pretty_midi.Instrument(program=33, is_drum=False, name="Bass")
    bass.notes.append(pretty_midi.Note(velocity=100, pitch=43, start=0.10, end=0.50))
    pm.instruments.append(bass)

    # Track 4: Choir/Vocal (prog=52, excluded)
    vocal = pretty_midi.Instrument(program=52, is_drum=False, name="Vocal")
    vocal.notes.append(pretty_midi.Note(velocity=100, pitch=67, start=0.10, end=0.50))
    pm.instruments.append(vocal)

    # Track 5: Strings (prog=48) with 1 duplicate of guitar note (within 30ms) + 1 overdriven lead note
    strings = pretty_midi.Instrument(program=48, is_drum=False, name="Strings")
    strings.notes.append(pretty_midi.Note(velocity=80, pitch=63, start=0.62, end=1.10))  # dup of 63 -> deduped!
    strings.notes.append(pretty_midi.Note(velocity=95, pitch=70, start=1.20, end=1.60))  # melodic lead
    pm.instruments.append(strings)

    ymt = YourMT3Transcriber()

    # Full-mix mode: STRICT GM guitar programs (24..31) only
    full_events = ymt._extract_guitar_events_from_midi(pm, is_isolated_stem=False)
    assert [e.pitch_midi for e in full_events] == [48, 63]

    # Isolated guitar stem mode: GM guitar + melodic non-drum/non-bass/non-vocal, deduplicated
    iso_events = ymt._extract_guitar_events_from_midi(pm, is_isolated_stem=True)
    assert [e.pitch_midi for e in iso_events] == [48, 63, 70]
    # Duplicate 63 extended offset_sec cleanly to 1.10 without creating a second note
    note_63 = next(e for e in iso_events if e.pitch_midi == 63)
    assert note_63.offset_sec == pytest.approx(1.10, abs=1e-3)

    # End-to-end mocked transcribe() call
    audio, sr, _ = synthesize_guitar_demo(GuitarStyleHint.SOLO_GUITAR)
    wav_path = save_wav(tmp_path / "ymt_mock.wav", audio[:, : sr], sr)

    class _FakeMT3Model:
        def transcribe(self, mono: np.ndarray, sr: int = 16000):
            assert sr == 16000 and mono.ndim == 1
            return pm

    with patch.object(ymt, "_get_mt3_model", return_value=_FakeMT3Model()):
        events, dev = ymt.transcribe(wav_path, prefer_gpu=False)
    assert dev == "cpu"
    assert [e.pitch_midi for e in events] == [48, 63, 70]


def test_transcriber_registry_and_live_smoke(tmp_path: Path) -> None:
    transcribers = list_transcribers()
    ids = {t["id"] for t in transcribers}
    assert {"yourmt3", "basic_pitch", "guitar_dsp"}.issubset(ids)

    # Live smoke test on guaranteed-available DSP backend
    audio, sr, _ = synthesize_guitar_demo(GuitarStyleHint.SOLO_GUITAR)
    wav_path = save_wav(tmp_path / "solo_smoke.wav", audio, sr)
    backend = get_transcriber("guitar_dsp")
    notes, _ = backend.transcribe(wav_path, prefer_gpu=False)
    assert len(notes) >= 6
    assert all(38 <= n.pitch_midi <= 88 for n in notes)
