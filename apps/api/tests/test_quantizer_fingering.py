from __future__ import annotations

import pytest

from app.domain.models import (
    PPQ,
    BeatAnchor,
    ChordSymbol,
    FingeringMode,
    InstrumentSetup,
    RawNoteEvent,
)
from app.domain.tunings import midi_for_position, setup_from_preset
from app.pipeline.fingering import rank_capo_and_tunings, shift_note_string, solve_fingering
from app.pipeline.quantizer import quantize_raw_notes


def _uniform_anchors(bpm: float = 120.0, num_beats: int = 16) -> list[BeatAnchor]:
    ms_per_beat = 60000.0 / bpm
    return [BeatAnchor(tick=i * PPQ, time_ms=i * ms_per_beat) for i in range(num_beats + 1)]


def test_quantizer_filters_ghosts_clusters_strums_and_tiles_measures() -> None:
    anchors = _uniform_anchors(120.0, 8)
    raw = [
        # Ghost note (<45ms) should be dropped
        RawNoteEvent(onset_sec=0.0, offset_sec=0.025, pitch_midi=76, confidence=0.2),
        # 3-note strum within 25ms -> single beat with strum_direction="down"
        RawNoteEvent(onset_sec=0.000, offset_sec=0.48, pitch_midi=40, confidence=0.9),
        RawNoteEvent(onset_sec=0.012, offset_sec=0.48, pitch_midi=47, confidence=0.9),
        RawNoteEvent(onset_sec=0.024, offset_sec=0.48, pitch_midi=52, confidence=0.9),
        # Note crossing barline from beat 3.5 (1.75s) into bar 2 (2.5s) -> barline tie!
        RawNoteEvent(onset_sec=1.750, offset_sec=2.500, pitch_midi=64, confidence=0.9),
    ]
    chords = [ChordSymbol(tick=0, label="Em", root_pc=4, quality="m")]
    score = quantize_raw_notes(raw, anchors, bpm=120.0, chords=chords)

    assert len(score.measures) >= 2
    for m in score.measures:
        assert sum(b.duration_tick for b in m.beats) == 4 * PPQ

    first_beat = score.measures[0].beats[0]
    assert not first_beat.is_rest
    assert sorted(n.pitch_midi for n in first_beat.notes) == [40, 47, 52]
    assert first_beat.strum_direction == "down"
    assert score.measures[0].chords[0].label == "Em"

    # Verify barline tie in measure 2 beat 0
    m2_first = score.measures[1].beats[0]
    assert not m2_first.is_rest
    assert m2_first.notes[0].pitch_midi == 64
    assert m2_first.notes[0].tied_from_prev is True


def test_quantizer_detects_eighth_triplets_and_requantize_tempo_multiplier() -> None:
    anchors = _uniform_anchors(120.0, 8)
    # 120 BPM => 1 beat = 0.500s; 8th triplet = 0.1667s each
    raw = [
        RawNoteEvent(onset_sec=0.000, offset_sec=0.155, pitch_midi=64, confidence=0.9),
        RawNoteEvent(onset_sec=0.167, offset_sec=0.320, pitch_midi=67, confidence=0.9),
        RawNoteEvent(onset_sec=0.333, offset_sec=0.490, pitch_midi=69, confidence=0.9),
    ]
    score = quantize_raw_notes(raw, anchors, bpm=120.0)
    non_rest = [b for b in score.measures[0].beats if not b.is_rest]
    assert len(non_rest) == 3
    assert all(b.duration_tick == 320 and b.tuplet == (3, 2) for b in non_rest)

    # Double-time re-quantization doubles effective BPM
    fast = quantize_raw_notes(raw, anchors, bpm=120.0, tempo_multiplier=2.0, beat_offset=1)
    assert fast.bpm == 240.0
    assert fast.tempo_multiplier == 2.0
    assert fast.beat_offset == 1
    assert fast.measures[0].beats[0].is_rest is True


def test_capo_and_tuning_ranking_detects_drop_d_and_capo2() -> None:
    # Song with low D2 (38) bass notes -> Drop D or Whole-Step Down/DADGAD should beat Standard Capo 0
    drop_d_notes = [
        RawNoteEvent(onset_sec=i * 0.5, offset_sec=i * 0.5 + 0.4, pitch_midi=p, confidence=0.9)
        for i, p in enumerate([38, 45, 50, 38, 45, 50, 57, 38])
    ]
    ranked_d = rank_capo_and_tunings(drop_d_notes, chords=[ChordSymbol(tick=0, label="D5", root_pc=2, quality="5")])
    top_names = [c.tuning_name for c in ranked_d[:3]]
    assert "Drop D" in top_names
    std0 = next(c for c in ranked_d if c.tuning_name == "Standard" and c.capo_fret == 0)
    drop_d = next(c for c in ranked_d if c.tuning_name == "Drop D")
    assert drop_d.playability_score > std0.playability_score

    # Acoustic song in A major / F#m / D / E -> Capo 2 maps A->G, E->D, F#m->Em, D->C open shapes!
    capo2_notes = [
        RawNoteEvent(onset_sec=i * 0.5, offset_sec=i * 0.5 + 0.45, pitch_midi=p, confidence=0.9)
        for i, p in enumerate([45, 52, 57, 61, 64, 42, 49, 54, 57, 61, 50, 57, 62, 66])
    ]
    capo2_chords = [
        ChordSymbol(tick=0, label="A", root_pc=9, quality="Maj"),
        ChordSymbol(tick=3840, label="F#m", root_pc=6, quality="m"),
        ChordSymbol(tick=7680, label="D", root_pc=2, quality="Maj"),
        ChordSymbol(tick=11520, label="E", root_pc=4, quality="Maj"),
    ]
    ranked_capo = rank_capo_and_tunings(capo2_notes, chords=capo2_chords, is_acoustic=True)
    capo2 = next(c for c in ranked_capo if c.tuning_name == "Standard" and c.capo_fret == 2)
    capo5 = next(c for c in ranked_capo if c.tuning_name == "Standard" and c.capo_fret == 5)
    assert capo2.playability_score > capo5.playability_score
    assert any(c.capo_fret == 2 for c in ranked_capo[:3])


def test_viterbi_fingering_constraints_modes_locks_and_string_shift() -> None:
    anchors = _uniform_anchors(120.0, 8)
    # 3-note G major chord followed by melodic line around 5th-7th fret
    raw = [
        RawNoteEvent(onset_sec=0.0, offset_sec=0.45, pitch_midi=43, confidence=0.95),
        RawNoteEvent(onset_sec=0.0, offset_sec=0.45, pitch_midi=55, confidence=0.95),
        RawNoteEvent(onset_sec=0.0, offset_sec=0.45, pitch_midi=59, confidence=0.95),
        RawNoteEvent(onset_sec=0.5, offset_sec=0.95, pitch_midi=62, confidence=0.95),
        RawNoteEvent(onset_sec=1.0, offset_sec=1.45, pitch_midi=64, confidence=0.95),
        RawNoteEvent(onset_sec=1.5, offset_sec=1.95, pitch_midi=67, confidence=0.95),
    ]
    chords = [ChordSymbol(tick=0, label="G", root_pc=7, quality="Maj")]
    base_score = quantize_raw_notes(raw, anchors, bpm=120.0, chords=chords)

    # Test all 3 fingering modes preserve exact pitch and valid fret spans
    for mode in (FingeringMode.STANDARD, FingeringMode.ERGONOMIC, FingeringMode.EASY):
        setup = InstrumentSetup(fingering_mode=mode, is_acoustic=(mode == FingeringMode.EASY))
        solved = solve_fingering(base_score, setup=setup)
        for m in solved.measures:
            for b in m.beats:
                if b.is_rest:
                    continue
                # No duplicate strings in chord
                strings = [n.string_number for n in b.notes]
                assert len(strings) == len(set(strings))
                fretted = [n.fret for n in b.notes if n.fret > 0]
                if len(fretted) >= 2:
                    assert max(fretted) - min(fretted) <= 5
                # Every note's (string, fret) produces its exact pitch_midi
                for n in b.notes:
                    assert midi_for_position(setup.open_strings_midi, n.string_number, n.fret, setup.capo_fret) == n.pitch_midi

    # Test 1-click shift_note_string preserves pitch_midi and locks note
    solved_std = solve_fingering(base_score, setup=setup_from_preset("Standard"))
    e4_note = next(
        n
        for m in solved_std.measures
        for b in m.beats
        for n in b.notes
        if n.pitch_midi == 64
    )
    shifted_score, shifted_note = shift_note_string(solved_std, e4_note.note_id, target_string=2)
    assert shifted_note.string_number == 2
    assert shifted_note.fret == 5
    assert shifted_note.pitch_midi == 64
    assert shifted_note.user_locked is True

    # Re-running solve_fingering under same setup MUST preserve user_locked note 100%
    re_solved = solve_fingering(shifted_score, setup=InstrumentSetup(fingering_mode=FingeringMode.EASY))
    locked_after = next(
        n
        for m in re_solved.measures
        for b in m.beats
        for n in b.notes
        if n.note_id == e4_note.note_id
    )
    assert locked_after.string_number == 2
    assert locked_after.fret == 5
    assert locked_after.user_locked is True

    # Changing Capo from 0 -> 2 keeps the locked string (string 2) but re-frets relative to capo (5 -> 3)
    capo2_setup = setup_from_preset("Standard", capo_fret=2)
    re_solved_capo2 = solve_fingering(shifted_score, setup=capo2_setup)
    locked_capo2 = next(
        n
        for m in re_solved_capo2.measures
        for b in m.beats
        for n in b.notes
        if n.note_id == e4_note.note_id
    )
    assert locked_capo2.string_number == 2
    assert locked_capo2.fret == 3
    assert locked_capo2.user_locked is True
    assert midi_for_position(capo2_setup.open_strings_midi, locked_capo2.string_number, locked_capo2.fret, 2) == 64

    # When Capo makes a previously locked open string unplayable (e.g. E4=64 locked on string 1 fret 0 under Capo 2),
    # solver falls back to a playable string so sounding pitch remains exact
    open_e4_score, open_e4 = shift_note_string(solved_std, e4_note.note_id, target_string=1)
    assert open_e4.string_number == 1 and open_e4.fret == 0 and open_e4.user_locked is True
    capo2_fallback = solve_fingering(open_e4_score, setup=capo2_setup)
    relocated = next(
        n
        for m in capo2_fallback.measures
        for b in m.beats
        for n in b.notes
        if n.note_id == e4_note.note_id
    )
    assert relocated.string_number != 1
    assert midi_for_position(capo2_setup.open_strings_midi, relocated.string_number, relocated.fret, 2) == 64
    assert relocated.user_locked is False

    # Shifting to an impossible string (e.g. high E string 1 for low G2=43) raises ValueError
    g2_note = next(
        n
        for m in solved_std.measures
        for b in m.beats
        for n in b.notes
        if n.pitch_midi == 43
    )
    with pytest.raises(ValueError):
        shift_note_string(solved_std, g2_note.note_id, target_string=1)
