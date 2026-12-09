from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.domain.models import (
    PPQ,
    AnalysisInfo,
    ArticulationKind,
    BeatAnchor,
    CapoCandidate,
    ChordSymbol,
    FingeringMode,
    GuitarScore,
    GuitarStyleHint,
    InstrumentSetup,
    JobStage,
    MediaAssets,
    Project,
    ProjectStatus,
    RawNoteEvent,
    ScoreBeat,
    ScoreMeasure,
    TabNote,
)
from app.domain.tunings import (
    STANDARD_TUNING_MIDI,
    TUNING_PRESETS,
    effective_open_midi,
    fret_for_pitch,
    get_tuning_midi,
    midi_for_position,
    midi_to_note_name,
    playable_positions,
    setup_from_preset,
)


def test_enums_and_constants() -> None:
    assert PPQ == 960
    assert GuitarStyleHint.AUTO.value == "auto"
    assert GuitarStyleHint.SOLO_GUITAR.value == "solo_guitar"
    assert FingeringMode.ERGONOMIC.value == "ergonomic"
    assert ArticulationKind.HAMMER_ON.value == "hammer_on"
    assert ProjectStatus.READY.value == "ready"
    assert JobStage.QUANTIZE_FINGERING.value == "quantize_fingering"


def test_instrument_setup_and_tuning_math() -> None:
    setup = InstrumentSetup()
    assert setup.tuning_name == "Standard"
    assert setup.open_strings_midi == [64, 59, 55, 50, 45, 40]
    assert effective_open_midi(setup.open_strings_midi, 1, capo_fret=0) == 64
    assert effective_open_midi(setup.open_strings_midi, 6, capo_fret=0) == 40
    assert effective_open_midi(setup.open_strings_midi, 6, capo_fret=2) == 42
    assert midi_for_position(setup.open_strings_midi, 5, 3, capo_fret=2) == 50
    assert fret_for_pitch(setup.open_strings_midi, 6, 45, capo_fret=0) == 5
    assert fret_for_pitch(setup.open_strings_midi, 6, 39, capo_fret=0) is None

    positions = playable_positions(64, STANDARD_TUNING_MIDI, capo_fret=0)
    assert (1, 0) in positions
    assert (2, 5) in positions
    assert (3, 9) in positions
    assert midi_to_note_name(64) == "E4"
    assert midi_to_note_name(40) == "E2"

    # Drop D unlocks D2 (38) on string 6 open
    drop_d = setup_from_preset("Drop D")
    assert drop_d.open_strings_midi == TUNING_PRESETS["Drop D"]
    assert fret_for_pitch(drop_d.open_strings_midi, 6, 38) == 0
    assert get_tuning_midi("half-step down") == [63, 58, 54, 49, 44, 39]

    with pytest.raises(ValidationError):
        InstrumentSetup(open_strings_midi=[64, 59, 55, 50])


def test_project_roundtrip_and_summary_snake_case() -> None:
    note = TabNote(
        note_id="note_1",
        pitch_midi=64,
        string_number=1,
        fret=0,
        articulations=[ArticulationKind.HAMMER_ON],
        user_locked=True,
    )
    beat = ScoreBeat(beat_id="beat_1", start_tick=0, duration_tick=960, notes=[note])
    measure = ScoreMeasure(
        index=0,
        start_tick=0,
        chords=[ChordSymbol(tick=0, label="Em", root_pc=4, quality="m")],
        beats=[beat],
    )
    score = GuitarScore(
        bpm=120.0,
        beat_anchors=[BeatAnchor(tick=0, time_ms=0.0), BeatAnchor(tick=960, time_ms=500.0)],
        measures=[measure],
    )
    project = Project(
        project_id="proj_abc",
        title="Test Song",
        artist="Tester",
        source_url="https://example.com/watch?v=1",
        style_hint=GuitarStyleHint.ELECTRIC_BAND,
        status=ProjectStatus.READY,
        media=MediaAssets(has_full_mix=True, has_guitar=True, has_backing=True, duration_ms=4000.0),
        analysis=AnalysisInfo(mix_classification="band_mix", separation_engine="dsp_hpss_midside"),
        score=score,
        capo_candidates=[
            CapoCandidate(
                tuning_name="Standard",
                open_strings_midi=STANDARD_TUNING_MIDI,
                capo_fret=0,
                playability_score=91.5,
                reason="100% reachability",
            )
        ],
        raw_notes=[RawNoteEvent(onset_sec=0.0, offset_sec=0.5, pitch_midi=64, confidence=0.9)],
    )

    payload = project.model_dump(mode="json")
    assert "project_id" in payload
    assert "open_strings_midi" in payload["score"]["setup"]
    assert payload["score"]["measures"][0]["beats"][0]["notes"][0]["user_locked"] is True

    restored = Project.model_validate(payload)
    assert restored == project

    summary = project.to_summary()
    assert summary.project_id == "proj_abc"
    assert summary.measure_count == 1
    assert summary.bpm == 120.0
    assert summary.tuning_name == "Standard"
    assert summary.capo_fret == 0
