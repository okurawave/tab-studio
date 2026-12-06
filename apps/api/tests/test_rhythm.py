from __future__ import annotations

import numpy as np

from app.domain.models import BeatMarker, MusicalEvent, SourceType, TempoPoint, TimeSignaturePoint
from app.engines.media import synthesize_demo
from app.engines.rhythm import adjust_beat_grid, analyze_rhythm
from app.services.factory import make_project


def test_demo_mix_has_a_clear_120_bpm_grid() -> None:
    audio, sample_rate = synthesize_demo(bars=2)
    draft = analyze_rhythm(audio, sample_rate)
    assert 100 <= draft.bpm <= 150
    assert abs(draft.bpm - 120) < 8
    assert len(draft.beat_times_s) >= 6
    assert draft.numerator == 4
    assert draft.chords
    assert draft.sections
    assert all(0 <= chord.confidence <= 1 for chord in draft.chords)


def test_short_audio_falls_back_without_raising() -> None:
    audio = np.zeros((4000, 2), dtype=np.float32)
    draft = analyze_rhythm(audio, 44100)
    assert draft.bpm == 120


def test_beat_grid_adjustment_preserves_onset_ms() -> None:
    project = make_project(
        title="Grid",
        artist="",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="media/audio.wav",
        original_filename="grid.wav",
        duration_ms=2000,
        sample_rate=44100,
    )
    project.timeline_sync.tempo_map = [TempoPoint(real_time_ms=0, musical_tick=0, bpm=120)]
    project.timeline_sync.time_signature_map = [TimeSignaturePoint(measure_index=0, numerator=4, denominator=4)]
    project.timeline_sync.beat_markers = [BeatMarker(real_time_ms=0, beat_index=0)]
    event = MusicalEvent(
        event_id="n1",
        track_id=project.tracks[0].track_id,
        onset_ms=500,
        duration_ms=400,
        onset_tick=480,
        duration_tick=384,
        pitch_midi=64,
        velocity=100,
        confidence=0.9,
    )
    project.tracks[0].events = [event]
    adjust_beat_grid(project, tempo_multiplier=2)
    assert event.onset_ms == 500
    assert event.duration_ms == 400
    assert event.onset_tick == 960
    assert event.duration_tick == 768
    assert project.timeline_sync.tempo_map[0].bpm == 240
    adjust_beat_grid(project, tempo_multiplier=1, first_beat_offset_ms=500, numerator=3, denominator=4)
    assert event.onset_ms == 500
    assert event.duration_ms == 400
    assert event.onset_tick == 0
    assert project.timeline_sync.tempo_map[0].real_time_ms == 500
    assert project.timeline_sync.time_signature_map[0].numerator == 3
