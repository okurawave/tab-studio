from __future__ import annotations

import io
import struct

import numpy as np
import pytest

from app.domain.models import (
    FingeringAssignment,
    FingeringSource,
    MusicalEvent,
    ReviewStatus,
    SourceType,
    TabGenerationMode,
    TempoPoint,
    TimeSignaturePoint,
)
from app.engines.fingering import recompute_track
from app.engines.media import write_wav
from app.exporters.audio import export_audio
from app.exporters.gp5 import VERSION, export_gp5
from app.exporters.midi import export_midi
from app.services.factory import make_project
from app.storage.repository import ProjectRepository

try:
    import guitarpro
except ImportError:  # pragma: no cover - optional round-trip checker
    guitarpro = None


def _noted_project():
    project = make_project(
        title="Riff",
        artist="Tab Studio",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="media/audio.wav",
        original_filename="riff.wav",
        duration_ms=2000,
        sample_rate=44100,
    )
    project.timeline_sync.ppq = 480
    project.timeline_sync.tempo_map = [TempoPoint(real_time_ms=0, musical_tick=0, bpm=120)]
    project.timeline_sync.time_signature_map = [TimeSignaturePoint(measure_index=0, numerator=4, denominator=4)]
    track = project.tracks[0]
    track.events = [
        MusicalEvent(
            event_id="e1",
            track_id=track.track_id,
            onset_ms=0,
            duration_ms=450,
            onset_tick=0,
            duration_tick=432,
            pitch_midi=64,
            velocity=100,
            confidence=0.9,
            review_status=ReviewStatus.AUTO_ESTIMATED,
        ),
        MusicalEvent(
            event_id="e2",
            track_id=track.track_id,
            onset_ms=500,
            duration_ms=450,
            onset_tick=480,
            duration_tick=432,
            pitch_midi=67,
            velocity=90,
            confidence=0.8,
        ),
    ]
    layer, _hypotheses = recompute_track(track, TabGenerationMode.OPTIMIZED_FINGERING, [], track.instrument_profile)
    track.fingering_layers[TabGenerationMode.OPTIMIZED_FINGERING] = layer
    track.active_generation_mode = TabGenerationMode.OPTIMIZED_FINGERING
    return project


def test_midi_is_format_1_with_tempo_and_notes() -> None:
    data = export_midi(_noted_project())
    assert data[:4] == b"MThd"
    _length, fmt, tracks, division = struct.unpack(">IHHH", data[4:14])
    assert fmt == 1
    assert tracks == 2
    assert division == 480
    assert data.count(b"MTrk") == 2
    assert bytes((0xFF, 0x51, 0x03)) in data
    assert bytes((0xFF, 0x58, 0x04, 4, 2, 24, 8)) in data
    assert any(byte & 0xF0 == 0x90 for byte in data)


def test_gp5_header_and_optional_round_trip() -> None:
    project = _noted_project()
    data = export_gp5(project)
    assert data[0] == len(VERSION)
    assert data[1 : 1 + len(VERSION)] == VERSION.encode("ascii")
    assert len(data) > 400
    if guitarpro is None:
        pytest.skip("PyGuitarPro is not installed")
    song = guitarpro.parse(io.BytesIO(data))
    assert song.tempo == 120
    assert song.tracks
    track = song.tracks[0]
    tuning = [item.value for item in track.strings]
    assert tuning[0] == 64
    assert tuning[-1] == 40
    notes = []
    for measure in track.measures:
        for voice in measure.voices[:1]:
            for beat in voice.beats:
                for note in beat.notes:
                    notes.append((note.string, note.value))
    assert notes
    assert all(1 <= string <= 6 for string, _fret in notes)
    assert any(fret == 0 for _string, fret in notes)


def _parse_gp5(data: bytes):
    if guitarpro is None:
        pytest.skip("PyGuitarPro is not installed")
    return guitarpro.parse(io.BytesIO(data))


def _event(track_id: str, event_id: str, onset_tick: int, duration_tick: int, pitch: int) -> MusicalEvent:
    return MusicalEvent(
        event_id=event_id,
        track_id=track_id,
        onset_ms=onset_tick / 480 * 500,
        duration_ms=duration_tick / 480 * 500,
        onset_tick=onset_tick,
        duration_tick=duration_tick,
        pitch_midi=pitch,
        velocity=100,
        confidence=0.9,
    )


def test_gp5_keeps_short_notes_and_the_partial_measure() -> None:
    project = make_project(
        title="Partial",
        artist="",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="media/audio.wav",
        original_filename="partial.wav",
        duration_ms=3000,
        sample_rate=44100,
    )
    project.timeline_sync.ppq = 480
    project.timeline_sync.tempo_map = [TempoPoint(real_time_ms=0, musical_tick=0, bpm=120)]
    project.timeline_sync.time_signature_map = [TimeSignaturePoint(measure_index=0, numerator=4, denominator=4)]
    track = project.tracks[0]
    track.events = [
        _event(track.track_id, "short", 0, 120, 40),
        _event(track.track_id, "late", 2400, 120, 67),
        _event(track.track_id, "held", 1680, 480, 69),
    ]
    song = _parse_gp5(export_gp5(project))
    measures = song.tracks[0].measures
    assert len(measures) == 2
    first_beats = measures[0].voices[0].beats
    assert first_beats[0].duration.value == 16
    assert first_beats[0].notes
    assert any(not beat.notes for beat in first_beats[1:])
    late = [
        note
        for beat in measures[1].voices[0].beats
        for note in beat.notes
        if note.type != guitarpro.models.NoteType.tie
    ]
    assert late
    tied = [
        note
        for beat in measures[1].voices[0].beats
        for note in beat.notes
        if note.type == guitarpro.models.NoteType.tie
    ]
    assert tied
    assert measures[1].voices[0].beats[0].duration.value == 8
    previous = [
        note
        for beat in measures[0].voices[0].beats
        for note in beat.notes
        if note.string == tied[0].string
    ]
    assert previous[-1].value == 5


def test_empty_project_still_exports_gp5() -> None:
    project = make_project(
        title="Empty",
        artist="",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="media/audio.wav",
        original_filename="empty.wav",
        duration_ms=1000,
        sample_rate=44100,
    )
    project.tracks = []
    data = export_gp5(project)
    assert VERSION.encode("ascii") in data[:40]


def test_wav_export_and_mp3_fallback(tmp_path) -> None:
    project = _noted_project()
    repo = ProjectRepository(tmp_path)
    repo.ensure_layout(project.project_id)
    sample_rate = 44100
    tone = np.linspace(0, 1, sample_rate, dtype=np.float32)
    audio = np.stack([0.2 * np.sin(2 * np.pi * 220 * tone), 0.2 * np.sin(2 * np.pi * 220 * tone)], axis=1)
    stem = project.stems[0]
    write_wav(repo.stem_path(project.project_id, stem.stem_id), audio, sample_rate)
    payload, media_type, filename, headers = export_audio(project, repo, "stem", stem.stem_id, None, "wav")
    assert payload[:4] == b"RIFF"
    assert media_type == "audio/wav"
    assert filename.endswith(".wav")
    assert headers == {"X-Export-Format": "wav"}
    assert "X-Export-Fallback" not in headers
    encoded, encoded_type, encoded_name, encoded_headers = export_audio(
        project, repo, "custom_mix", None, {stem.stem_id: 0.5}, "mp3"
    )
    if encoded_headers.get("X-Export-Fallback") == "wav":
        assert encoded[:4] == b"RIFF"
        assert encoded_type == "audio/wav"
        assert encoded_headers["X-Export-Format"] == "wav"
        assert encoded_name.endswith(".wav")
    else:
        assert encoded[:3] == b"ID3" or encoded[0] == 0xFF
        assert encoded_type == "audio/mpeg"
        assert encoded_headers == {"X-Export-Format": "mp3"}
        assert encoded_name.endswith(".mp3")


def test_mp3_without_ffmpeg_falls_back_to_wav_headers(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("app.exporters.audio.ffmpeg_available", lambda: False)
    project = _noted_project()
    repo = ProjectRepository(tmp_path)
    repo.ensure_layout(project.project_id)
    sample_rate = 44100
    tone = np.linspace(0, 1, sample_rate, dtype=np.float32)
    audio = np.stack([0.2 * np.sin(2 * np.pi * 220 * tone), 0.2 * np.sin(2 * np.pi * 220 * tone)], axis=1)
    stem = project.stems[0]
    write_wav(repo.stem_path(project.project_id, stem.stem_id), audio, sample_rate)
    payload, media_type, filename, headers = export_audio(project, repo, "custom_mix", None, {stem.stem_id: 1.0}, "mp3")
    assert payload[:4] == b"RIFF"
    assert media_type == "audio/wav"
    assert filename.endswith(".wav")
    assert headers == {"X-Export-Format": "wav", "X-Export-Fallback": "wav"}
    assert "X-Requested-Format" not in headers


def test_confirmed_assignment_survives_in_the_layer_model() -> None:
    project = _noted_project()
    assignment = next(iter(project.tracks[0].fingering_layers[TabGenerationMode.OPTIMIZED_FINGERING].assignments.values()))
    assert isinstance(assignment, FingeringAssignment)
    assert assignment.source == FingeringSource.AUTO_ESTIMATED
