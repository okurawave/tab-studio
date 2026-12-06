"""Unit tests for raw API JSON, MIDI (.mid), and GP5 (.gp5) parsers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_API_ROOT = Path(__file__).resolve().parents[2] / "apps" / "api"
if str(_API_ROOT) not in sys.path:
    sys.path.insert(0, str(_API_ROOT))

from app.domain.models import (
    MusicalEvent,
    ReviewStatus,
    SourceType,
    TabGenerationMode,
    TempoPoint,
    TimeSignaturePoint,
)
from app.engines.fingering import recompute_track
from app.exporters.gp5 import export_gp5
from app.exporters.midi import export_midi
from app.services.factory import make_project

from benchmarks.metrics import compute_summary_delta, evaluate_prediction
from benchmarks.parsers import (
    parse_gp5_bytes,
    parse_midi_bytes,
    parse_raw_project,
    pyguitarpro_available,
)
from benchmarks.schema import GroundTruthAnnotation, GroundTruthNote


def _build_test_project(*, bpm: float = 120.0, origin_ms: float = 100.0):
    project = make_project(
        title="Parser Roundtrip",
        artist="Bench",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="media/audio.wav",
        original_filename="rt.wav",
        duration_ms=4200.0,
        sample_rate=44100,
    )
    beat_ms = 60_000.0 / bpm
    project.timeline_sync.ppq = 480
    project.timeline_sync.tempo_map = [TempoPoint(real_time_ms=origin_ms, musical_tick=0, bpm=bpm)]
    project.timeline_sync.time_signature_map = [TimeSignaturePoint(measure_index=0, numerator=4, denominator=4)]
    track = project.tracks[0]
    track.events = [
        # Bar 1 beat 1: E3 (52), quarter note
        MusicalEvent(
            event_id="ev1",
            track_id=track.track_id,
            onset_ms=origin_ms + 0.0 * beat_ms,
            duration_ms=1.0 * beat_ms,
            onset_tick=0,
            duration_tick=480,
            pitch_midi=52,
            velocity=100,
            confidence=0.95,
            review_status=ReviewStatus.AUTO_ESTIMATED,
        ),
        # Bar 1 beat 2: 2-note chord (G3=55, B3=59), half note
        MusicalEvent(
            event_id="ev2",
            track_id=track.track_id,
            onset_ms=origin_ms + 1.0 * beat_ms,
            duration_ms=2.0 * beat_ms,
            onset_tick=480,
            duration_tick=960,
            pitch_midi=55,
            velocity=96,
            confidence=0.9,
        ),
        MusicalEvent(
            event_id="ev3",
            track_id=track.track_id,
            onset_ms=origin_ms + 1.0 * beat_ms,
            duration_ms=2.0 * beat_ms,
            onset_tick=480,
            duration_tick=960,
            pitch_midi=59,
            velocity=96,
            confidence=0.9,
        ),
        # Bar 1 beat 4.5 held across barline into bar 2 beat 1.5 (tied note in GP5!)
        MusicalEvent(
            event_id="ev4",
            track_id=track.track_id,
            onset_ms=origin_ms + 3.5 * beat_ms,
            duration_ms=1.0 * beat_ms,
            onset_tick=1680,
            duration_tick=480,
            pitch_midi=64,
            velocity=100,
            confidence=0.92,
        ),
    ]
    layer, _ = recompute_track(track, TabGenerationMode.ORIGINAL_REPRODUCTION, [], track.instrument_profile)
    track.fingering_layers[TabGenerationMode.ORIGINAL_REPRODUCTION] = layer
    track.active_generation_mode = TabGenerationMode.ORIGINAL_REPRODUCTION
    return project


def test_parse_raw_and_midi_roundtrip() -> None:
    project = _build_test_project(bpm=120.0, origin_ms=100.0)
    project_json = project.model_dump(mode="json", by_alias=True)

    raw = parse_raw_project(project_json, instrument_kind="Guitar")
    assert raw.bpm == pytest.approx(120.0)
    assert raw.time_origin_ms == pytest.approx(100.0)
    assert raw.has_fingering is True
    assert len(raw.notes) == 4
    assert all(n.string is not None and n.fret is not None for n in raw.notes)

    midi_bytes = export_midi(project)
    midi = parse_midi_bytes(midi_bytes, time_origin_ms=raw.time_origin_ms, fallback_duration_ms=4200.0)
    assert midi.has_fingering is False
    assert midi.bpm == pytest.approx(120.0, abs=0.05)
    assert len(midi.notes) == 4
    assert [n.midi for n in midi.notes] == [52, 55, 59, 64]
    assert midi.notes[0].onset_ms == pytest.approx(100.0, abs=0.5)
    assert midi.notes[0].offset_ms == pytest.approx(600.0, abs=0.5)
    assert midi.notes[-1].onset_ms == pytest.approx(1850.0, abs=0.5)
    assert midi.notes[-1].offset_ms == pytest.approx(2350.0, abs=0.5)


def test_parse_gp5_roundtrip_merges_ties_and_preserves_fingering() -> None:
    if not pyguitarpro_available():
        pytest.skip("pyguitarpro not installed")
    project = _build_test_project(bpm=120.0, origin_ms=100.0)
    gp5_bytes = export_gp5(project)
    gp5, reason = parse_gp5_bytes(gp5_bytes, time_origin_ms=100.0)
    assert reason is None
    assert gp5 is not None
    assert gp5.has_fingering is True
    assert gp5.bpm == pytest.approx(120.0)
    # Tied note across barline should merge into 1 note (total 4 notes, NOT 5!).
    assert len(gp5.notes) == 4
    assert [n.midi for n in gp5.notes] == [52, 55, 59, 64]
    # Held note ev4 starts at 100 + 3.5*500 = 1850ms, lasts 500ms -> ends at 2350ms
    assert gp5.notes[-1].onset_ms == pytest.approx(1850.0, abs=1.0)
    assert gp5.notes[-1].offset_ms == pytest.approx(2350.0, abs=1.0)
    assert all(n.string is not None and n.fret is not None for n in gp5.notes)


def test_gp5_parser_reports_unavailable_when_pyguitarpro_missing(monkeypatch) -> None:
    monkeypatch.setattr("benchmarks.parsers.guitarpro", None)
    track, reason = parse_gp5_bytes(b"dummy")
    assert track is None
    assert reason is not None
    assert "pyguitarpro" in reason.lower()


def test_gp5_quantization_degradation_is_captured_in_delta_vs_raw() -> None:
    if not pyguitarpro_available():
        pytest.skip("pyguitarpro not installed")
    # Build a project with a non-integer BPM (116.5) and off-grid unquantized note.
    project = _build_test_project(bpm=116.5, origin_ms=100.0)
    raw = parse_raw_project(project.model_dump(mode="json", by_alias=True))
    gp5, _ = parse_gp5_bytes(export_gp5(project), time_origin_ms=raw.time_origin_ms)
    assert gp5 is not None

    gt = GroundTruthAnnotation(
        case_id="drift",
        description="",
        bpm=116.5,
        beats_ms=[100.0 + i * (60_000.0 / 116.5) for i in range(8)],
        duration_ms=4200.0,
        notes=[
            GroundTruthNote(onset_ms=n.onset_ms, offset_ms=n.offset_ms, midi=n.midi, string=n.string, fret=n.fret)
            for n in raw.notes
        ],
    )
    raw_eval = evaluate_prediction(gt, raw, processing_time_ms=100.0)
    gp5_eval = evaluate_prediction(gt, gp5, processing_time_ms=10.0)
    delta = compute_summary_delta(raw_eval["summary"], gp5_eval["summary"])
    # GP5 rounds BPM 116.5 -> 116, introducing a measurable BPM error delta (-0.5 BPM).
    assert gp5.bpm == pytest.approx(116.0)
    assert delta["bpm_error"] == pytest.approx(-0.5, abs=0.05)
    assert delta["bpm_abs_error"] == pytest.approx(0.5, abs=0.05)
