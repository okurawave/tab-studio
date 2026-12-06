"""Unit tests for SyntheticSuiteLoader, JsonDatasetLoader, and JamsDatasetLoader."""

from __future__ import annotations

import json

import numpy as np

from benchmarks.datasets import JamsDatasetLoader, JsonDatasetLoader, SyntheticSuiteLoader, load_dataset
from benchmarks.schema import GroundTruthAnnotation, GroundTruthNote
from benchmarks.synth import write_stereo_wav


def test_synthetic_suite_loader_subset(tmp_path) -> None:
    loader = SyntheticSuiteLoader(case_ids=["sine_basic", "ks_clean_mono"])
    cases = loader.load(tmp_path)
    assert [c.case_id for c in cases] == ["sine_basic", "ks_clean_mono"]
    assert all(c.status == "ready" and c.audio_path and c.audio_path.is_file() for c in cases)


def test_json_dataset_loader_auto_and_manifest(tmp_path) -> None:
    ds_dir = tmp_path / "json_ds"
    ds_dir.mkdir()
    wav_path = ds_dir / "riff_01.wav"
    write_stereo_wav(wav_path, np.zeros((44100, 2), dtype=np.float32), 44100)

    gt = GroundTruthAnnotation(
        case_id="riff_01",
        description="Custom JSON riff",
        bpm=120.0,
        beats_ms=[0.0, 500.0],
        duration_ms=1000.0,
        notes=[
            GroundTruthNote(onset_ms=0.0, offset_ms=400.0, midi=52, string=4, fret=2),
            GroundTruthNote(onset_ms=5.0, offset_ms=400.0, midi=55, string=3, fret=0),
        ],
    )
    ann_path = ds_dir / "riff_01.json"
    ann_path.write_text(json.dumps(gt.to_dict()), encoding="utf-8")

    loader = load_dataset(str(ds_dir), dataset_format="auto")
    assert isinstance(loader, JsonDatasetLoader)
    cases = loader.load(tmp_path)
    assert len(cases) == 1
    assert cases[0].case_id == "riff_01"
    assert cases[0].status == "ready"
    assert len(cases[0].ground_truth.notes) == 2

    # Manifest mode with one missing audio file -> skipped cleanly
    manifest = {
        "cases": [
            {"audio": "riff_01.wav", "annotation": "riff_01.json"},
            {"audio": "missing.wav", "annotation": "riff_01.json"},
        ]
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cases2 = JsonDatasetLoader(ds_dir).load(tmp_path)
    assert len(cases2) == 2
    assert cases2[0].status == "ready"
    assert cases2[1].status == "skipped"


def test_jams_dataset_loader_guitarset_format(tmp_path) -> None:
    ds_dir = tmp_path / "guitarset_mock"
    ds_dir.mkdir()
    # GuitarSet naming convention: <stem>.jams paired with <stem>_mix.wav
    write_stereo_wav(ds_dir / "00_Rock1-130-A_comp_mix.wav", np.zeros((44100 * 2, 2), dtype=np.float32), 44100)

    jams_payload = {
        "file_metadata": {"title": "00_Rock1-130-A_comp", "artist": "Player00", "duration": 2.0},
        "annotations": [
            {
                "namespace": "note_midi",
                "annotation_metadata": {"data_source": "0"},  # Low E (string 6, open 40)
                "data": [{"time": 0.1, "duration": 0.4, "value": 40.02, "confidence": None}],
            },
            {
                "namespace": "note_midi",
                "annotation_metadata": {"data_source": "1"},  # A string (string 5, open 45)
                "data": [{"time": 0.105, "duration": 0.4, "value": 47.0, "confidence": None}],
            },
            {
                "namespace": "tempo",
                "annotation_metadata": {},
                "data": [{"time": 0.0, "duration": 2.0, "value": 130.0, "confidence": 1.0}],
            },
            {
                "namespace": "beat",
                "annotation_metadata": {},
                "data": [
                    {"time": 0.1, "duration": 0.0, "value": 1, "confidence": None},
                    {"time": 0.5615, "duration": 0.0, "value": 2, "confidence": None},
                ],
            },
            {
                "namespace": "chord",
                "annotation_metadata": {},
                "data": [{"time": 0.1, "duration": 1.5, "value": "E:min", "confidence": None}],
            },
        ],
    }
    (ds_dir / "00_Rock1-130-A_comp.jams").write_text(json.dumps(jams_payload), encoding="utf-8")

    loader = load_dataset(str(ds_dir), dataset_format="auto")
    assert isinstance(loader, JamsDatasetLoader)
    cases = loader.load(tmp_path)
    assert len(cases) == 1
    case = cases[0]
    assert case.status == "ready"
    assert case.audio_path is not None and case.audio_path.name == "00_Rock1-130-A_comp_mix.wav"
    gt = case.ground_truth
    assert gt.bpm == 130.0
    assert len(gt.beats_ms) == 2
    assert len(gt.chords) == 1 and gt.chords[0].symbol == "E:min"
    assert len(gt.notes) == 2
    assert gt.notes[0].midi == 40 and gt.notes[0].string == 6 and gt.notes[0].fret == 0
    assert gt.notes[1].midi == 47 and gt.notes[1].string == 5 and gt.notes[1].fret == 2
    assert len(gt.voicing_groups) == 1
    assert gt.voicing_groups[0].midi_notes == (40, 47)
