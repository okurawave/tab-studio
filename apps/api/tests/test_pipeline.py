from __future__ import annotations

import json
from pathlib import Path

from app.domain.models import BeatAnchor, GuitarStyleHint
from app.pipeline.demo import synthesize_guitar_demo, write_demo_audio
from app.pipeline.fingering import rank_capo_and_tunings, solve_fingering
from app.pipeline.ingest import ingest_file
from app.pipeline.quantizer import quantize_raw_notes
from app.pipeline.rhythm_chords import (
    analyze_rhythm_and_chords,
    list_available_beat_trackers,
    ms_to_tick,
    tick_to_ms,
)
from app.pipeline.separation import (
    classify_mix,
    list_available_separators,
    separate_stems,
)
from app.pipeline.transcriber import (
    GuitarDSPTranscriber,
    discover_custom_transcribers,
    get_transcriber,
    list_transcribers,
)


def test_demo_synthesis_and_mix_classification() -> None:
    solo_audio, sr, solo_meta = synthesize_guitar_demo(GuitarStyleHint.SOLO_GUITAR)
    assert solo_audio.shape[0] == 2
    assert sr == 44100
    assert solo_meta["bpm"] == 104.0
    solo_cls, _ = classify_mix(solo_audio, sr, GuitarStyleHint.AUTO)
    assert solo_cls == "solo_guitar"

    band_audio, sr2, band_meta = synthesize_guitar_demo(GuitarStyleHint.ELECTRIC_BAND)
    assert band_audio.shape[0] == 2
    assert sr2 == 44100
    assert band_meta["bpm"] == 120.0
    band_cls, _ = classify_mix(band_audio, sr2, GuitarStyleHint.AUTO)
    assert band_cls == "band_mix"

    # Explicit style_hint overrides auto classification
    forced_solo, _ = classify_mix(band_audio, sr2, GuitarStyleHint.SOLO_GUITAR)
    assert forced_solo == "solo_guitar"


def test_ingest_local_wav_and_separation_bypass_and_dsp_fallback(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    ingest_res = write_demo_audio(src_dir, GuitarStyleHint.SOLO_GUITAR)
    assert ingest_res.full_mix_path.is_file()
    assert ingest_res.duration_ms > 5000.0

    # Local WAV ingest works cleanly without requiring external ffmpeg
    proj_dir = tmp_path / "proj_solo"
    ingested = ingest_file(ingest_res.full_mix_path, proj_dir, original_filename="my_acoustic.wav")
    assert ingested.full_mix_path.is_file()
    assert ingested.title == "my acoustic"
    assert ingested.sample_rate == 44100

    sep_solo = separate_stems(
        ingested.full_mix_path,
        proj_dir,
        style_hint=GuitarStyleHint.SOLO_GUITAR,
        allow_demucs=False,
    )
    assert sep_solo.mix_classification == "solo_guitar"
    assert sep_solo.separation_engine == "bypass_solo"
    assert sep_solo.guitar_path.is_file()
    assert sep_solo.backing_path.is_file()

    # Band mix separation with DSP fallback (deterministic, no network/weights needed)
    band_dir = tmp_path / "proj_band"
    band_ingest = write_demo_audio(band_dir, GuitarStyleHint.ELECTRIC_BAND)
    sep_band = separate_stems(
        band_ingest.full_mix_path,
        band_dir,
        style_hint=GuitarStyleHint.ELECTRIC_BAND,
        allow_demucs=False,
    )
    assert sep_band.mix_classification == "band_mix"
    assert sep_band.separation_engine == "dsp_hpss_midside"
    assert sep_band.guitar_path.is_file()
    assert sep_band.backing_path.is_file()


def test_beat_anchor_piecewise_linear_mapping() -> None:
    anchors = [
        BeatAnchor(tick=0, time_ms=0.0),
        BeatAnchor(tick=960, time_ms=500.0),
        BeatAnchor(tick=1920, time_ms=1100.0),
    ]
    assert ms_to_tick(250.0, anchors) == 480
    assert ms_to_tick(800.0, anchors) == 1440
    assert abs(tick_to_ms(480, anchors) - 250.0) < 1e-3
    assert abs(tick_to_ms(1440, anchors) - 800.0) < 1e-3


def test_end_to_end_offline_pipeline_on_solo_demo(tmp_path: Path) -> None:
    demo = write_demo_audio(tmp_path, GuitarStyleHint.SOLO_GUITAR)
    sep = separate_stems(
        demo.full_mix_path,
        tmp_path,
        style_hint=GuitarStyleHint.SOLO_GUITAR,
        allow_demucs=False,
    )
    rhythm = analyze_rhythm_and_chords(
        sep.guitar_path,
        prefer_gpu=False,
        allow_beat_this=False,
    )
    assert 60.0 <= rhythm.bpm <= 180.0
    assert len(rhythm.beat_anchors) >= 8
    assert len(rhythm.chords) >= 1

    transcriber = GuitarDSPTranscriber()
    raw_notes, device = transcriber.transcribe(sep.guitar_path, prefer_gpu=False)
    assert device == "cpu"
    assert len(raw_notes) >= 6
    assert all(38 <= n.pitch_midi <= 88 for n in raw_notes)
    assert all(n.duration_sec >= 0.045 for n in raw_notes)

    candidates = rank_capo_and_tunings(raw_notes, rhythm.chords, is_acoustic=True)
    assert len(candidates) >= 10
    assert candidates[0].playability_score >= candidates[-1].playability_score

    score = quantize_raw_notes(
        raw_notes=raw_notes,
        beat_anchors=rhythm.beat_anchors,
        bpm=rhythm.bpm,
        chords=rhythm.chords,
    )
    solved = solve_fingering(score)
    assert len(solved.measures) >= 2
    for measure in solved.measures:
        expected_ticks = measure.numerator * (solved.ppq * 4 // measure.denominator)
        assert sum(b.duration_tick for b in measure.beats) == expected_ticks
        for beat in measure.beats:
            if not beat.is_rest:
                strings = [n.string_number for n in beat.notes]
                assert len(strings) == len(set(strings))


def test_model_discovery_and_custom_manifest_discovery(tmp_path: Path) -> None:
    assert any(s["id"] == "htdemucs_6s" for s in list_available_separators())
    assert any(b["id"] == "dsp_onset_autocorr" for b in list_available_beat_trackers())
    assert any(t["id"] == "guitar_dsp" and t["available"] for t in list_transcribers())
    assert get_transcriber("guitar_dsp").id == "guitar_dsp"

    # Simulate a Colab-exported custom model directory matching models/custom/README.md
    model_dir = tmp_path / "my-guitar-lora-v1"
    model_dir.mkdir(parents=True)
    (model_dir / "model.onnx").write_bytes(b"fake-onnx-placeholder")
    manifest = {
        "id": "my-guitar-lora-v1",
        "display_name": "My Acoustic & Rock Guitar v1",
        "version": "1.0.0",
        "backend": "onnx",
        "checkpoint": "model.onnx",
        "sample_rate": 22050,
        "hop_length": 512,
        "min_midi": 40,
        "max_midi": 88,
        "onset_threshold": 0.5,
        "frame_threshold": 0.35,
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    discovered = discover_custom_transcribers(tmp_path)
    assert len(discovered) == 1
    assert discovered[0].id == "custom:my-guitar-lora-v1"
    assert discovered[0].name == "My Acoustic & Rock Guitar v1"
    assert discovered[0].manifest.num_pitches == 49
