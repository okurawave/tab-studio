"""Unit tests for all 11 transcription benchmark metrics and layer deltas."""

from __future__ import annotations

import pytest

from benchmarks.metrics import (
    aggregate_layer_summaries,
    compute_beat_f1,
    compute_bpm_error,
    compute_note_f1,
    compute_note_f1_with_offset,
    compute_onset_f1,
    compute_pitch_f1,
    compute_rtf,
    compute_summary_delta,
    compute_tablature_f1,
    compute_voicing_accuracy,
    evaluate_prediction,
)
from benchmarks.schema import (
    ChordAnnotation,
    GroundTruthAnnotation,
    GroundTruthNote,
    PredictedNote,
    PredictedTrack,
    derive_voicing_groups,
)


def _sample_gt() -> GroundTruthAnnotation:
    notes = [
        GroundTruthNote(onset_ms=100.0, offset_ms=500.0, midi=52, string=4, fret=2, voice=0),
        GroundTruthNote(onset_ms=600.0, offset_ms=1000.0, midi=55, string=3, fret=0, voice=0),
        # 2-note chord at 1100ms
        GroundTruthNote(onset_ms=1100.0, offset_ms=2000.0, midi=52, string=4, fret=2, voice=0),
        GroundTruthNote(onset_ms=1105.0, offset_ms=2000.0, midi=59, string=2, fret=0, voice=1),
    ]
    chords = [ChordAnnotation(symbol="Em", start_ms=100.0, end_ms=2100.0)]
    return GroundTruthAnnotation(
        case_id="unit",
        description="unit test case",
        bpm=120.0,
        beats_ms=[100.0, 600.0, 1100.0, 1600.0],
        duration_ms=2200.0,
        notes=notes,
        chords=chords,
        voicing_groups=derive_voicing_groups(notes, chords),
    )


def test_perfect_prediction_scores_perfect_on_all_11_metrics() -> None:
    gt = _sample_gt()
    pred = PredictedTrack(
        layer="raw_transcription",
        track_name="Guitar",
        instrument_kind="Guitar",
        bpm=120.0,
        beats_ms=[100.0, 600.0, 1100.0, 1600.0],
        notes=[
            PredictedNote(
                onset_ms=n.onset_ms,
                offset_ms=n.offset_ms,
                midi=n.midi,
                string=n.string,
                fret=n.fret,
            )
            for n in gt.notes
        ],
        has_fingering=True,
    )
    res = evaluate_prediction(gt, pred, processing_time_ms=440.0, stage_durations_ms={"Ingest": 40.0, "Note": 400.0})
    s = res["summary"]
    assert s["pitch_f1"] == 1.0
    assert s["onset_f1"] == 1.0
    assert s["onset_f1_100ms"] == 1.0
    assert s["note_f1"] == 1.0
    assert s["note_f1_with_offset"] == 1.0
    assert s["tablature_f1"] == 1.0
    assert s["false_positives"] == 0
    assert s["false_negatives"] == 0
    assert s["bpm_error"] == 0.0
    assert s["bpm_abs_error"] == 0.0
    assert s["bpm_rel_error_pct"] == 0.0
    assert s["beat_f1"] == 1.0
    assert s["voicing_accuracy"] == 1.0
    assert s["rtf"] == pytest.approx(0.2, abs=1e-6)


def test_pitch_f1_frame_level_overlap_and_false_harmonics() -> None:
    gt = [GroundTruthNote(onset_ms=0.0, offset_ms=100.0, midi=60)]
    # Exact match for first 50ms, plus octave harmonic for all 100ms
    pred = [
        PredictedNote(onset_ms=0.0, offset_ms=50.0, midi=60),
        PredictedNote(onset_ms=0.0, offset_ms=100.0, midi=72),
    ]
    res = compute_pitch_f1(gt, pred, duration_ms=100.0, hop_ms=10.0)
    # 10 frames: TP=5, FP=10, FN=5 -> P=5/15=1/3, R=5/10=0.5, F1=0.4
    assert res["frame_tp"] == 5
    assert res["frame_fp"] == 10
    assert res["frame_fn"] == 5
    assert res["precision"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert res["recall"] == pytest.approx(0.5, abs=1e-5)
    assert res["f1"] == pytest.approx(0.4, abs=1e-5)


def test_onset_f1_tolerances_and_optimal_bipartite_matching() -> None:
    # Two GT onsets at 100ms and 140ms; two preds at 130ms and 180ms.
    # Greedy matching 100->130 leaves 140 unmatched to 180? Wait: |140-180|=40<=50 so both match (2/2)!
    # Classic greedy trap: GT=[100, 145], Pred=[140, 192] with tol=50:
    # 100 can only match 140 (diff=40); 145 can match 140 (diff=5) or 192 (diff=47).
    # Optimal bipartite matches (100->140, 145->192) => 2 matches (F1=1.0).
    gt = [
        GroundTruthNote(onset_ms=100.0, offset_ms=200.0, midi=60),
        GroundTruthNote(onset_ms=145.0, offset_ms=245.0, midi=62),
    ]
    pred = [
        PredictedNote(onset_ms=140.0, offset_ms=240.0, midi=62),
        PredictedNote(onset_ms=192.0, offset_ms=292.0, midi=60),
    ]
    res = compute_onset_f1(gt, pred)
    assert res["matched"] == 2
    assert res["f1"] == 1.0

    # Test 50ms vs 100ms tolerance separation: 75ms offset misses ±50ms, hits ±100ms.
    gt2 = [GroundTruthNote(onset_ms=100.0, offset_ms=300.0, midi=60)]
    pred2 = [PredictedNote(onset_ms=175.0, offset_ms=375.0, midi=60)]
    res2 = compute_onset_f1(gt2, pred2)
    assert res2["f1"] == 0.0
    assert res2["f1_100ms"] == 1.0


def test_note_f1_and_fp_fn_invariants() -> None:
    gt = [
        GroundTruthNote(onset_ms=100.0, offset_ms=400.0, midi=52),
        GroundTruthNote(onset_ms=500.0, offset_ms=800.0, midi=55),
        GroundTruthNote(onset_ms=900.0, offset_ms=1200.0, midi=59),
    ]
    pred = [
        PredictedNote(onset_ms=110.0, offset_ms=400.0, midi=52),  # TP
        PredictedNote(onset_ms=510.0, offset_ms=800.0, midi=67),  # +1 oct (FP, PC match)
        PredictedNote(onset_ms=1500.0, offset_ms=1700.0, midi=70),  # spurious FP
        PredictedNote(onset_ms=1600.0, offset_ms=1800.0, midi=72),  # spurious FP
    ]
    note_res = compute_note_f1(gt, pred)
    assert note_res["matched"] == 1
    assert note_res["precision"] == pytest.approx(0.25)
    assert note_res["recall"] == pytest.approx(1.0 / 3.0)
    assert note_res["pitch_class_f1"] > note_res["f1"]

    gt_obj = GroundTruthAnnotation(
        case_id="x",
        description="",
        bpm=120.0,
        beats_ms=[],
        duration_ms=2000.0,
        notes=gt,
    )
    pred_obj = PredictedTrack(
        layer="raw_transcription",
        track_name="G",
        instrument_kind="Guitar",
        bpm=120.0,
        beats_ms=[],
        notes=pred,
    )
    ev = evaluate_prediction(gt_obj, pred_obj, processing_time_ms=100.0)
    assert ev["summary"]["false_positives"] == len(pred) - 1 == 3
    assert ev["summary"]["false_negatives"] == len(gt) - 1 == 2


def test_note_f1_with_offset_mir_eval_criterion() -> None:
    # Short note: duration=150ms -> offset tol = max(50, 30) = 50ms.
    # Long note: duration=1000ms -> offset tol = max(50, 200) = 200ms.
    gt = [
        GroundTruthNote(onset_ms=100.0, offset_ms=250.0, midi=60),
        GroundTruthNote(onset_ms=500.0, offset_ms=1500.0, midi=64),
    ]
    pred_pass = [
        PredictedNote(onset_ms=110.0, offset_ms=295.0, midi=60),   # offset err 45ms <= 50ms
        PredictedNote(onset_ms=510.0, offset_ms=1690.0, midi=64),  # offset err 190ms <= 200ms
    ]
    assert compute_note_f1_with_offset(gt, pred_pass)["f1"] == 1.0

    pred_fail = [
        PredictedNote(onset_ms=110.0, offset_ms=310.0, midi=60),   # offset err 60ms > 50ms
        PredictedNote(onset_ms=510.0, offset_ms=1720.0, midi=64),  # offset err 220ms > 200ms
    ]
    assert compute_note_f1_with_offset(gt, pred_fail)["f1"] == 0.0


def test_tablature_f1_string_fret_sensitivity_and_midi_na() -> None:
    gt = [
        GroundTruthNote(onset_ms=100.0, offset_ms=400.0, midi=52, string=4, fret=2),
        GroundTruthNote(onset_ms=500.0, offset_ms=800.0, midi=55, string=3, fret=0),
    ]
    # Same MIDI pitch (52), wrong string/fret (5th string 7th fret instead of 4th string 2nd fret).
    pred = [
        PredictedNote(onset_ms=100.0, offset_ms=400.0, midi=52, string=5, fret=7),
        PredictedNote(onset_ms=500.0, offset_ms=800.0, midi=55, string=3, fret=0),
    ]
    tab = compute_tablature_f1(gt, pred, has_fingering=True)
    assert tab["applicable"] is True
    assert tab["matched"] == 1
    assert tab["f1"] == pytest.approx(0.5)

    # MIDI layer without fingering -> applicable=False, f1=None
    midi_tab = compute_tablature_f1(gt, pred, has_fingering=False, unavailable_reason="No fingering in MIDI")
    assert midi_tab["applicable"] is False
    assert midi_tab["f1"] is None
    assert "MIDI" in midi_tab["reason"]


def test_bpm_error_beat_f1_voicing_accuracy_and_rtf() -> None:
    bpm = compute_bpm_error(116.5, 120.0)
    assert bpm["signed_error_bpm"] == pytest.approx(-3.5)
    assert bpm["abs_error_bpm"] == pytest.approx(3.5)
    assert bpm["rel_error_pct"] == pytest.approx(-3.5 / 120.0 * 100.0, abs=1e-3)

    beat = compute_beat_f1([100.0, 600.0, 1100.0], [160.0, 680.0, 1105.0], tolerance_ms=70.0)
    # 100->160 (60<=70), 600->680 (80>70 miss), 1100->1105 (5<=70) => 2/3
    assert beat["matched"] == 2
    assert beat["f1"] == pytest.approx(2.0 / 3.0, abs=1e-5)

    gt = _sample_gt()
    # Voicing group has {52, 59} at 1100..1105ms. Predict {52, 59, 64} -> Jaccard = 2/3, recall = 1.0, exact = 0.0.
    pred_notes = [
        PredictedNote(onset_ms=1100.0, offset_ms=1500.0, midi=52),
        PredictedNote(onset_ms=1102.0, offset_ms=1500.0, midi=59),
        PredictedNote(onset_ms=1104.0, offset_ms=1500.0, midi=64),
    ]
    voicing = compute_voicing_accuracy(gt, pred_notes)
    assert voicing["applicable"] is True
    assert voicing["accuracy"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert voicing["chord_tone_recall"] == 1.0
    assert voicing["exact_match_rate"] == 0.0

    # Monophonic GT has no voicing groups -> applicable=False
    mono_gt = GroundTruthAnnotation(case_id="m", description="", bpm=120.0, beats_ms=[], duration_ms=1000.0)
    assert compute_voicing_accuracy(mono_gt, pred_notes)["applicable"] is False

    rtf = compute_rtf(500.0, 2000.0, stage_durations_ms={"a": 100.0, "b": 350.0})
    assert rtf["rtf"] == pytest.approx(0.25)
    assert rtf["stage_time_ms"] == pytest.approx(450.0)


def test_summary_delta_and_aggregate_layer_summaries() -> None:
    base = {"pitch_f1": 0.2, "note_f1": 0.1, "false_positives": 20, "tablature_f1": 0.1, "voicing_accuracy": None}
    cand = {"pitch_f1": 0.5, "note_f1": 0.4, "false_positives": 5, "tablature_f1": None, "voicing_accuracy": 0.8}
    delta = compute_summary_delta(base, cand)
    assert delta["pitch_f1"] == pytest.approx(0.3)
    assert delta["note_f1"] == pytest.approx(0.3)
    assert delta["false_positives"] == -15
    assert delta["tablature_f1"] is None
    assert delta["voicing_accuracy"] is None

    agg = aggregate_layer_summaries(
        [
            {"status": "ok", "layers": {"raw_transcription": {"status": "ok", "summary": {"note_f1": 0.2, "false_positives": 10}}}},
            {"status": "ok", "layers": {"raw_transcription": {"status": "ok", "summary": {"note_f1": 0.6, "false_positives": 2}}}},
            {"status": "skipped", "layers": {}},
        ],
        "raw_transcription",
    )
    assert agg["evaluated_cases"] == 2
    assert agg["summary"]["note_f1"] == pytest.approx(0.4)
    assert agg["summary"]["false_positives"] == pytest.approx(6.0)
