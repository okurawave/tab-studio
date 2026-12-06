"""Extended benchmark metrics: precision/recall, low frequency, fingering, resources, backends."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest

from benchmarks.cases import STANDARD_CASE_SPECS
from benchmarks.cli import build_parser
from benchmarks.metrics import (
    aggregate_by_playing_condition,
    aggregate_oracle_fingering,
    compute_low_freq_recall,
    compute_string_fret_accuracy,
    evaluate_prediction,
)
from benchmarks.oracle import evaluate_oracle_fingering
from benchmarks import resources as resource_monitor
from benchmarks.resources import CPU_VRAM_NOTE, ResourceMonitor, resources_for_remote_transport
from benchmarks.runner import evaluate_case
from benchmarks.schema import BenchmarkCase, GroundTruthAnnotation, GroundTruthNote, PredictedNote, PredictedTrack


def _track(notes: list[PredictedNote], *, has_fingering: bool = True) -> PredictedTrack:
    return PredictedTrack(
        layer="raw_transcription",
        track_name="Guitar",
        instrument_kind="Guitar",
        bpm=120.0,
        beats_ms=[0.0, 500.0],
        notes=notes,
        has_fingering=has_fingering,
    )


def test_precision_recall_low_frequency_and_string_fret_are_explicit() -> None:
    gt = GroundTruthAnnotation(
        case_id="low",
        description="low and mid",
        bpm=120.0,
        beats_ms=[0.0, 500.0, 1000.0],
        duration_ms=1500.0,
        notes=[
            GroundTruthNote(onset_ms=0.0, offset_ms=400.0, midi=40, string=6, fret=0),
            GroundTruthNote(onset_ms=500.0, offset_ms=900.0, midi=40, string=6, fret=0),
            GroundTruthNote(onset_ms=1000.0, offset_ms=1400.0, midi=64, string=1, fret=0),
        ],
        tags=["clean_mono"],
    )
    pred = _track(
        [
            PredictedNote(onset_ms=10.0, offset_ms=400.0, midi=40, string=6, fret=0),
            PredictedNote(onset_ms=1005.0, offset_ms=1400.0, midi=64, string=1, fret=3),
            PredictedNote(onset_ms=20.0, offset_ms=200.0, midi=52, string=4, fret=2),
        ]
    )
    low = compute_low_freq_recall(gt.notes, pred.notes)
    assert low["applicable"] is True
    assert low["gt_count"] == 2
    assert low["matched"] == 1
    assert low["recall"] == 0.5

    fretting = compute_string_fret_accuracy(gt.notes, pred.notes)
    assert fretting["matched_pitch_time"] == 2
    assert fretting["exact"] == 1
    assert fretting["accuracy"] == 0.5

    summary = evaluate_prediction(gt, pred, processing_time_ms=100.0)["summary"]
    assert summary["pitch_precision"] is not None
    assert summary["pitch_recall"] is not None
    assert summary["onset_precision"] is not None
    assert summary["onset_recall"] is not None
    assert summary["note_precision"] == pytest.approx(2 / 3, abs=1e-5)
    assert summary["note_recall"] == pytest.approx(2 / 3, abs=1e-5)
    assert summary["note_offset_precision"] is not None
    assert summary["note_offset_recall"] is not None
    assert summary["tablature_precision"] is not None
    assert summary["tablature_recall"] is not None
    assert summary["low_freq_recall"] == 0.5
    assert summary["string_fret_accuracy"] == 0.5
    assert summary["peak_ram_mb"] is None
    assert summary["peak_vram_mb"] is None


def test_low_freq_recall_is_null_without_low_notes() -> None:
    result = compute_low_freq_recall(
        [GroundTruthNote(onset_ms=0.0, offset_ms=100.0, midi=64, string=1, fret=0)],
        [],
    )
    assert result["applicable"] is False
    assert result["recall"] is None
    assert "160" in result["reason"]


def test_oracle_fingering_scores_ground_truth_notes_without_detection_error() -> None:
    gt = GroundTruthAnnotation(
        case_id="oracle-open-e",
        description="open low E",
        bpm=120.0,
        beats_ms=[0.0, 500.0],
        duration_ms=800.0,
        notes=[GroundTruthNote(onset_ms=0.0, offset_ms=400.0, midi=40, string=6, fret=0)],
        tags=["clean_mono"],
    )
    oracle = evaluate_oracle_fingering(gt, generation_mode="OptimizedFingering")
    assert oracle["status"] == "ok"
    assert oracle["engine"] == "viterbi-dp"
    assert oracle["mode"] == "OptimizedFingering"
    assert oracle["tablature_f1"] == 1.0
    assert oracle["tablature_precision"] == 1.0
    assert oracle["tablature_recall"] == 1.0
    assert oracle["string_fret_accuracy"] == 1.0
    assert oracle["pitch_time_matched"] == 1


def test_condition_and_oracle_aggregation_follow_playing_tags() -> None:
    def case(case_id: str, tag: str, note_f1: float) -> dict:
        return {
            "case_id": case_id,
            "status": "ok",
            "ground_truth": {"tags": [tag, "synthetic"]},
            "oracle_fingering": {
                "status": "ok",
                "tablature_f1": note_f1,
                "tablature_precision": note_f1,
                "tablature_recall": note_f1,
                "string_fret_accuracy": note_f1,
            },
            "layers": {
                "raw_transcription": {
                    "status": "ok",
                    "summary": {"note_f1": note_f1, "low_freq_recall": note_f1},
                }
            },
        }

    cases = [
        case("ks_clean_mono", "clean_mono", 0.4),
        case("ks_overdrive_power", "overdrive", 0.8),
    ]
    grouped = aggregate_by_playing_condition(cases, "raw_transcription")
    assert grouped["clean_mono"]["case_ids"] == ["ks_clean_mono"]
    assert grouped["clean_mono"]["summary"]["note_f1"] == 0.4
    assert grouped["overdrive"]["summary"]["low_freq_recall"] == 0.8
    assert "synthetic" not in grouped
    oracle = aggregate_oracle_fingering(cases)
    assert oracle["engine"] == "viterbi-dp"
    assert oracle["summary"]["tablature_f1"] == 0.6
    assert oracle["by_condition"]["clean_mono"]["summary"]["string_fret_accuracy"] == 0.4


def test_resource_monitor_reports_rss_and_null_vram_on_cpu() -> None:
    with ResourceMonitor(interval_s=0.01) as monitor:
        time.sleep(0.03)
    snapshot = monitor.snapshot()
    assert snapshot["peak_ram_mb"]["peak_rss_mb"] is not None
    assert snapshot["peak_ram_mb"]["peak_rss_mb"] > 0
    assert snapshot["peak_ram_mb"]["increment_mb"] is not None
    assert snapshot["peak_ram_mb"]["increment_mb"] >= 0
    assert snapshot["peak_vram_mb"] is None
    assert snapshot["peak_vram_note"] == CPU_VRAM_NOTE
    assert "CPU" in snapshot["peak_vram_note"]
    assert "null" in snapshot["peak_vram_note"]


def test_cli_accepts_transcription_and_separation_backends() -> None:
    args = build_parser().parse_args(
        ["run", "--transcription-backend", "basic-pitch-onnx", "--separation-backend", "none"]
    )
    assert args.transcription_backend == "basic-pitch-onnx"
    assert args.separation_backend == "none"
    rejected = False
    try:
        build_parser().parse_args(["run", "--separation-backend", "bypass"])
    except SystemExit:
        rejected = True
    assert rejected is True


def test_vram_prefers_process_nvidia_smi_over_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def max_memory_allocated() -> int:
            return 999 * 1024 * 1024

        @staticmethod
        def reset_peak_memory_stats() -> None:
            return None

    monkeypatch.setattr(resource_monitor, "torch", SimpleNamespace(cuda=_Cuda()))
    monkeypatch.setenv("TABSTUDIO_ML_DEVICE", "auto")

    def fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        assert "--query-compute-apps=pid,used_memory" in cmd
        return SimpleNamespace(returncode=0, stdout=f"{os.getpid()}, 640\n")

    monkeypatch.setattr(resource_monitor.subprocess, "run", fake_run)
    with ResourceMonitor(interval_s=0.01) as monitor:
        pass
    snapshot = monitor.snapshot()
    assert snapshot["cuda_backend"] == "nvidia-smi"
    assert snapshot["peak_vram_mb"] == 640.0
    assert snapshot["peak_vram_note"] is None


def test_torch_vram_is_labeled_when_nvidia_smi_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def max_memory_allocated() -> int:
            return 0

        @staticmethod
        def reset_peak_memory_stats() -> None:
            return None

    monkeypatch.setattr(resource_monitor, "torch", SimpleNamespace(cuda=_Cuda()))
    monkeypatch.setenv("TABSTUDIO_ML_DEVICE", "cuda")

    def fake_run(*_args: object, **_kwargs: object) -> SimpleNamespace:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(resource_monitor.subprocess, "run", fake_run)
    with ResourceMonitor(interval_s=0.01) as monitor:
        pass
    snapshot = monitor.snapshot()
    assert snapshot["cuda_backend"] == "torch"
    assert snapshot["peak_vram_mb"] == 0.0
    assert snapshot["peak_vram_note"] is not None
    assert "ONNX Runtime" in snapshot["peak_vram_note"]
    assert "PyTorch" in snapshot["peak_vram_note"]


def test_http_transport_does_not_record_client_rss(tmp_path) -> None:
    wav = tmp_path / "tone.wav"
    wav.write_bytes(b"not-decoded")
    case = BenchmarkCase(
        case_id="http-mem",
        ground_truth=GroundTruthAnnotation(
            case_id="http-mem",
            description="remote",
            bpm=120.0,
            beats_ms=[0.0],
            duration_ms=500.0,
            notes=[GroundTruthNote(onset_ms=0.0, offset_ms=200.0, midi=40, string=6, fret=0)],
        ),
        audio_path=wav,
    )

    class _Http:
        mode_label = "http-server"
        base_url = "http://127.0.0.1:9"

        def post_file_json(self, _path: str, **_kwargs: object) -> dict:
            return {"project": {"projectId": "p1"}, "job": {"jobId": "j1"}}

        def get_json(self, _path: str) -> dict:
            return {
                "status": "Failed",
                "error": "stopped",
                "requestedBackends": {},
                "activeBackends": {},
                "fallbackUsed": False,
                "fallbackReasons": [],
            }

        def post_bytes(self, _path: str) -> bytes:
            raise AssertionError("export should not run after a failed job")

        def delete(self, _path: str) -> None:
            return None

        def close(self) -> None:
            return None

    result = evaluate_case(_Http(), case, cleanup_project=True)  # type: ignore[arg-type]
    assert result["status"] == "failed"
    assert result["peak_ram_mb"] is None
    assert result["peak_vram_mb"] is None
    assert result["peak_vram_note"] == resources_for_remote_transport()["peak_vram_note"]
    assert "HTTP" in result["peak_vram_note"]
    assert "null" in result["peak_vram_note"]


def test_standard_cases_carry_playing_condition_tags() -> None:
    assert "sine" in STANDARD_CASE_SPECS["sine_basic"].tags
    assert "clean_mono" in STANDARD_CASE_SPECS["ks_clean_mono"].tags
    assert "chords_arpeggio" in STANDARD_CASE_SPECS["ks_arpeggio_chords"].tags
    assert "overdrive" in STANDARD_CASE_SPECS["ks_overdrive_power"].tags
    assert "band_mix" in STANDARD_CASE_SPECS["ks_band_mix"].tags
    assert "compressed" in STANDARD_CASE_SPECS["youtube_compressed"].tags
