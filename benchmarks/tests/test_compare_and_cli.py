"""End-to-end tests for CLI run, compare, and Markdown report rendering."""

from __future__ import annotations

import json

import pytest

from benchmarks.cli import main as cli_main
from benchmarks.report import compare_results, render_comparison_markdown, render_markdown_report


def test_cli_run_records_backend_selection_and_extended_metrics(tmp_path) -> None:
    out_dir = tmp_path / "backend_run"
    rc = cli_main(
        [
            "run",
            "--cases",
            "sine_basic",
            "--transcription-backend",
            "dsp",
            "--separation-backend",
            "none",
            "--output-dir",
            str(out_dir),
            "--quiet",
        ]
    )
    assert rc == 0
    payload = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert payload["requested_backends"] == {
        "transcriptionBackend": "dsp",
        "separationBackend": "none",
    }
    assert payload["fallback_used"] is False
    assert payload["fallback_reasons"] == []
    assert payload["active_backends"]["StemSeparation"] == "none-bypass"
    assert payload["active_backends"]["NoteTranscription"] == "dsp-stft-peaks"
    assert payload["peak_vram_mb"] is None
    assert "CPU" in (payload["peak_vram_note"] or "")
    assert payload["peak_ram_mb"]["peak_rss_mb"] > 0
    case = payload["cases"][0]
    assert case["fallback_used"] is False
    assert case["active_backends"]["StemSeparation"] == "none-bypass"
    summary = case["layers"]["raw_transcription"]["summary"]
    for key in (
        "pitch_precision",
        "pitch_recall",
        "onset_precision",
        "onset_recall",
        "note_precision",
        "note_recall",
        "note_offset_precision",
        "note_offset_recall",
        "tablature_precision",
        "tablature_recall",
        "string_fret_accuracy",
        "peak_ram_mb",
    ):
        assert key in summary
    assert summary["peak_vram_mb"] is None
    assert case["oracle_fingering"]["status"] == "ok"
    assert case["oracle_fingering"]["engine"] == "viterbi-dp"
    assert "sine" in payload["aggregates"]["by_condition"]["raw_transcription"]
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "none-bypass" in report
    assert "Oracle Tab F1" in report
    assert "Low-freq Recall" in report


def test_cli_list_cases(capsys) -> None:
    rc = cli_main(["list-cases"])
    assert rc == 0
    out = capsys.readouterr().out
    for name in (
        "sine_basic",
        "ks_clean_mono",
        "ks_arpeggio_chords",
        "ks_overdrive_power",
        "ks_band_mix",
        "youtube_compressed",
    ):
        assert name in out


def test_cli_run_and_compare_end_to_end(tmp_path) -> None:
    out_dir = tmp_path / "run_a"
    rc = cli_main(
        [
            "run",
            "--cases",
            "sine_basic",
            "--output-dir",
            str(out_dir),
            "--quiet",
        ]
    )
    assert rc == 0
    json_a = out_dir / "results.json"
    md_a = out_dir / "report.md"
    assert json_a.is_file()
    assert md_a.is_file()

    payload_a = json.loads(json_a.read_text(encoding="utf-8"))
    assert len(payload_a["cases"]) == 1
    case_a = payload_a["cases"][0]
    assert case_a["case_id"] == "sine_basic"
    assert case_a["status"] == "ok"
    assert set(case_a["layers"].keys()) == {"raw_transcription", "midi_export", "gp5_export"}

    raw_summary = case_a["layers"]["raw_transcription"]["summary"]
    for key in (
        "pitch_f1",
        "onset_f1",
        "onset_f1_100ms",
        "note_f1",
        "note_f1_with_offset",
        "tablature_f1",
        "false_positives",
        "false_negatives",
        "bpm_error",
        "beat_f1",
        "voicing_accuracy",
        "rtf",
    ):
        assert key in raw_summary

    assert case_a["layers"]["midi_export"]["delta_vs_raw"] is not None
    assert case_a["layers"]["midi_export"]["summary"]["tablature_f1"] is None

    # Create a synthetic improved candidate JSON and verify compare CLI & diff values.
    payload_b = json.loads(json.dumps(payload_a))
    payload_b["cases"][0]["layers"]["raw_transcription"]["summary"]["note_f1"] = min(
        1.0, (raw_summary["note_f1"] or 0.0) + 0.25
    )
    payload_b["aggregates"]["raw_transcription"]["summary"]["note_f1"] = min(
        1.0, (raw_summary["note_f1"] or 0.0) + 0.25
    )
    json_b = tmp_path / "candidate.json"
    json_b.write_text(json.dumps(payload_b, indent=2), encoding="utf-8")

    diff_md = tmp_path / "diff.md"
    diff_json = tmp_path / "diff.json"
    rc_cmp = cli_main(
        [
            "compare",
            str(json_a),
            str(json_b),
            "--md-out",
            str(diff_md),
            "--json-out",
            str(diff_json),
            "--quiet",
        ]
    )
    assert rc_cmp == 0
    assert diff_md.is_file()
    assert diff_json.is_file()

    diff_data = json.loads(diff_json.read_text(encoding="utf-8"))
    raw_delta = diff_data["layers"]["raw_transcription"]["aggregate"]["delta"]["note_f1"]
    assert raw_delta == pytest.approx(
        payload_b["aggregates"]["raw_transcription"]["summary"]["note_f1"] - raw_summary["note_f1"],
        abs=1e-5,
    )
    md_text = diff_md.read_text(encoding="utf-8")
    assert "Benchmark Comparison" in md_text
    assert "`sine_basic`" in md_text

    # Smoke check report rendering with skipped and unavailable cases.
    payload_mixed = json.loads(json.dumps(payload_a))
    payload_mixed["cases"].append(
        {"case_id": "youtube_compressed", "status": "skipped", "skip_reason": "ffmpeg missing", "layers": {}}
    )
    rendered = render_markdown_report(payload_mixed)
    assert "ffmpeg missing" in rendered
    cmp_text = render_comparison_markdown(compare_results(payload_a, payload_b))
    assert "raw_transcription" in cmp_text
