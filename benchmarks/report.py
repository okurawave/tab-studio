"""Markdown report rendering and baseline-vs-candidate diff comparison."""

from __future__ import annotations

from typing import Any

from benchmarks.metrics import LOWER_IS_BETTER_METRICS, SUMMARY_METRIC_KEYS, compute_summary_delta

LAYER_KEYS: tuple[str, ...] = ("raw_transcription", "midi_export", "gp5_export")

METRIC_LABELS: dict[str, str] = {
    "pitch_f1": "Pitch F1",
    "onset_f1": "Onset F1 (±50ms)",
    "onset_f1_100ms": "Onset F1 (±100ms)",
    "note_f1": "Note F1",
    "note_f1_with_offset": "Note+Offset F1",
    "tablature_f1": "Tablature F1",
    "false_positives": "FP",
    "false_negatives": "FN",
    "bpm_error": "BPM Err",
    "bpm_abs_error": "Abs BPM Err",
    "bpm_rel_error_pct": "BPM Err %",
    "beat_f1": "Beat F1",
    "voicing_accuracy": "Voicing Acc",
    "rtf": "RTF",
    "pitch_precision": "Pitch Precision",
    "pitch_recall": "Pitch Recall",
    "onset_precision": "Onset Precision",
    "onset_recall": "Onset Recall",
    "note_precision": "Note Precision",
    "note_recall": "Note Recall",
    "note_offset_precision": "Note+Offset Precision",
    "note_offset_recall": "Note+Offset Recall",
    "tablature_precision": "Tablature Precision",
    "tablature_recall": "Tablature Recall",
    "low_freq_recall": "Low-freq Recall (MIDI<=51)",
    "string_fret_accuracy": "String/Fret Acc",
    "peak_ram_mb": "Peak RSS MB",
    "peak_ram_increment_mb": "RSS Increment MB",
    "peak_vram_mb": "Peak VRAM MB",
}


def _fmt(value: Any, *, signed: bool = False, is_int: bool = False, pct: bool = False, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    if is_int and isinstance(value, (int, float)):
        num = int(round(value))
        if signed:
            return f"{num:+d}"
        return f"{num:d}"
    fval = float(value)
    suffix = "%" if pct else ""
    if signed:
        return f"{fval:+.{digits}f}{suffix}"
    return f"{fval:.{digits}f}{suffix}"


def _fmt_metric(key: str, value: Any, *, signed: bool = False) -> str:
    if key in {"false_positives", "false_negatives"}:
        if value is not None and not isinstance(value, int) and abs(float(value) - round(float(value))) > 1e-6:
            return _fmt(value, signed=signed, digits=2)
        return _fmt(value, signed=signed, is_int=True)
    if key == "bpm_error":
        return _fmt(value, signed=True, digits=2)
    if key == "bpm_abs_error":
        return _fmt(value, signed=signed, digits=2)
    if key == "bpm_rel_error_pct":
        return _fmt(value, signed=True, pct=True, digits=2)
    if key in {"peak_ram_mb", "peak_ram_increment_mb", "peak_vram_mb"}:
        return _fmt(value, signed=signed, digits=1)
    return _fmt(value, signed=signed, digits=3)


def render_markdown_report(result: dict[str, Any]) -> str:
    """Render a benchmark run payload into a clean Markdown report."""
    env = result.get("environment") or {}
    cfg = result.get("config") or {}
    health = env.get("api_health") or {}
    caps = health.get("capabilities") or {}
    cases = result.get("cases") or []
    aggregates = result.get("aggregates") or {}

    lines: list[str] = [
        "# Tab Studio Transcription Benchmark Report",
        "",
        "## Run Metadata",
        "",
        f"- **Timestamp (UTC)**: `{result.get('timestamp_utc', 'unknown')}`",
        f"- **Git Commit**: `{env.get('git_commit') or 'unknown'}`",
        f"- **Dataset**: `{cfg.get('dataset', 'synthetic')}` (cases: `{cfg.get('case_count', len(cases))}`, seed_offset: `{cfg.get('seed_offset', 0)}`)",
        f"- **Requested backends**: transcription=`{(result.get('requested_backends') or {}).get('transcriptionBackend', '—')}`, separation=`{(result.get('requested_backends') or {}).get('separationBackend', '—')}`",
        f"- **Fallback used**: `{result.get('fallback_used')}`"
        + (
            f" ({'; '.join(result.get('fallback_reasons') or [])})"
            if result.get("fallback_reasons")
            else ""
        ),
        f"- **Peak RAM**: `{_fmt_ram(result.get('peak_ram_mb'))}`",
        f"- **Peak VRAM**: `{_fmt_vram(result.get('peak_vram_mb'), result.get('peak_vram_note'))}`",
        f"- **API Mode**: `{env.get('api_mode')}` (`{env.get('api_url')}`)",
        f"- **Capabilities**: `demucs={caps.get('demucs')}`, `basicPitch={caps.get('basicPitch')}`, `librosa={caps.get('librosa')}`, `ffmpeg={caps.get('ffmpeg')}`",
        f"- **Optional Evaluators**: `pyguitarpro={env.get('pyguitarpro_available')}` (`{env.get('pyguitarpro_version') or 'not installed'}`), `ffmpeg_cli={env.get('ffmpeg_available')}`",
        "",
        "## 1. Raw Transcription (`GET /api/v1/projects/{id}`)",
        "",
        "| Case | GT→Pred | Pitch F1 | Onset F1 (±50 / ±100ms) | Note F1 | Note+Off F1 | Tab F1 | FP / FN | BPM Err (%) | Beat F1 | Voicing Acc | RTF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for case in cases:
        case_id = case["case_id"]
        status = case.get("status")
        if status != "ok":
            reason = case.get("skip_reason") or case.get("error") or status
            lines.append(f"| `{case_id}` | — | *{status}*: {reason} | | | | | | | | | |")
            continue
        raw = (case.get("layers") or {}).get("raw_transcription") or {}
        s = raw.get("summary") or {}
        gt_n = raw.get("gt_note_count", 0)
        pred_n = raw.get("pred_note_count", 0)
        bpm_str = f"{_fmt_metric('bpm_error', s.get('bpm_error'))} ({_fmt_metric('bpm_rel_error_pct', s.get('bpm_rel_error_pct'))})"
        onset_str = f"{_fmt(s.get('onset_f1'))} / {_fmt(s.get('onset_f1_100ms'))}"
        lines.append(
            f"| `{case_id}` | {gt_n}→{pred_n} | {_fmt(s.get('pitch_f1'))} | {onset_str} "
            f"| {_fmt(s.get('note_f1'))} | {_fmt(s.get('note_f1_with_offset'))} | {_fmt(s.get('tablature_f1'))} "
            f"| {_fmt_metric('false_positives', s.get('false_positives'))} / {_fmt_metric('false_negatives', s.get('false_negatives'))} "
            f"| {bpm_str} | {_fmt(s.get('beat_f1'))} | {_fmt(s.get('voicing_accuracy'))} | {_fmt(s.get('rtf'))} |"
        )

    raw_agg = (aggregates.get("raw_transcription") or {}).get("summary") or {}
    if raw_agg:
        bpm_agg = f"{_fmt_metric('bpm_error', raw_agg.get('bpm_error'))} ({_fmt_metric('bpm_rel_error_pct', raw_agg.get('bpm_rel_error_pct'))})"
        onset_agg = f"{_fmt(raw_agg.get('onset_f1'))} / {_fmt(raw_agg.get('onset_f1_100ms'))}"
        lines.append(
            f"| **Macro Mean** | — | **{_fmt(raw_agg.get('pitch_f1'))}** | **{onset_agg}** "
            f"| **{_fmt(raw_agg.get('note_f1'))}** | **{_fmt(raw_agg.get('note_f1_with_offset'))}** | **{_fmt(raw_agg.get('tablature_f1'))}** "
            f"| **{_fmt_metric('false_positives', raw_agg.get('false_positives'))} / {_fmt_metric('false_negatives', raw_agg.get('false_negatives'))}** "
            f"| **{bpm_agg}** | **{_fmt(raw_agg.get('beat_f1'))}** | **{_fmt(raw_agg.get('voicing_accuracy'))}** | **{_fmt(raw_agg.get('rtf'))}** |"
        )

    # Layer 2 & Layer 3 export degradation tables
    lines.extend(["", "## 2. Export Layer Separation (`midi_export` & `gp5_export` vs `raw_transcription`)", ""])
    for export_key, title in (
        ("midi_export", "### 2a. MIDI Export (`POST /export/midi`)"),
        ("gp5_export", "### 2b. GP5 Export (`POST /export/gp5`)"),
    ):
        lines.extend(
            [
                title,
                "",
                "| Case | Notes | Pitch F1 (Δ) | Onset F1 (Δ) | Note F1 (Δ) | Note+Off F1 (Δ) | Tab F1 (Δ) | Beat F1 (Δ) | Voicing (Δ) | Export RTF |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for case in cases:
            case_id = case["case_id"]
            if case.get("status") != "ok":
                lines.append(f"| `{case_id}` | — | *{case.get('status')}* | | | | | | | |")
                continue
            layer = (case.get("layers") or {}).get(export_key) or {}
            if layer.get("status") != "ok":
                reason = layer.get("reason") or layer.get("status", "unavailable")
                lines.append(f"| `{case_id}` | — | *{layer.get('status', 'unavailable')}*: {reason} | | | | | | | |")
                continue
            s = layer.get("summary") or {}
            d = layer.get("delta_vs_raw") or {}

            def cell(metric_key: str) -> str:
                v = s.get(metric_key)
                dv = d.get(metric_key)
                if v is None:
                    return "N/A"
                if dv is None:
                    return _fmt(v)
                return f"{_fmt(v)} ({_fmt(dv, signed=True)})"

            lines.append(
                f"| `{case_id}` | {layer.get('pred_note_count', 0)} | {cell('pitch_f1')} | {cell('onset_f1')} "
                f"| {cell('note_f1')} | {cell('note_f1_with_offset')} | {cell('tablature_f1')} "
                f"| {cell('beat_f1')} | {cell('voicing_accuracy')} | {_fmt(s.get('rtf'))} |"
            )

        agg_exp = (aggregates.get(export_key) or {}).get("summary") or {}
        agg_delta = ((aggregates.get("export_deltas_vs_raw") or {}).get(export_key)) or {}
        if agg_exp and any(v is not None for v in agg_exp.values()):
            def agg_cell(metric_key: str) -> str:
                v = agg_exp.get(metric_key)
                dv = agg_delta.get(metric_key)
                if v is None:
                    return "N/A"
                if dv is None:
                    return f"**{_fmt(v)}**"
                return f"**{_fmt(v)} ({_fmt(dv, signed=True)})**"

            lines.append(
                f"| **Macro Mean** | — | {agg_cell('pitch_f1')} | {agg_cell('onset_f1')} "
                f"| {agg_cell('note_f1')} | {agg_cell('note_f1_with_offset')} | {agg_cell('tablature_f1')} "
                f"| {agg_cell('beat_f1')} | {agg_cell('voicing_accuracy')} | **{_fmt(agg_exp.get('rtf'))}** |"
            )
        lines.append("")

    # Engine summary if present
    engine_rows = [
        (c["case_id"], c.get("engines") or {})
        for c in cases
        if c.get("status") == "ok" and c.get("engines")
    ]
    if engine_rows:
        lines.extend(
            [
                "## 3. Pipeline Backends Used",
                "",
                "| Case | Ingest | StemSeparation | RhythmAndStructure | NoteTranscription | FingeringOptimization |",
                "|---|---|---|---|---|---|",
            ]
        )
        for case_id, engines in engine_rows:
            lines.append(
                f"| `{case_id}` | `{engines.get('Ingest', '—')}` | `{engines.get('StemSeparation', '—')}` "
                f"| `{engines.get('RhythmAndStructure', '—')}` | `{engines.get('NoteTranscription', '—')}` "
                f"| `{engines.get('FingeringOptimization', '—')}` |"
            )
        lines.append("")

    lines.extend(_extended_metric_section(cases, aggregates, result))
    return "\n".join(lines)


def _fmt_ram(value: Any) -> str:
    if not isinstance(value, dict):
        return "N/A"
    peak = value.get("peak_rss_mb")
    increment = value.get("increment_mb")
    return f"RSS peak {_fmt(peak, digits=1)} MB / increment {_fmt(increment, digits=1)} MB"


def _fmt_vram(value: Any, note: Any) -> str:
    if value is None:
        detail = str(note) if note else "null"
        return f"null ({detail})"
    if isinstance(value, dict):
        return f"{_fmt(value.get('peak_mb', value.get('peak_rss_mb')), digits=1)} MB"
    return f"{_fmt(value, digits=1)} MB"


def _pair(summary: dict[str, Any], precision_key: str, recall_key: str) -> str:
    return f"{_fmt(summary.get(precision_key))} / {_fmt(summary.get(recall_key))}"


def _extended_metric_section(
    cases: list[dict[str, Any]],
    aggregates: dict[str, Any],
    result: dict[str, Any],
) -> list[str]:
    lines = [
        "## 4. Precision / Recall, Low Frequency, Fingering, and Resources",
        "",
        "Precision / Recall are reported as `P / R`. Low-freq recall is the Note-criterion recall of ground-truth notes at MIDI <= 51 (< 160 Hz). String/Fret accuracy is the exact `(string, fret)` rate among notes that already match in pitch and onset. Oracle fingering passes the ground-truth note list to `viterbi-dp` so tablature error is separated from note detection.",
        "",
        "| Case | Pitch P/R | Onset P/R | Note P/R | Note+Off P/R | Tab P/R | Low-freq Recall | String/Fret Acc | RAM peak/Δ MB | VRAM MB | Oracle Tab F1 | Oracle Str/Fret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in cases:
        case_id = case["case_id"]
        if case.get("status") != "ok":
            reason = case.get("skip_reason") or case.get("error") or case.get("status")
            lines.append(f"| `{case_id}` | *{case.get('status')}*: {reason} | | | | | | | | | | |")
            continue
        summary = ((case.get("layers") or {}).get("raw_transcription") or {}).get("summary") or {}
        oracle = case.get("oracle_fingering") or {}
        ram = case.get("peak_ram_mb") if isinstance(case.get("peak_ram_mb"), dict) else {}
        ram_cell = f"{_fmt(ram.get('peak_rss_mb'), digits=1)} / {_fmt(ram.get('increment_mb'), digits=1)}"
        lines.append(
            f"| `{case_id}` | {_pair(summary, 'pitch_precision', 'pitch_recall')} "
            f"| {_pair(summary, 'onset_precision', 'onset_recall')} "
            f"| {_pair(summary, 'note_precision', 'note_recall')} "
            f"| {_pair(summary, 'note_offset_precision', 'note_offset_recall')} "
            f"| {_pair(summary, 'tablature_precision', 'tablature_recall')} "
            f"| {_fmt(summary.get('low_freq_recall'))} | {_fmt(summary.get('string_fret_accuracy'))} "
            f"| {ram_cell} | {_fmt_vram(case.get('peak_vram_mb'), case.get('peak_vram_note'))} "
            f"| {_fmt(oracle.get('tablature_f1'))} | {_fmt(oracle.get('string_fret_accuracy'))} |"
        )

    raw_summary = (aggregates.get("raw_transcription") or {}).get("summary") or {}
    oracle_summary = ((aggregates.get("oracle_fingering") or {}).get("summary")) or {}
    run_ram = result.get("peak_ram_mb") if isinstance(result.get("peak_ram_mb"), dict) else {}
    if raw_summary:
        lines.append(
            f"| **Macro Mean** | **{_pair(raw_summary, 'pitch_precision', 'pitch_recall')}** "
            f"| **{_pair(raw_summary, 'onset_precision', 'onset_recall')}** "
            f"| **{_pair(raw_summary, 'note_precision', 'note_recall')}** "
            f"| **{_pair(raw_summary, 'note_offset_precision', 'note_offset_recall')}** "
            f"| **{_pair(raw_summary, 'tablature_precision', 'tablature_recall')}** "
            f"| **{_fmt(raw_summary.get('low_freq_recall'))}** | **{_fmt(raw_summary.get('string_fret_accuracy'))}** "
            f"| **{_fmt(run_ram.get('peak_rss_mb'), digits=1)} / {_fmt(run_ram.get('increment_mb'), digits=1)}** "
            f"| **{_fmt_vram(result.get('peak_vram_mb'), result.get('peak_vram_note'))}** "
            f"| **{_fmt(oracle_summary.get('tablature_f1'))}** | **{_fmt(oracle_summary.get('string_fret_accuracy'))}** |"
        )
    lines.append("")

    by_condition = (aggregates.get("by_condition") or {}).get("raw_transcription") or {}
    oracle_by_condition = (aggregates.get("oracle_fingering") or {}).get("by_condition") or {}
    if by_condition or oracle_by_condition:
        lines.extend(
            [
                "## 5. Playing-condition Summary (`raw_transcription`)",
                "",
                "| Condition | Cases | Note F1 | Tab F1 | Low-freq Recall | String/Fret Acc | Oracle Tab F1 | Oracle Str/Fret |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        tags = list(dict.fromkeys([*by_condition.keys(), *oracle_by_condition.keys()]))
        for tag in tags:
            bucket = by_condition.get(tag) or {}
            summary = bucket.get("summary") or {}
            oracle_bucket = (oracle_by_condition.get(tag) or {}).get("summary") or {}
            case_ids = ", ".join(f"`{item}`" for item in (bucket.get("case_ids") or [])) or "—"
            lines.append(
                f"| `{tag}` | {case_ids} | {_fmt(summary.get('note_f1'))} | {_fmt(summary.get('tablature_f1'))} "
                f"| {_fmt(summary.get('low_freq_recall'))} | {_fmt(summary.get('string_fret_accuracy'))} "
                f"| {_fmt(oracle_bucket.get('tablature_f1'))} | {_fmt(oracle_bucket.get('string_fret_accuracy'))} |"
            )
        lines.append("")
    return lines


def compare_results(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    layers: tuple[str, ...] = LAYER_KEYS,
) -> dict[str, Any]:
    """Compare two benchmark result JSON payloads and compute metric deltas (candidate - baseline)."""
    base_cases = {c["case_id"]: c for c in (baseline.get("cases") or [])}
    cand_cases = {c["case_id"]: c for c in (candidate.get("cases") or [])}
    ordered_ids: list[str] = []
    for cid in list(base_cases.keys()) + list(cand_cases.keys()):
        if cid not in ordered_ids:
            ordered_ids.append(cid)

    per_layer: dict[str, Any] = {}
    for layer_name in layers:
        case_diffs: list[dict[str, Any]] = []
        for cid in ordered_ids:
            b_case = base_cases.get(cid)
            c_case = cand_cases.get(cid)
            b_layer = ((b_case or {}).get("layers") or {}).get(layer_name)
            c_layer = ((c_case or {}).get("layers") or {}).get(layer_name)
            b_sum = (b_layer or {}).get("summary") if (b_layer or {}).get("status") == "ok" else None
            c_sum = (c_layer or {}).get("summary") if (c_layer or {}).get("status") == "ok" else None
            delta = compute_summary_delta(b_sum, c_sum)
            case_diffs.append(
                {
                    "case_id": cid,
                    "baseline_status": (b_layer or {}).get("status") if b_layer else (b_case or {}).get("status", "missing"),
                    "candidate_status": (c_layer or {}).get("status") if c_layer else (c_case or {}).get("status", "missing"),
                    "baseline": b_sum,
                    "candidate": c_sum,
                    "delta": delta,
                }
            )
        b_agg = ((baseline.get("aggregates") or {}).get(layer_name) or {}).get("summary")
        c_agg = ((candidate.get("aggregates") or {}).get(layer_name) or {}).get("summary")
        per_layer[layer_name] = {
            "aggregate": {
                "baseline": b_agg,
                "candidate": c_agg,
                "delta": compute_summary_delta(b_agg, c_agg),
            },
            "cases": case_diffs,
        }

    return {
        "baseline_meta": {
            "timestamp_utc": baseline.get("timestamp_utc"),
            "git_commit": (baseline.get("environment") or {}).get("git_commit"),
            "api_mode": (baseline.get("environment") or {}).get("api_mode"),
        },
        "candidate_meta": {
            "timestamp_utc": candidate.get("timestamp_utc"),
            "git_commit": (candidate.get("environment") or {}).get("git_commit"),
            "api_mode": (candidate.get("environment") or {}).get("api_mode"),
        },
        "layers": per_layer,
    }


def render_comparison_markdown(diff: dict[str, Any]) -> str:
    """Render a ``compare_results`` payload as a Markdown delta table."""
    b_meta = diff.get("baseline_meta") or {}
    c_meta = diff.get("candidate_meta") or {}
    lines: list[str] = [
        "# Tab Studio Benchmark Comparison (Candidate vs Baseline)",
        "",
        f"- **Baseline**: commit `{b_meta.get('git_commit') or 'unknown'}` ({b_meta.get('timestamp_utc') or 'unknown'})",
        f"- **Candidate**: commit `{c_meta.get('git_commit') or 'unknown'}` ({c_meta.get('timestamp_utc') or 'unknown'})",
        "- **Delta convention**: `Δ = candidate - baseline` (`↑` better / `↓` worse for higher-is-better metrics; inverted for FP, FN, |BPM Err|, RTF).",
        "",
    ]

    for layer_name, layer_diff in (diff.get("layers") or {}).items():
        agg = layer_diff.get("aggregate") or {}
        b_agg = agg.get("baseline") or {}
        c_agg = agg.get("candidate") or {}
        d_agg = agg.get("delta") or {}

        lines.extend(
            [
                f"## Layer: `{layer_name}`",
                "",
                "### Macro Average Delta",
                "",
                "| Metric | Baseline | Candidate | Δ (Cand - Base) | Trend |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for key in SUMMARY_METRIC_KEYS:
            bv = b_agg.get(key)
            cv = c_agg.get(key)
            dv = d_agg.get(key)
            trend = _trend_label(key, dv)
            lines.append(
                f"| {METRIC_LABELS.get(key, key)} | {_fmt_metric(key, bv)} | {_fmt_metric(key, cv)} "
                f"| {_fmt_metric(key, dv, signed=True)} | {trend} |"
            )

        lines.extend(
            [
                "",
                "### Per-Case Δ Summary",
                "",
                "| Case | Pitch F1 Δ | Onset F1 Δ | Note F1 Δ | Note+Off F1 Δ | Tab F1 Δ | FP Δ | FN Δ | Abs BPM Err Δ | Beat F1 Δ | Voicing Δ | RTF Δ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cdiff in layer_diff.get("cases") or []:
            cid = cdiff["case_id"]
            d = cdiff.get("delta") or {}
            if cdiff.get("baseline") is None or cdiff.get("candidate") is None:
                lines.append(
                    f"| `{cid}` | *{cdiff.get('baseline_status')} → {cdiff.get('candidate_status')}* | | | | | | | | | | |"
                )
                continue
            lines.append(
                f"| `{cid}` "
                f"| {_fmt_metric('pitch_f1', d.get('pitch_f1'), signed=True)} "
                f"| {_fmt_metric('onset_f1', d.get('onset_f1'), signed=True)} "
                f"| {_fmt_metric('note_f1', d.get('note_f1'), signed=True)} "
                f"| {_fmt_metric('note_f1_with_offset', d.get('note_f1_with_offset'), signed=True)} "
                f"| {_fmt_metric('tablature_f1', d.get('tablature_f1'), signed=True)} "
                f"| {_fmt_metric('false_positives', d.get('false_positives'), signed=True)} "
                f"| {_fmt_metric('false_negatives', d.get('false_negatives'), signed=True)} "
                f"| {_fmt_metric('bpm_abs_error', d.get('bpm_abs_error'), signed=True)} "
                f"| {_fmt_metric('beat_f1', d.get('beat_f1'), signed=True)} "
                f"| {_fmt_metric('voicing_accuracy', d.get('voicing_accuracy'), signed=True)} "
                f"| {_fmt_metric('rtf', d.get('rtf'), signed=True)} |"
            )
        lines.append("")

    return "\n".join(lines)


def _trend_label(metric_key: str, delta: float | int | None) -> str:
    if delta is None:
        return "—"
    val = float(delta)
    if abs(val) < 1e-6:
        return "="
    if metric_key in {"bpm_error", "bpm_rel_error_pct"}:
        return "shift"
    if metric_key in LOWER_IS_BETTER_METRICS:
        return "better" if val < 0 else "worse"
    return "better" if val > 0 else "worse"
