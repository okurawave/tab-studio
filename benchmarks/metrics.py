"""Strict calculation of all 11 transcription benchmark metrics and layer deltas."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.schema import GroundTruthAnnotation, GroundTruthNote, PredictedNote, PredictedTrack

PITCH_FRAME_HOP_MS = 10.0
ONSET_TOLERANCE_PRIMARY_MS = 50.0
ONSET_TOLERANCE_REF_MS = 100.0
OFFSET_MIN_TOLERANCE_MS = 50.0
OFFSET_RATIO_TOLERANCE = 0.20
BEAT_TOLERANCE_MS = 70.0
VOICING_ONSET_TOLERANCE_MS = 50.0

_MATCH_REWARD = 1e7
_INFEASIBLE_COST = 1e12


def _prf(matched: int, gt_count: int, pred_count: int) -> tuple[float, float, float]:
    if gt_count == 0 and pred_count == 0:
        return 1.0, 1.0, 1.0
    precision = float(matched) / float(pred_count) if pred_count > 0 else 0.0
    recall = float(matched) / float(gt_count) if gt_count > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return precision, recall, f1


def _optimal_bipartite_match(
    gt_count: int,
    pred_count: int,
    edges: list[tuple[int, int, float]],
) -> list[tuple[int, int, float]]:
    """Find maximum-cardinality 1-to-1 matching minimizing total tie-break edge cost.

    Constructs an ``N x (M + N)`` rectangular assignment matrix where columns ``0..M-1``
    are predicted items (valid edge cost ``-MATCH_REWARD + cost``, invalid ``INFEASIBLE``)
    and columns ``M..M+N-1`` are zero-cost unmatched slots.
    """
    if gt_count == 0 or pred_count == 0 or not edges:
        return []

    cost = np.full((gt_count, pred_count + gt_count), _INFEASIBLE_COST, dtype=np.float64)
    for row in range(gt_count):
        cost[row, pred_count + row] = 0.0
    edge_lookup: dict[tuple[int, int], float] = {}
    for i, j, weight in edges:
        edge_cost = -_MATCH_REWARD + float(weight)
        if edge_cost < cost[i, j]:
            cost[i, j] = edge_cost
            edge_lookup[(i, j)] = float(weight)

    row_ind, col_ind = linear_sum_assignment(cost)
    matches: list[tuple[int, int, float]] = []
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if c < pred_count and (r, c) in edge_lookup:
            matches.append((r, c, edge_lookup[(r, c)]))
    return matches


def compute_pitch_f1(
    gt_notes: list[GroundTruthNote],
    pred_notes: list[PredictedNote],
    *,
    duration_ms: float,
    hop_ms: float = PITCH_FRAME_HOP_MS,
) -> dict[str, Any]:
    """Metric 1: Frame-level multi-pitch Precision/Recall/F1 on a 10ms hop grid.

    At each frame center ``t = (k + 0.5) * hop_ms``, active MIDI pitch sets ``G_t`` and
    ``P_t`` are compared and micro-averaged across the piece duration.
    """
    max_ms = max(
        float(duration_ms),
        max((n.offset_ms for n in gt_notes), default=0.0),
        max((n.offset_ms for n in pred_notes), default=0.0),
    )
    frame_count = max(1, int(math.ceil(max_ms / hop_ms)))
    gt_frames: list[set[int]] = [set() for _ in range(frame_count)]
    pred_frames: list[set[int]] = [set() for _ in range(frame_count)]

    for note in gt_notes:
        start_idx = max(0, int(math.floor(note.onset_ms / hop_ms)))
        end_idx = min(frame_count, max(start_idx + 1, int(math.ceil(note.offset_ms / hop_ms))))
        for idx in range(start_idx, end_idx):
            gt_frames[idx].add(note.midi)

    for note in pred_notes:
        start_idx = max(0, int(math.floor(note.onset_ms / hop_ms)))
        end_idx = min(frame_count, max(start_idx + 1, int(math.ceil(note.offset_ms / hop_ms))))
        for idx in range(start_idx, end_idx):
            pred_frames[idx].add(note.midi)

    tp = 0
    fp = 0
    fn = 0
    for g_set, p_set in zip(gt_frames, pred_frames):
        inter = len(g_set & p_set)
        tp += inter
        fp += len(p_set) - inter
        fn += len(g_set) - inter

    precision, recall, f1 = _prf(tp, tp + fn, tp + fp)
    return {
        "f1": round(f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "hop_ms": hop_ms,
        "frame_count": frame_count,
        "frame_tp": tp,
        "frame_fp": fp,
        "frame_fn": fn,
    }


def compute_onset_f1(
    gt_notes: list[GroundTruthNote],
    pred_notes: list[PredictedNote],
    *,
    primary_tolerance_ms: float = ONSET_TOLERANCE_PRIMARY_MS,
    ref_tolerance_ms: float = ONSET_TOLERANCE_REF_MS,
) -> dict[str, Any]:
    """Metric 2: Onset-only 1-to-1 matching at ±50ms (primary) and ±100ms (reference)."""
    primary = _match_onsets(gt_notes, pred_notes, primary_tolerance_ms)
    reference = _match_onsets(gt_notes, pred_notes, ref_tolerance_ms)
    return {
        "f1": primary["f1"],
        "precision": primary["precision"],
        "recall": primary["recall"],
        "matched": primary["matched"],
        "tolerance_ms": primary_tolerance_ms,
        "mean_abs_error_ms": primary["mean_abs_error_ms"],
        "f1_100ms": reference["f1"],
        "precision_100ms": reference["precision"],
        "recall_100ms": reference["recall"],
        "matched_100ms": reference["matched"],
        "ref_tolerance_ms": ref_tolerance_ms,
    }


def _match_onsets(
    gt_notes: list[GroundTruthNote],
    pred_notes: list[PredictedNote],
    tolerance_ms: float,
) -> dict[str, Any]:
    edges: list[tuple[int, int, float]] = []
    for i, gt in enumerate(gt_notes):
        for j, pred in enumerate(pred_notes):
            diff = abs(pred.onset_ms - gt.onset_ms)
            if diff <= tolerance_ms + 1e-9:
                edges.append((i, j, diff))
    matches = _optimal_bipartite_match(len(gt_notes), len(pred_notes), edges)
    precision, recall, f1 = _prf(len(matches), len(gt_notes), len(pred_notes))
    mean_err = round(float(np.mean([err for _, _, err in matches])), 4) if matches else None
    return {
        "f1": round(f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "matched": len(matches),
        "mean_abs_error_ms": mean_err,
    }


def compute_note_f1(
    gt_notes: list[GroundTruthNote],
    pred_notes: list[PredictedNote],
    *,
    tolerance_ms: float = ONSET_TOLERANCE_PRIMARY_MS,
    ref_tolerance_ms: float = ONSET_TOLERANCE_REF_MS,
) -> dict[str, Any]:
    """Metric 3: Note F1 (exact MIDI pitch + onset within ±50ms), plus ±100ms & pitch-class refs."""
    primary = _match_notes_by_pitch(gt_notes, pred_notes, tolerance_ms=tolerance_ms, pitch_class_only=False)
    ref_100 = _match_notes_by_pitch(gt_notes, pred_notes, tolerance_ms=ref_tolerance_ms, pitch_class_only=False)
    pc_50 = _match_notes_by_pitch(gt_notes, pred_notes, tolerance_ms=tolerance_ms, pitch_class_only=True)
    return {
        "f1": primary["f1"],
        "precision": primary["precision"],
        "recall": primary["recall"],
        "matched": primary["matched"],
        "tolerance_ms": tolerance_ms,
        "mean_abs_onset_error_ms": primary["mean_abs_onset_error_ms"],
        "f1_100ms": ref_100["f1"],
        "pitch_class_f1": pc_50["f1"],
    }


def _match_notes_by_pitch(
    gt_notes: list[GroundTruthNote],
    pred_notes: list[PredictedNote],
    *,
    tolerance_ms: float,
    pitch_class_only: bool,
) -> dict[str, Any]:
    # Partition by pitch (or pitch class) so the bipartite graph decomposes cleanly.
    gt_buckets: dict[int, list[GroundTruthNote]] = {}
    pred_buckets: dict[int, list[PredictedNote]] = {}
    for gt in gt_notes:
        key = gt.midi % 12 if pitch_class_only else gt.midi
        gt_buckets.setdefault(key, []).append(gt)
    for pred in pred_notes:
        key = pred.midi % 12 if pitch_class_only else pred.midi
        pred_buckets.setdefault(key, []).append(pred)

    all_errors: list[float] = []
    total_matched = 0
    for key, g_list in gt_buckets.items():
        p_list = pred_buckets.get(key)
        if not p_list:
            continue
        edges: list[tuple[int, int, float]] = []
        for i, gt in enumerate(g_list):
            for j, pred in enumerate(p_list):
                diff = abs(pred.onset_ms - gt.onset_ms)
                if diff <= tolerance_ms + 1e-9:
                    edges.append((i, j, diff))
        matches = _optimal_bipartite_match(len(g_list), len(p_list), edges)
        total_matched += len(matches)
        all_errors.extend(err for _, _, err in matches)

    precision, recall, f1 = _prf(total_matched, len(gt_notes), len(pred_notes))
    mean_err = round(float(np.mean(all_errors)), 4) if all_errors else None
    return {
        "f1": round(f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "matched": total_matched,
        "mean_abs_onset_error_ms": mean_err,
    }


def compute_note_f1_with_offset(
    gt_notes: list[GroundTruthNote],
    pred_notes: list[PredictedNote],
    *,
    onset_tolerance_ms: float = ONSET_TOLERANCE_PRIMARY_MS,
    offset_min_tolerance_ms: float = OFFSET_MIN_TOLERANCE_MS,
    offset_ratio_tolerance: float = OFFSET_RATIO_TOLERANCE,
) -> dict[str, Any]:
    """Metric 4: Note F1 with Offset following mir_eval.transcription standards.

    A pair matches iff:
    - ``pred.midi == gt.midi``
    - ``|pred.onset_ms - gt.onset_ms| <= onset_tolerance_ms`` (50ms)
    - ``|pred.offset_ms - gt.offset_ms| <= max(offset_min_tolerance_ms, offset_ratio_tolerance * gt.duration_ms)``
      (i.e. ``max(50ms, 20% of GT note duration)``).
    """
    gt_buckets: dict[int, list[GroundTruthNote]] = {}
    pred_buckets: dict[int, list[PredictedNote]] = {}
    for gt in gt_notes:
        gt_buckets.setdefault(gt.midi, []).append(gt)
    for pred in pred_notes:
        pred_buckets.setdefault(pred.midi, []).append(pred)

    total_matched = 0
    offset_errors: list[float] = []
    for pitch, g_list in gt_buckets.items():
        p_list = pred_buckets.get(pitch)
        if not p_list:
            continue
        edges: list[tuple[int, int, float]] = []
        for i, gt in enumerate(g_list):
            offset_tol = max(offset_min_tolerance_ms, offset_ratio_tolerance * gt.duration_ms)
            for j, pred in enumerate(p_list):
                onset_diff = abs(pred.onset_ms - gt.onset_ms)
                if onset_diff > onset_tolerance_ms + 1e-9:
                    continue
                offset_diff = abs(pred.offset_ms - gt.offset_ms)
                if offset_diff <= offset_tol + 1e-9:
                    edges.append((i, j, onset_diff + offset_diff))
        matches = _optimal_bipartite_match(len(g_list), len(p_list), edges)
        total_matched += len(matches)
        for i, j, _w in matches:
            offset_errors.append(abs(p_list[j].offset_ms - g_list[i].offset_ms))

    precision, recall, f1 = _prf(total_matched, len(gt_notes), len(pred_notes))
    return {
        "f1": round(f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "matched": total_matched,
        "onset_tolerance_ms": onset_tolerance_ms,
        "offset_min_tolerance_ms": offset_min_tolerance_ms,
        "offset_ratio_tolerance": offset_ratio_tolerance,
        "mean_abs_offset_error_ms": round(float(np.mean(offset_errors)), 4) if offset_errors else None,
    }


def compute_tablature_f1(
    gt_notes: list[GroundTruthNote],
    pred_notes: list[PredictedNote],
    *,
    has_fingering: bool = True,
    unavailable_reason: str | None = None,
    onset_tolerance_ms: float = ONSET_TOLERANCE_PRIMARY_MS,
) -> dict[str, Any]:
    """Metric 5: Tablature F1 requiring exact MIDI pitch, onset ±50ms, AND exact (string, fret)."""
    if not has_fingering:
        return {
            "applicable": False,
            "reason": unavailable_reason or "Layer has no string/fret fingering assignments.",
            "f1": None,
            "precision": None,
            "recall": None,
            "matched": None,
            "tolerance_ms": onset_tolerance_ms,
        }

    gt_with_tab = [n for n in gt_notes if n.string is not None and n.fret is not None]
    if gt_notes and not gt_with_tab:
        return {
            "applicable": False,
            "reason": "Ground truth contains no string/fret annotations.",
            "f1": None,
            "precision": None,
            "recall": None,
            "matched": None,
            "tolerance_ms": onset_tolerance_ms,
        }

    gt_buckets: dict[tuple[int, int, int], list[GroundTruthNote]] = {}
    pred_buckets: dict[tuple[int, int, int], list[PredictedNote]] = {}
    for gt in gt_with_tab:
        gt_buckets.setdefault((gt.midi, int(gt.string), int(gt.fret)), []).append(gt)  # type: ignore[arg-type]
    for pred in pred_notes:
        if pred.string is None or pred.fret is None:
            continue
        pred_buckets.setdefault((pred.midi, int(pred.string), int(pred.fret)), []).append(pred)

    total_matched = 0
    for key, g_list in gt_buckets.items():
        p_list = pred_buckets.get(key)
        if not p_list:
            continue
        edges: list[tuple[int, int, float]] = []
        for i, gt in enumerate(g_list):
            for j, pred in enumerate(p_list):
                diff = abs(pred.onset_ms - gt.onset_ms)
                if diff <= onset_tolerance_ms + 1e-9:
                    edges.append((i, j, diff))
        matches = _optimal_bipartite_match(len(g_list), len(p_list), edges)
        total_matched += len(matches)

    precision, recall, f1 = _prf(total_matched, len(gt_with_tab), len(pred_notes))
    return {
        "applicable": True,
        "reason": None,
        "f1": round(f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "matched": total_matched,
        "tolerance_ms": onset_tolerance_ms,
    }


def compute_bpm_error(estimated_bpm: float | None, ground_truth_bpm: float) -> dict[str, Any]:
    """Metric 8: Signed, absolute, and relative (%) BPM error."""
    gt_bpm = float(ground_truth_bpm)
    if estimated_bpm is None or gt_bpm <= 0.0:
        return {
            "estimated_bpm": estimated_bpm,
            "ground_truth_bpm": gt_bpm,
            "signed_error_bpm": None,
            "abs_error_bpm": None,
            "rel_error_pct": None,
            "abs_rel_error_pct": None,
        }
    signed = float(estimated_bpm) - gt_bpm
    rel_pct = (signed / gt_bpm) * 100.0
    return {
        "estimated_bpm": round(float(estimated_bpm), 4),
        "ground_truth_bpm": round(gt_bpm, 4),
        "signed_error_bpm": round(signed, 4),
        "abs_error_bpm": round(abs(signed), 4),
        "rel_error_pct": round(rel_pct, 4),
        "abs_rel_error_pct": round(abs(rel_pct), 4),
    }


def compute_beat_f1(
    gt_beats_ms: list[float],
    pred_beats_ms: list[float],
    *,
    tolerance_ms: float = BEAT_TOLERANCE_MS,
) -> dict[str, Any]:
    """Metric 9: Beat F-measure via 1-to-1 optimal matching within ±70ms (mir_eval standard)."""
    edges: list[tuple[int, int, float]] = []
    for i, gt_t in enumerate(gt_beats_ms):
        for j, pred_t in enumerate(pred_beats_ms):
            diff = abs(pred_t - gt_t)
            if diff <= tolerance_ms + 1e-9:
                edges.append((i, j, diff))
    matches = _optimal_bipartite_match(len(gt_beats_ms), len(pred_beats_ms), edges)
    precision, recall, f1 = _prf(len(matches), len(gt_beats_ms), len(pred_beats_ms))
    mean_err = round(float(np.mean([err for _, _, err in matches])), 4) if matches else None
    return {
        "f1": round(f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "matched": len(matches),
        "gt_count": len(gt_beats_ms),
        "pred_count": len(pred_beats_ms),
        "tolerance_ms": tolerance_ms,
        "mean_abs_error_ms": mean_err,
    }


def compute_voicing_accuracy(
    gt: GroundTruthAnnotation,
    pred_notes: list[PredictedNote],
    *,
    onset_tolerance_ms: float = VOICING_ONSET_TOLERANCE_MS,
) -> dict[str, Any]:
    """Metric 10: Chord voicing constituent-note accuracy over GT voicing groups.

    For each ground-truth voicing group (simultaneous chord attack with >= 2 pitches),
    collects predicted notes whose onsets fall within ``[window_start - 50ms, window_end + 50ms]``.
    Reports mean pitch-set Jaccard similarity (``voicing_accuracy``), exact-set match rate,
    chord-tone recall, and pitch-class Jaccard similarity.
    """
    groups = gt.voicing_groups
    if not groups:
        return {
            "applicable": False,
            "group_count": 0,
            "accuracy": None,
            "exact_match_rate": None,
            "chord_tone_recall": None,
            "pitch_class_jaccard": None,
            "tolerance_ms": onset_tolerance_ms,
        }

    jaccards: list[float] = []
    recalls: list[float] = []
    pc_jaccards: list[float] = []
    exact_hits = 0

    for group in groups:
        target_pitches = set(group.midi_notes)
        target_pcs = {p % 12 for p in target_pitches}
        lo = group.window_start_ms - onset_tolerance_ms - 1e-9
        hi = group.window_end_ms + onset_tolerance_ms + 1e-9
        pred_pitches = {n.midi for n in pred_notes if lo <= n.onset_ms <= hi}
        pred_pcs = {p % 12 for p in pred_pitches}

        union = target_pitches | pred_pitches
        inter = target_pitches & pred_pitches
        jaccards.append(len(inter) / len(union) if union else 1.0)
        recalls.append(len(inter) / len(target_pitches) if target_pitches else 1.0)
        if pred_pitches == target_pitches:
            exact_hits += 1

        pc_union = target_pcs | pred_pcs
        pc_inter = target_pcs & pred_pcs
        pc_jaccards.append(len(pc_inter) / len(pc_union) if pc_union else 1.0)

    count = len(groups)
    return {
        "applicable": True,
        "group_count": count,
        "accuracy": round(float(np.mean(jaccards)), 6),
        "exact_match_rate": round(exact_hits / float(count), 6),
        "chord_tone_recall": round(float(np.mean(recalls)), 6),
        "pitch_class_jaccard": round(float(np.mean(pc_jaccards)), 6),
        "tolerance_ms": onset_tolerance_ms,
    }


def compute_rtf(
    processing_time_ms: float,
    audio_duration_ms: float,
    *,
    stage_durations_ms: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Metric 11: Real-Time Factor (processing_time / audio_duration)."""
    dur = float(audio_duration_ms)
    proc = float(processing_time_ms)
    rtf = (proc / dur) if dur > 0.0 else None
    stage_sum = round(sum(float(v) for v in stage_durations_ms.values()), 3) if stage_durations_ms else None
    return {
        "rtf": round(rtf, 6) if rtf is not None else None,
        "processing_time_ms": round(proc, 3),
        "audio_duration_ms": round(dur, 3),
        "stage_time_ms": stage_sum,
        "stage_durations_ms": {k: round(float(v), 3) for k, v in (stage_durations_ms or {}).items()},
    }


def evaluate_prediction(
    gt: GroundTruthAnnotation,
    pred: PredictedTrack,
    *,
    processing_time_ms: float,
    stage_durations_ms: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute all 11 benchmark metrics for a single prediction layer."""
    pitch = compute_pitch_f1(gt.notes, pred.notes, duration_ms=gt.duration_ms)
    onset = compute_onset_f1(gt.notes, pred.notes)
    note = compute_note_f1(gt.notes, pred.notes)
    note_offset = compute_note_f1_with_offset(gt.notes, pred.notes)
    tablature = compute_tablature_f1(
        gt.notes,
        pred.notes,
        has_fingering=pred.has_fingering,
        unavailable_reason=pred.fingering_unavailable_reason,
    )
    false_positives = max(0, len(pred.notes) - int(note["matched"]))
    false_negatives = max(0, len(gt.notes) - int(note["matched"]))
    bpm_err = compute_bpm_error(pred.bpm, gt.bpm)
    beat = compute_beat_f1(gt.beats_ms, pred.beats_ms)
    voicing = compute_voicing_accuracy(gt, pred.notes)
    rtf = compute_rtf(processing_time_ms, gt.duration_ms, stage_durations_ms=stage_durations_ms)

    return {
        "status": "ok",
        "layer": pred.layer,
        "gt_note_count": len(gt.notes),
        "pred_note_count": len(pred.notes),
        "time_origin_ms": round(pred.time_origin_ms, 4),
        "metadata": pred.metadata,
        # Primary scalar summary of all 11 metrics for concise tables & diffs.
        "summary": {
            "pitch_f1": pitch["f1"],
            "onset_f1": onset["f1"],
            "onset_f1_100ms": onset["f1_100ms"],
            "note_f1": note["f1"],
            "note_f1_with_offset": note_offset["f1"],
            "tablature_f1": tablature["f1"],
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "bpm_error": bpm_err["signed_error_bpm"],
            "bpm_abs_error": bpm_err["abs_error_bpm"],
            "bpm_rel_error_pct": bpm_err["rel_error_pct"],
            "beat_f1": beat["f1"],
            "voicing_accuracy": voicing["accuracy"],
            "rtf": rtf["rtf"],
        },
        # Detailed breakdowns per metric.
        "metrics": {
            "pitch_f1": pitch,
            "onset_f1": onset,
            "note_f1": note,
            "note_f1_with_offset": note_offset,
            "tablature_f1": tablature,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "bpm_error": bpm_err,
            "beat_f1": beat,
            "voicing_accuracy": voicing,
            "rtf": rtf,
        },
    }


SUMMARY_METRIC_KEYS: tuple[str, ...] = (
    "pitch_f1",
    "onset_f1",
    "onset_f1_100ms",
    "note_f1",
    "note_f1_with_offset",
    "tablature_f1",
    "false_positives",
    "false_negatives",
    "bpm_error",
    "bpm_abs_error",
    "bpm_rel_error_pct",
    "beat_f1",
    "voicing_accuracy",
    "rtf",
)

# Metrics where lower values are better (used for delta interpretation).
LOWER_IS_BETTER_METRICS: frozenset[str] = frozenset(
    {
        "false_positives",
        "false_negatives",
        "bpm_abs_error",
        "rtf",
    }
)


def compute_summary_delta(
    baseline_summary: dict[str, Any] | None,
    candidate_summary: dict[str, Any] | None,
) -> dict[str, float | int | None]:
    """Compute ``candidate - baseline`` for each summary metric key."""
    if not baseline_summary or not candidate_summary:
        return {key: None for key in SUMMARY_METRIC_KEYS}
    deltas: dict[str, float | int | None] = {}
    for key in SUMMARY_METRIC_KEYS:
        base_val = baseline_summary.get(key)
        cand_val = candidate_summary.get(key)
        if base_val is None or cand_val is None:
            deltas[key] = None
        elif isinstance(base_val, int) and isinstance(cand_val, int) and not isinstance(base_val, bool):
            deltas[key] = cand_val - base_val
        else:
            deltas[key] = round(float(cand_val) - float(base_val), 6)
    return deltas


def aggregate_layer_summaries(case_results: list[dict[str, Any]], layer_name: str) -> dict[str, Any]:
    """Compute macro averages across all evaluated cases for one layer."""
    buckets: dict[str, list[float]] = {key: [] for key in SUMMARY_METRIC_KEYS}
    evaluated_cases = 0
    for case in case_results:
        if case.get("status") != "ok":
            continue
        layer = (case.get("layers") or {}).get(layer_name)
        if not layer or layer.get("status") != "ok":
            continue
        evaluated_cases += 1
        summary = layer.get("summary") or {}
        for key in SUMMARY_METRIC_KEYS:
            val = summary.get(key)
            if val is not None:
                buckets[key].append(float(val))

    means: dict[str, float | None] = {}
    for key in SUMMARY_METRIC_KEYS:
        vals = buckets[key]
        means[key] = round(float(np.mean(vals)), 6) if vals else None
    return {
        "layer": layer_name,
        "evaluated_cases": evaluated_cases,
        "summary": means,
    }
