"""Oracle fingering evaluation: score viterbi-dp on ground-truth notes alone.

Feeding the reference note sequence (correct pitch and timing) into the production
fingering estimator isolates string/fret error from note-detection error.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from benchmarks.metrics import compute_string_fret_accuracy, compute_tablature_f1
from benchmarks.schema import GroundTruthAnnotation, PredictedNote

_API_ROOT = Path(__file__).resolve().parent.parent / "apps" / "api"
if _API_ROOT.is_dir() and str(_API_ROOT) not in sys.path:
    sys.path.insert(0, str(_API_ROOT))

try:
    from app.domain.models import InstrumentKind, MusicalEvent, ReviewStatus, TabGenerationMode, Track
    from app.domain.profiles import default_profile
    from app.engines.fingering import recompute_track
except ImportError as exc:  # pragma: no cover - HTTP-only installs without apps/api
    InstrumentKind = None  # type: ignore[misc, assignment]
    MusicalEvent = None  # type: ignore[misc, assignment]
    ReviewStatus = None  # type: ignore[misc, assignment]
    TabGenerationMode = None  # type: ignore[misc, assignment]
    Track = None  # type: ignore[misc, assignment]
    default_profile = None  # type: ignore[misc, assignment]
    recompute_track = None  # type: ignore[misc, assignment]
    _FINGERING_IMPORT_ERROR: str | None = str(exc)
else:
    _FINGERING_IMPORT_ERROR = None

_ORACLE_NOTE = (
    "Ground-truth pitches and onsets were passed directly to viterbi-dp. "
    "Tablature F1 and string_fret_accuracy here isolate fingering error from note detection error."
)


def resolve_generation_mode(name: str | None) -> Any:
    """Map a CLI generation-mode name onto the fingering enum. Default matches the API track."""
    if TabGenerationMode is None:
        raise RuntimeError(_FINGERING_IMPORT_ERROR or "fingering engine is unavailable")
    if name is None or name == "active_default":
        return TabGenerationMode.OPTIMIZED_FINGERING
    if name == TabGenerationMode.ORIGINAL_REPRODUCTION.value:
        return TabGenerationMode.ORIGINAL_REPRODUCTION
    if name == TabGenerationMode.OPTIMIZED_FINGERING.value:
        return TabGenerationMode.OPTIMIZED_FINGERING
    if name == TabGenerationMode.SIMPLIFIED.value:
        return TabGenerationMode.SIMPLIFIED
    raise ValueError(f"Unknown generation mode: {name}")


def evaluate_oracle_fingering(
    gt: GroundTruthAnnotation,
    *,
    generation_mode: str | None = None,
) -> dict[str, Any]:
    """Run ``viterbi-dp`` on the ground-truth note list and score tablature only."""
    if _FINGERING_IMPORT_ERROR is not None or recompute_track is None:
        return {
            "status": "unavailable",
            "engine": "viterbi-dp",
            "mode": generation_mode,
            "reason": _FINGERING_IMPORT_ERROR or "fingering engine is unavailable",
            "tablature_f1": None,
            "tablature_precision": None,
            "tablature_recall": None,
            "string_fret_accuracy": None,
            "note": _ORACLE_NOTE,
        }
    try:
        mode = resolve_generation_mode(generation_mode)
        predicted = _finger_ground_truth(gt, mode)
    except Exception as exc:
        return {
            "status": "error",
            "engine": "viterbi-dp",
            "mode": generation_mode,
            "reason": str(exc),
            "tablature_f1": None,
            "tablature_precision": None,
            "tablature_recall": None,
            "string_fret_accuracy": None,
            "note": _ORACLE_NOTE,
        }

    tablature = compute_tablature_f1(gt.notes, predicted)
    string_fret = compute_string_fret_accuracy(gt.notes, predicted)
    return {
        "status": "ok",
        "engine": "viterbi-dp",
        "mode": mode.value,
        "gt_note_count": len(gt.notes),
        "pred_note_count": len(predicted),
        "tablature_f1": tablature["f1"],
        "tablature_precision": tablature["precision"],
        "tablature_recall": tablature["recall"],
        "tablature_matched": tablature["matched"],
        "string_fret_accuracy": string_fret["accuracy"],
        "string_fret_exact": string_fret["exact"],
        "pitch_time_matched": string_fret["matched_pitch_time"],
        "reason": None,
        "note": _ORACLE_NOTE,
    }


def _finger_ground_truth(gt: GroundTruthAnnotation, mode: Any) -> list[PredictedNote]:
    profile = _profile_for(gt)
    track_id = "oracle-fingering"
    events = [
        MusicalEvent(
            event_id=f"oracle-{index}",
            track_id=track_id,
            onset_ms=float(note.onset_ms),
            duration_ms=max(1.0, float(note.duration_ms)),
            onset_tick=0,
            duration_tick=0,
            pitch_midi=int(note.midi),
            velocity=100,
            review_status=ReviewStatus.AUTO_ESTIMATED,
            confidence=1.0,
        )
        for index, note in enumerate(gt.notes)
    ]
    track = Track(
        track_id=track_id,
        name="Oracle",
        instrument_profile=profile,
        active_generation_mode=mode,
        events=events,
    )
    layer, _hypotheses = recompute_track(track, mode, [], profile)
    predicted: list[PredictedNote] = []
    for event, note in zip(events, gt.notes):
        assignment = layer.assignments.get(event.event_id)
        predicted.append(
            PredictedNote(
                onset_ms=note.onset_ms,
                offset_ms=note.offset_ms,
                midi=note.midi,
                string=int(assignment.string_index) if assignment is not None else None,
                fret=int(assignment.fret) if assignment is not None else None,
            )
        )
    return predicted


def _profile_for(gt: GroundTruthAnnotation) -> Any:
    kind = InstrumentKind.GUITAR
    if gt.instrument_kind == InstrumentKind.BASS.value:
        kind = InstrumentKind.BASS
    elif gt.instrument_kind == InstrumentKind.GUITAR.value:
        kind = InstrumentKind.GUITAR
    else:
        raise ValueError(f"Unsupported instrument kind for oracle fingering: {gt.instrument_kind}")
    count = len(gt.tuning_pitches)
    if not 4 <= count <= 8:
        return default_profile(kind)
    profile = default_profile(kind, count)
    if list(profile.tuning_pitches) != list(gt.tuning_pitches):
        return profile.model_copy(update={"tuning_pitches": list(gt.tuning_pitches), "string_count": count})
    return profile
