from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.domain.ids import new_id
from app.domain.models import EditOperation, TabGenerationMode, utcnow
from app.engines.fingering import recompute_track
from app.engines.rhythm import adjust_beat_grid
from app.routers.deps import get_repo, load_project
from app.routers.schemas import (
    AdjustBeatGridBody,
    AdjustBeatGridResponse,
    RecomputeFingeringBody,
    RecomputeFingeringResponse,
)

router = APIRouter(prefix="/projects/{project_id}", tags=["workspace"])


def _mode_name(mode: TabGenerationMode | str) -> str:
    return mode.value if isinstance(mode, TabGenerationMode) else str(mode)


@router.post("/tracks/{track_id}/recompute-fingering", response_model=RecomputeFingeringResponse)
def recompute_fingering(
    project_id: str,
    track_id: str,
    body: RecomputeFingeringBody,
    request: Request,
) -> RecomputeFingeringResponse:
    repo = get_repo(request)
    with repo.lock(project_id):
        project = load_project(repo, project_id)
        track = next((item for item in project.tracks if item.track_id == track_id), None)
        if track is None:
            raise HTTPException(status_code=404, detail=f"Track '{track_id}' was not found.")
        if body.instrument_profile is not None:
            track.instrument_profile = body.instrument_profile
        if body.constraints:
            by_id = {item.constraint_id: index for index, item in enumerate(project.constraints)}
            for constraint in body.constraints:
                if constraint.constraint_id in by_id:
                    project.constraints[by_id[constraint.constraint_id]] = constraint
                else:
                    project.constraints.append(constraint)
        modes = [body.mode] if body.mode is not None else list(TabGenerationMode)
        layer = None
        kept_hypotheses = []
        before_modes = sorted((_mode_name(item) for item in track.fingering_layers), key=str)
        for mode in modes:
            updated, hypotheses = recompute_track(track, mode, project.constraints, track.instrument_profile)
            track.fingering_layers[mode] = updated
            focus = body.mode or track.active_generation_mode
            if mode == focus:
                kept_hypotheses = hypotheses
                layer = updated
        event_ids = {event.event_id for event in track.events}
        project.hypotheses = [
            item
            for item in project.hypotheses
            if not (item.target_type.value == "Fingering" and item.target_id in event_ids)
        ]
        project.hypotheses.extend(kept_hypotheses)
        if body.mode is not None:
            track.active_generation_mode = body.mode
        active = track.fingering_layers.get(track.active_generation_mode)
        if layer is None:
            layer = active
        if layer is None:
            raise HTTPException(status_code=409, detail="Fingering could not be computed for this track.")
        project.edit_history.append(
            EditOperation(
                operation_id=new_id(),
                timestamp=utcnow(),
                action_type="recompute-fingering",
                description=f"Recomputed fingering for {track.name}",
                before_snapshot={"modes": before_modes},
                after_snapshot={"activeMode": _mode_name(track.active_generation_mode), "mode": _mode_name(layer.mode)},
            )
        )
        repo.touch(project)
        return RecomputeFingeringResponse(track=track, fingering_layer=layer)


@router.post("/timeline/adjust-beat-grid", response_model=AdjustBeatGridResponse)
def adjust_timeline(project_id: str, body: AdjustBeatGridBody, request: Request) -> AdjustBeatGridResponse:
    repo = get_repo(request)
    denominator = body.time_signature.denominator if body.time_signature else None
    if denominator is not None and denominator not in {1, 2, 4, 8, 16}:
        raise HTTPException(status_code=422, detail="timeSignature.denominator must be 1, 2, 4, 8, or 16.")
    with repo.lock(project_id):
        project = load_project(repo, project_id)
        before = {
            "bpm": project.timeline_sync.tempo_map[0].bpm if project.timeline_sync.tempo_map else None,
            "onsets": [event.onset_ms for track in project.tracks for event in track.events],
        }
        adjust_beat_grid(
            project,
            tempo_multiplier=body.tempo_multiplier,
            first_beat_offset_ms=body.first_beat_offset_ms,
            numerator=body.time_signature.numerator if body.time_signature else None,
            denominator=denominator,
        )
        after_onsets = [event.onset_ms for track in project.tracks for event in track.events]
        if before["onsets"] != after_onsets:
            raise HTTPException(status_code=500, detail="Beat-grid adjustment changed onsetMs, which is not allowed.")
        project.edit_history.append(
            EditOperation(
                operation_id=new_id(),
                timestamp=utcnow(),
                action_type="adjust-beat-grid",
                description="Adjusted tempo grid without moving real-time note positions",
                before_snapshot={"bpm": before["bpm"]},
                after_snapshot={
                    "bpm": project.timeline_sync.tempo_map[0].bpm if project.timeline_sync.tempo_map else None,
                    "tempoMultiplier": body.tempo_multiplier,
                    "firstBeatOffsetMs": body.first_beat_offset_ms,
                },
            )
        )
        repo.touch(project)
        return AdjustBeatGridResponse(timeline_sync=project.timeline_sync, tracks=project.tracks)
