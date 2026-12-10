"""Projects CRUD, ingestion triggers, SSE progress stream, score PATCH mutations, and reanalyze router."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse

from app.config import Settings
from app.domain.ids import new_id, utc_now_iso
from app.domain.models import (
    ArticulationKind,
    BeatAnchor,
    ChordSymbol,
    GuitarScore,
    GuitarStyleHint,
    InstrumentSetup,
    JobProgress,
    Project,
    ProjectStatus,
    RawNoteEvent,
    ScoreTrack,
    TabNote,
    TrackRole,
)
from app.domain.tunings import (
    fret_for_pitch,
    get_tuning_midi,
    midi_for_position,
    playable_positions,
)
from app.jobs.runner import TERMINAL_STAGES, JobRunner
from app.routers.schemas import (
    CreateDemoRequest,
    CreateFromUrlRequest,
    ProjectJobCreatedResponse,
    ProjectListResponse,
    ReanalyzeRequest,
    RegridRhythmPatch,
    ReplaceScorePatch,
    ScorePatchRequest,
    SelectTrackPatch,
    SetSetupPatch,
    ShiftStringPatch,
    UpdateNotePatch,
)
from app.storage.repository import ProjectRepository

router = APIRouter(tags=["projects"])

_UPLOAD_CHUNK_BYTES = 1024 * 1024


@router.get("/projects", response_model=ProjectListResponse)
def list_projects(request: Request) -> ProjectListResponse:
    repo: ProjectRepository = request.app.state.repository
    return ProjectListResponse(projects=repo.list_summaries())


@router.post("/projects/from-url", status_code=201, response_model=ProjectJobCreatedResponse)
def create_project_from_url(payload: CreateFromUrlRequest, request: Request) -> ProjectJobCreatedResponse:
    repo: ProjectRepository = request.app.state.repository
    runner: JobRunner = request.app.state.job_runner

    project = Project(
        project_id=new_id("proj"),
        title=(payload.title or "").strip() or "New Transcription",
        source_url=payload.url.strip(),
        source_type="url",
        style_hint=payload.style_hint,
        status=ProjectStatus.QUEUED,
    )
    repo.save(project)
    job_id = runner.submit_url_job(
        project.project_id,
        url=payload.url.strip(),
        style_hint=payload.style_hint,
        transcriber=payload.transcriber,
    )
    return ProjectJobCreatedResponse(project_id=project.project_id, job_id=job_id)


@router.post("/projects/from-file", status_code=201, response_model=ProjectJobCreatedResponse)
async def create_project_from_file(
    request: Request,
    file: UploadFile = File(...),
    style_hint: GuitarStyleHint = Form(default=GuitarStyleHint.AUTO),
    transcriber: str | None = Form(default=None),
) -> ProjectJobCreatedResponse:
    repo: ProjectRepository = request.app.state.repository
    runner: JobRunner = request.app.state.job_runner
    settings: Settings = request.app.state.settings

    filename = (file.filename or "").strip() or "upload.wav"
    project_id = new_id("proj")
    dest_path = repo.resolve_upload_path(project_id, filename)

    total_written = 0
    try:
        with dest_path.open("wb") as out:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded file exceeds maximum limit of {settings.max_upload_bytes // (1024 * 1024)} MB",
                    )
                out.write(chunk)
    except HTTPException:
        repo.delete(project_id)
        raise
    finally:
        await file.close()

    if total_written == 0:
        repo.delete(project_id)
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    title = Path(filename).stem.replace("_", " ").strip() or "Untitled Upload"
    project = Project(
        project_id=project_id,
        title=title,
        source_type="file",
        style_hint=style_hint,
        status=ProjectStatus.QUEUED,
    )
    repo.save(project)
    job_id = runner.submit_file_job(
        project.project_id,
        upload_path=dest_path,
        original_filename=filename,
        style_hint=style_hint,
        transcriber=transcriber or None,
    )
    return ProjectJobCreatedResponse(project_id=project.project_id, job_id=job_id)


@router.post("/projects/demo", status_code=201, response_model=ProjectJobCreatedResponse)
def create_demo_project(
    request: Request,
    payload: CreateDemoRequest | None = Body(default=None),
) -> ProjectJobCreatedResponse:
    repo: ProjectRepository = request.app.state.repository
    runner: JobRunner = request.app.state.job_runner
    body = payload or CreateDemoRequest()

    project = Project(
        project_id=new_id("proj"),
        title="Demo Track",
        artist="Tab Studio Synth",
        source_type="demo",
        style_hint=body.style_hint,
        status=ProjectStatus.QUEUED,
    )
    repo.save(project)
    job_id = runner.submit_demo_job(
        project.project_id,
        style_hint=body.style_hint,
        transcriber=body.transcriber,
    )
    return ProjectJobCreatedResponse(project_id=project.project_id, job_id=job_id)


@router.get("/projects/{project_id}", response_model=Project)
def get_project(project_id: str, request: Request) -> Project:
    repo: ProjectRepository = request.app.state.repository
    project = repo.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
    return project


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(project_id: str, request: Request) -> Response:
    repo: ProjectRepository = request.app.state.repository
    runner: JobRunner = request.app.state.job_runner
    if not repo.delete(project_id):
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
    runner.clear_project(project_id)
    return Response(status_code=204)


@router.get("/projects/{project_id}/job", response_model=JobProgress)
def get_project_job(project_id: str, request: Request) -> JobProgress:
    runner: JobRunner = request.app.state.job_runner
    progress = runner.get_progress(project_id)
    if progress is None:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")
    return progress


def _format_sse(event_name: str, data_json: str) -> str:
    return f"event: {event_name}\ndata: {data_json}\n\n"


@router.get("/projects/{project_id}/events")
async def stream_project_events(project_id: str, request: Request) -> StreamingResponse:
    repo: ProjectRepository = request.app.state.repository
    runner: JobRunner = request.app.state.job_runner
    if not repo.exists(project_id):
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

    queue, initial = runner.subscribe(project_id)

    async def event_generator() -> AsyncIterator[str]:
        try:
            if initial is not None:
                yield _format_sse("progress", initial.model_dump_json())
                if initial.stage in TERMINAL_STAGES:
                    return

            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                yield _format_sse("progress", item.model_dump_json())
                if item.stage in TERMINAL_STAGES:
                    break
        finally:
            runner.unsubscribe(project_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _resolve_target_track(project: Project, track_id: str | None) -> ScoreTrack | None:
    if not project.tracks:
        if track_id is not None:
            raise HTTPException(status_code=404, detail=f"Track not found: {track_id}")
        return None
    if track_id is not None:
        for track in project.tracks:
            if track.track_id == track_id:
                return track
        raise HTTPException(status_code=404, detail=f"Track not found: {track_id}")
    return project.get_active_track()


@router.patch("/projects/{project_id}/score", response_model=Project)
def patch_project_score(
    project_id: str,
    patch: ScorePatchRequest,
    request: Request,
) -> Project:
    repo: ProjectRepository = request.app.state.repository
    project = repo.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

    if isinstance(patch, SelectTrackPatch):
        target = _resolve_target_track(project, patch.track_id)
        if target is None:
            raise HTTPException(status_code=404, detail=f"Track not found: {patch.track_id}")
        project.active_track_id = target.track_id
        project.sync_active_score()
    elif isinstance(patch, UpdateNotePatch):
        target = _resolve_target_track(project, patch.track_id)
        target_score = target.score if target is not None else project.score
        _apply_update_note(target_score, patch)
        project.sync_active_score()
    elif isinstance(patch, ShiftStringPatch):
        target = _resolve_target_track(project, patch.track_id)
        if target is not None:
            target.score = _apply_shift_string(target.score, patch)
            project.sync_active_score()
        else:
            project.score = _apply_shift_string(project.score, patch)
    elif isinstance(patch, SetSetupPatch):
        if patch.track_id is not None:
            _resolve_target_track(project, patch.track_id)
        if project.tracks:
            for track in project.tracks:
                track.score = _apply_set_setup(track.score, patch)
            project.sync_active_score()
        else:
            project.score = _apply_set_setup(project.score, patch)
    elif isinstance(patch, RegridRhythmPatch):
        if patch.track_id is not None:
            _resolve_target_track(project, patch.track_id)
        _apply_regrid_rhythm(project, patch, repo)
    elif isinstance(patch, ReplaceScorePatch):
        target = _resolve_target_track(project, patch.track_id)
        if target is not None:
            target.score = patch.score
            project.sync_active_score()
        else:
            project.score = patch.score
    else:  # pragma: no cover
        raise HTTPException(status_code=400, detail="Unsupported score patch action")

    project.updated_at = utc_now_iso()
    repo.save(project)
    return project


@router.post("/projects/{project_id}/reanalyze", status_code=202, response_model=ProjectJobCreatedResponse)
def reanalyze_project(
    project_id: str,
    request: Request,
    payload: ReanalyzeRequest | None = Body(default=None),
) -> ProjectJobCreatedResponse:
    repo: ProjectRepository = request.app.state.repository
    runner: JobRunner = request.app.state.job_runner
    if not repo.exists(project_id):
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

    body = payload or ReanalyzeRequest()
    job_id = runner.submit_reanalyze_job(
        project_id,
        style_hint=body.style_hint,
        transcriber=body.transcriber,
        from_stage=body.from_stage,
    )
    return ProjectJobCreatedResponse(project_id=project_id, job_id=job_id)


def _find_note(score: GuitarScore, note_id: str) -> tuple[Any, Any, int, TabNote]:
    for measure in score.measures:
        for beat in measure.beats:
            for idx, note in enumerate(beat.notes):
                if note.note_id == note_id:
                    return measure, beat, idx, note
    raise HTTPException(status_code=404, detail=f"Note not found: {note_id}")


def _apply_update_note(score: GuitarScore, patch: UpdateNotePatch) -> None:
    _measure, beat, idx, note = _find_note(score, patch.note_id)
    if patch.delete:
        beat.notes.pop(idx)
        if not beat.notes:
            beat.is_rest = True
        return

    setup = score.setup
    used_strings = {n.string_number for n in beat.notes if n.note_id != note.note_id}
    new_string = patch.string_number if patch.string_number is not None else note.string_number
    new_fret = patch.fret if patch.fret is not None else note.fret

    if patch.string_number is not None and patch.string_number in used_strings:
        raise HTTPException(
            status_code=400,
            detail=f"String {patch.string_number} is already occupied in this beat",
        )

    if patch.pitch_midi is not None and patch.string_number is None and patch.fret is None:
        same_string_fret = fret_for_pitch(
            setup.open_strings_midi,
            note.string_number,
            patch.pitch_midi,
            setup.capo_fret,
        )
        if same_string_fret is not None:
            note.pitch_midi = patch.pitch_midi
            note.fret = same_string_fret
        else:
            candidates = playable_positions(
                patch.pitch_midi,
                setup.open_strings_midi,
                setup.capo_fret,
            )
            if not candidates:
                raise HTTPException(
                    status_code=400,
                    detail=f"Pitch MIDI {patch.pitch_midi} is outside the playable guitar fretboard range",
                )
            free_candidates = [c for c in candidates if c[0] not in used_strings]
            pool = free_candidates or candidates
            best_s, best_f = min(
                pool,
                key=lambda item: (abs(item[0] - note.string_number), abs(item[1] - note.fret)),
            )
            note.pitch_midi = patch.pitch_midi
            note.string_number = best_s
            note.fret = best_f
    else:
        note.string_number = new_string
        note.fret = new_fret
        if patch.pitch_midi is not None:
            note.pitch_midi = patch.pitch_midi
        elif patch.string_number is not None or patch.fret is not None:
            note.pitch_midi = midi_for_position(
                setup.open_strings_midi,
                new_string,
                new_fret,
                setup.capo_fret,
            )

    if patch.articulations is not None:
        note.articulations = list(patch.articulations)
        if ArticulationKind.BEND not in note.articulations:
            if "bend_semitones" not in patch.model_fields_set:
                note.bend_semitones = None
            if "bend_release" not in patch.model_fields_set:
                note.bend_release = False
        if ArticulationKind.SLIDE not in note.articulations and "slide_type" not in patch.model_fields_set:
            note.slide_type = None

    if "bend_semitones" in patch.model_fields_set:
        note.bend_semitones = patch.bend_semitones
    if "bend_release" in patch.model_fields_set and patch.bend_release is not None:
        note.bend_release = patch.bend_release
    if "slide_type" in patch.model_fields_set:
        note.slide_type = patch.slide_type

    note.user_locked = True


def _apply_shift_string(score: GuitarScore, patch: ShiftStringPatch) -> GuitarScore:
    from app.pipeline.fingering import shift_note_string

    if patch.target_string is None and patch.delta_string is None:
        raise HTTPException(
            status_code=400,
            detail="Either target_string or delta_string must be provided for shift_string",
        )

    try:
        updated_score, _note = shift_note_string(
            score,
            patch.note_id,
            target_string=patch.target_string,
            delta_string=patch.delta_string,
        )
    except ValueError as exc:
        msg = str(exc)
        status = 404 if "not found" in msg.lower() else 400
        raise HTTPException(status_code=status, detail=msg) from exc
    return updated_score


def _apply_set_setup(score: GuitarScore, patch: SetSetupPatch) -> GuitarScore:
    from app.pipeline.fingering import solve_fingering

    cur = score.setup
    tuning_name = patch.tuning_name if patch.tuning_name is not None else cur.tuning_name
    if patch.open_strings_midi is not None:
        open_strings = list(patch.open_strings_midi)
    elif patch.tuning_name is not None and patch.tuning_name != cur.tuning_name:
        open_strings = get_tuning_midi(patch.tuning_name)
    else:
        open_strings = list(cur.open_strings_midi)

    new_setup = InstrumentSetup(
        tuning_name=tuning_name,
        open_strings_midi=open_strings,
        capo_fret=patch.capo_fret if patch.capo_fret is not None else cur.capo_fret,
        is_acoustic=patch.is_acoustic if patch.is_acoustic is not None else cur.is_acoustic,
        fingering_mode=patch.fingering_mode if patch.fingering_mode is not None else cur.fingering_mode,
    )
    return solve_fingering(score, new_setup)


def _apply_regrid_rhythm(
    project: Project,
    patch: RegridRhythmPatch,
    repo: ProjectRepository,
) -> None:
    from app.pipeline.fingering import solve_fingering
    from app.pipeline.quantizer import quantize_raw_notes

    ref_score = project.score
    base_bpm = ref_score.bpm
    base_sig = ref_score.time_signature
    base_anchors = list(ref_score.beat_anchors)
    base_chords: list[ChordSymbol] = []
    for measure in ref_score.measures:
        base_chords.extend(measure.chords)

    # Prefer lossless original rhythm_base.json captured during Stage 3
    rhythm_base_path = repo.project_dir(project.project_id) / "rhythm_base.json"
    if rhythm_base_path.is_file():
        try:
            saved = json.loads(rhythm_base_path.read_text(encoding="utf-8"))
            base_bpm = float(saved.get("bpm", base_bpm))
            sig = saved.get("time_signature")
            if isinstance(sig, list) and len(sig) == 2:
                base_sig = (int(sig[0]), int(sig[1]))
            base_anchors = [BeatAnchor.model_validate(a) for a in saved.get("beat_anchors", [])]
            base_chords = [ChordSymbol.model_validate(c) for c in saved.get("chords", [])]
        except Exception:
            pass
    elif ref_score.tempo_multiplier and ref_score.tempo_multiplier != 1.0:
        base_bpm = ref_score.bpm / ref_score.tempo_multiplier

    def _regrid_one(score: GuitarScore, raw_notes: list[RawNoteEvent]) -> GuitarScore:
        locked_prev: list[tuple[int, TabNote]] = []
        for m in score.measures:
            for b in m.beats:
                for n in b.notes:
                    if n.user_locked:
                        locked_prev.append((b.start_tick, n))

        requantized = quantize_raw_notes(
            raw_notes=raw_notes,
            beat_anchors=base_anchors,
            bpm=base_bpm,
            chords=base_chords,
            setup=score.setup,
            time_signature=base_sig,
            tempo_multiplier=patch.tempo_multiplier,
            beat_offset=patch.beat_offset,
        )
        locked_map: dict[str, tuple[int, int]] = {}
        if locked_prev:
            used_old: set[int] = set()
            for m in requantized.measures:
                for b in m.beats:
                    for n in b.notes:
                        for idx, (old_tick, old_note) in enumerate(locked_prev):
                            if idx in used_old or old_note.pitch_midi != n.pitch_midi:
                                continue
                            if abs(old_tick - b.start_tick) <= requantized.ppq:
                                if (
                                    fret_for_pitch(
                                        score.setup.open_strings_midi,
                                        old_note.string_number,
                                        n.pitch_midi,
                                        score.setup.capo_fret,
                                    )
                                    == old_note.fret
                                ):
                                    locked_map[n.note_id] = (old_note.string_number, old_note.fret)
                                    n.user_locked = True
                                    used_old.add(idx)
                                    break
        return solve_fingering(requantized, score.setup, locked_notes=locked_map)

    if not project.tracks:
        project.score = _regrid_one(project.score, list(project.raw_notes))
        return

    notes_by_role: dict[TrackRole, list[RawNoteEvent]] = {}
    if len(project.tracks) > 1 and project.raw_notes:
        try:
            from app.pipeline.track_splitter import split_guitar_streams

            split = split_guitar_streams(
                project.raw_notes,
                base_anchors,
                bpm=base_bpm,
                mix_classification=project.analysis.mix_classification or "band_mix",
                time_signature=base_sig,
            )
            notes_by_role = {
                TrackRole.MAIN: split.main_notes or list(project.raw_notes),
                TrackRole.LEAD: split.lead_notes or list(project.raw_notes),
                TrackRole.RHYTHM: split.rhythm_notes or list(project.raw_notes),
            }
        except ImportError:
            pass

    for track in project.tracks:
        track_raw = notes_by_role.get(track.role, list(project.raw_notes))
        track.score = _regrid_one(track.score, track_raw)
    project.sync_active_score()
