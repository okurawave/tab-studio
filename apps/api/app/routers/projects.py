from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from app.domain.models import (
    AnalysisOptions,
    InstrumentKind,
    Project,
    SeparationBackend,
    SourceType,
    TranscriptionBackend,
    utcnow,
)
from app.jobs.runner import default_analysis_options
from app.engines.media import (
    MediaDependencyError,
    download_youtube_audio,
    ingest_upload,
    read_wav,
    synthesize_demo,
    write_wav,
)
from app.routers.deps import get_jobs, get_repo, load_project, parse_instrument
from app.routers.schemas import (
    DeletedResponse,
    DemoCreate,
    ProjectJobResponse,
    ProjectListResponse,
    ProjectSummary,
    YouTubeImport,
)
from app.storage.repository import ProjectNotFoundError
from app.services.factory import make_project

router = APIRouter(prefix="/projects", tags=["projects"])


@router.get("", response_model=ProjectListResponse)
def list_projects(request: Request) -> ProjectListResponse:
    repo = get_repo(request)
    summaries = [
        ProjectSummary(
            project_id=project.project_id,
            title=project.title,
            artist=project.artist,
            duration_ms=project.media_asset.duration_ms,
            source_type=project.media_asset.source_type,
            updated_at=project.updated_at,
            track_count=len(project.tracks),
        )
        for project in repo.list_projects()
    ]
    return ProjectListResponse(projects=summaries)


@router.post("/import/file", response_model=ProjectJobResponse, status_code=201)
async def import_file(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    artist: str | None = Form(default=None),
    instrumentKind: str | None = Form(default=None),
    stringCount: int | None = Form(default=None),
    transcriptionBackend: str | None = Form(default=None),
    separationBackend: str | None = Form(default=None),
) -> ProjectJobResponse:
    if stringCount is not None and not 4 <= stringCount <= 8:
        raise HTTPException(status_code=422, detail="stringCount must be between 4 and 8.")
    options = _resolve_analysis_options(transcriptionBackend, separationBackend)
    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    filename = file.filename or "upload.wav"
    suffix = Path(filename).suffix.lower() or ".bin"
    with tempfile.TemporaryDirectory(prefix="tabstudio-upload-") as directory:
        source = Path(directory) / f"upload{suffix}"
        source.write_bytes(payload)
        project = _project_from_source(
            request,
            source,
            filename=filename,
            title=title or Path(filename).stem,
            artist=artist or "",
            source_type=SourceType.VIDEO_FILE if suffix in {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"} else SourceType.AUDIO_FILE,
            instrument_kind=parse_instrument(instrumentKind),
            string_count=stringCount,
            keep_original=True,
        )
    return _start(request, project, options)


@router.post("/import/youtube", response_model=ProjectJobResponse, status_code=201)
def import_youtube(body: YouTubeImport, request: Request) -> ProjectJobResponse:
    options = _resolve_analysis_options(body.transcription_backend, body.separation_backend)
    repo = get_repo(request)
    probe = make_project(
        title=body.title or "YouTube import",
        artist=body.artist or "",
        source_type=SourceType.YOUTUBE_REFERENCE,
        source_uri_or_path=body.url,
        original_filename="youtube.wav",
        duration_ms=0,
        sample_rate=44100,
        instrument_kind=body.instrument_kind or InstrumentKind.GUITAR,
        string_count=body.string_count,
    )
    root = repo.ensure_layout(probe.project_id)
    audio_path = repo.audio_path(probe.project_id)
    try:
        downloaded_title = download_youtube_audio(body.url, audio_path)
    except MediaDependencyError:
        repo.delete(probe.project_id)
        raise
    if body.title is None and downloaded_title:
        probe.title = downloaded_title
    audio, sample_rate = read_wav(audio_path)
    probe.media_asset.duration_ms = float(audio.shape[0] / sample_rate * 1000.0)
    probe.media_asset.sample_rate = int(sample_rate)
    probe.media_asset.original_filename = f"{probe.title}.wav"
    write_wav(repo.stem_path(probe.project_id, probe.stems[0].stem_id), audio, sample_rate)
    repo.save(probe)
    del root
    return _start(request, probe, options)


@router.post("/demo", response_model=ProjectJobResponse, status_code=201)
async def create_demo(request: Request) -> ProjectJobResponse:
    raw = await request.body()
    payload = DemoCreate()
    if raw.strip():
        try:
            payload = DemoCreate.model_validate_json(raw)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid demo request: {exc}") from exc
    options = _resolve_analysis_options(payload.transcription_backend, payload.separation_backend)
    kind = payload.instrument_kind or InstrumentKind.GUITAR
    audio, sample_rate = synthesize_demo(instrument_kind=kind)
    repo = get_repo(request)
    project = make_project(
        title=payload.title or "Demo Groove",
        artist="Tab Studio",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="media/audio.wav",
        original_filename="demo.wav",
        duration_ms=float(audio.shape[0] / sample_rate * 1000.0),
        sample_rate=sample_rate,
        instrument_kind=kind,
    )
    repo.ensure_layout(project.project_id)
    write_wav(repo.audio_path(project.project_id), audio, sample_rate)
    write_wav(repo.stem_path(project.project_id, project.stems[0].stem_id), audio, sample_rate)
    repo.save(project)
    return _start(request, project, options)


@router.get("/{project_id}", response_model=Project)
def get_project(project_id: str, request: Request) -> Project:
    return load_project(get_repo(request), project_id)


@router.put("/{project_id}", response_model=Project)
def update_project(project_id: str, body: Project, request: Request) -> Project:
    repo = get_repo(request)
    if body.project_id != project_id:
        raise HTTPException(status_code=422, detail="projectId in the body must match the URL.")
    with repo.lock(project_id):
        stored = load_project(repo, project_id)
        _keep_server_media_path(repo, stored, body)
        body.updated_at = utcnow()
        return repo.save(body)


@router.delete("/{project_id}", response_model=DeletedResponse)
def delete_project(project_id: str, request: Request) -> DeletedResponse:
    repo = get_repo(request)
    try:
        repo.delete(project_id)
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' was not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return DeletedResponse(deleted=True, project_id=project_id)


def _keep_server_media_path(repo, stored: Project, body: Project) -> None:
    """Ignore a client path that would point the media endpoint outside this project."""
    submitted = body.media_asset.source_uri_or_path
    stored_path = stored.media_asset.source_uri_or_path
    submitted_url = submitted.startswith(("http://", "https://"))
    stored_url = stored_path.startswith(("http://", "https://"))
    if submitted_url:
        if not stored_url:
            body.media_asset.source_uri_or_path = stored_path
        return
    if repo.resolve_within_project(body.project_id, submitted) is None:
        body.media_asset.source_uri_or_path = stored_path


def _project_from_source(
    request: Request,
    source: Path,
    *,
    filename: str,
    title: str,
    artist: str,
    source_type: SourceType,
    instrument_kind: InstrumentKind,
    string_count: int | None,
    keep_original: bool,
) -> Project:
    repo = get_repo(request)
    placeholder = make_project(
        title=title,
        artist=artist,
        source_type=source_type,
        source_uri_or_path="media/audio.wav",
        original_filename=filename,
        duration_ms=0,
        sample_rate=44100,
        instrument_kind=instrument_kind,
        string_count=string_count,
    )
    root = repo.ensure_layout(placeholder.project_id)
    stored_name = f"source{source.suffix.lower() or '.bin'}"
    stored = root / "media" / stored_name
    if keep_original:
        shutil.copyfile(source, stored)
        placeholder.media_asset.source_uri_or_path = f"media/{stored_name}"
    try:
        sample_rate, has_video, video_meta = ingest_upload(source, repo.audio_path(placeholder.project_id))
    except MediaDependencyError:
        repo.delete(placeholder.project_id)
        raise
    audio, sample_rate = read_wav(repo.audio_path(placeholder.project_id))
    placeholder.media_asset.duration_ms = float(audio.shape[0] / sample_rate * 1000.0)
    placeholder.media_asset.sample_rate = int(sample_rate)
    placeholder.media_asset.has_video_track = has_video
    placeholder.media_asset.video_meta = video_meta
    if has_video:
        placeholder.media_asset.source_type = SourceType.VIDEO_FILE
    write_wav(repo.stem_path(placeholder.project_id, placeholder.stems[0].stem_id), audio, sample_rate)
    repo.save(placeholder)
    return placeholder


def _resolve_analysis_options(
    transcription_backend: TranscriptionBackend | str | None,
    separation_backend: SeparationBackend | str | None,
) -> AnalysisOptions:
    defaults = default_analysis_options()
    if transcription_backend is None:
        resolved_transcription = defaults.transcription_backend
    elif isinstance(transcription_backend, TranscriptionBackend):
        resolved_transcription = transcription_backend
    else:
        try:
            resolved_transcription = TranscriptionBackend(transcription_backend.strip().lower())
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail="transcriptionBackend must be one of: auto, basic-pitch-onnx, dsp.",
            ) from exc

    if separation_backend is None:
        resolved_separation = defaults.separation_backend
    elif isinstance(separation_backend, SeparationBackend):
        resolved_separation = separation_backend
    else:
        try:
            resolved_separation = SeparationBackend(separation_backend.strip().lower())
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail="separationBackend must be one of: auto, demucs, dsp, none.",
            ) from exc

    return AnalysisOptions(
        transcription_backend=resolved_transcription,
        separation_backend=resolved_separation,
    )


def _start(
    request: Request,
    project: Project,
    options: AnalysisOptions | None = None,
) -> ProjectJobResponse:
    job = get_jobs(request).start(project.project_id, options=options)
    fresh = load_project(get_repo(request), project.project_id)
    return ProjectJobResponse(project=fresh, job=job)
