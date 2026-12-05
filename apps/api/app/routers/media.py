from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Query, Request

from app.engines.media import read_wav
from app.engines.visualization import log_spectrogram, waveform_peaks
from app.routers.deps import get_repo, load_project
from app.routers.schemas import PeaksResponse, SpectrogramResponse
from app.routers.streaming import media_type_for, ranged_file
from app.storage.repository import atomic_write_text

router = APIRouter(prefix="/projects/{project_id}", tags=["media"])


@router.get("/media/original")
def original_media(project_id: str, request: Request):
    repo = get_repo(request)
    project = load_project(repo, project_id)
    path = repo.original_media_path(project)
    if not path.is_file():
        audio = repo.audio_path(project_id)
        if not audio.is_file():
            raise HTTPException(status_code=404, detail="Original media is not available.")
        path = audio
    return ranged_file(path, request, media_type_for(path))


@router.get("/stems/{stem_id}/audio")
def stem_audio(project_id: str, stem_id: str, request: Request):
    repo = get_repo(request)
    project = load_project(repo, project_id)
    if not any(stem.stem_id == stem_id for stem in project.stems):
        raise HTTPException(status_code=404, detail=f"Stem '{stem_id}' was not found.")
    path = repo.stem_path(project_id, stem_id)
    if not path.is_file():
        raise HTTPException(status_code=409, detail=f"Stem '{stem_id}' is not ready.")
    return ranged_file(path, request, "audio/wav")


@router.get("/stems/{stem_id}/peaks", response_model=PeaksResponse)
def stem_peaks(
    project_id: str,
    stem_id: str,
    request: Request,
    buckets: int = Query(default=1200, ge=1, le=8000),
) -> PeaksResponse:
    repo = get_repo(request)
    project = load_project(repo, project_id)
    path = _ready_stem(repo, project_id, project, stem_id)
    cache = repo.cache_dir(project_id) / f"peaks-{stem_id}-{buckets}-{path.stat().st_size}.json"
    if cache.is_file():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        return PeaksResponse.model_validate(payload)
    audio, sample_rate = read_wav(path)
    duration_ms = float(audio.shape[0] / sample_rate * 1000.0)
    response = PeaksResponse(
        stem_id=stem_id,
        duration_ms=duration_ms,
        buckets=buckets,
        peaks=waveform_peaks(audio, buckets),
    )
    atomic_write_text(cache, response.model_dump_json(by_alias=True))
    return response


@router.get("/stems/{stem_id}/spectrogram", response_model=SpectrogramResponse)
def stem_spectrogram(
    project_id: str,
    stem_id: str,
    request: Request,
    frames: int = Query(default=480, ge=1, le=2000),
    bins: int = Query(default=96, ge=1, le=512),
) -> SpectrogramResponse:
    repo = get_repo(request)
    project = load_project(repo, project_id)
    path = _ready_stem(repo, project_id, project, stem_id)
    cache = repo.cache_dir(project_id) / f"spec-{stem_id}-{frames}-{bins}-{path.stat().st_size}.json"
    if cache.is_file():
        return SpectrogramResponse.model_validate_json(cache.read_text(encoding="utf-8"))
    audio, sample_rate = read_wav(path)
    magnitudes, low, high = log_spectrogram(audio, sample_rate, frames, bins)
    response = SpectrogramResponse(
        stem_id=stem_id,
        duration_ms=float(audio.shape[0] / sample_rate * 1000.0),
        min_freq_hz=low,
        max_freq_hz=high,
        frames=frames,
        bins=bins,
        magnitudes=magnitudes,
    )
    atomic_write_text(cache, response.model_dump_json(by_alias=True))
    return response


def _ready_stem(repo, project_id: str, project, stem_id: str):
    if not any(stem.stem_id == stem_id for stem in project.stems):
        raise HTTPException(status_code=404, detail=f"Stem '{stem_id}' was not found.")
    path = repo.stem_path(project_id, stem_id)
    if not path.is_file():
        raise HTTPException(status_code=409, detail=f"Stem '{stem_id}' is not ready.")
    return path
