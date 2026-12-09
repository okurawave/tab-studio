"""Score & corpus export router (`GET /export/{fmt}` and `POST /save-to-corpus`)."""

from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse

from app.config import Settings
from app.exporters.dataset import build_corpus_zip, save_project_to_corpus
from app.exporters.gp5 import export_gp5
from app.exporters.midi import export_midi
from app.routers.schemas import SaveToCorpusResponse
from app.storage.repository import ProjectRepository

router = APIRouter(tags=["export"])

_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _safe_filename_stem(title: str, fallback: str) -> str:
    stem = _SLUG_RE.sub("_", (title or "").strip()).strip("_")
    return (stem or fallback)[:64]


@router.get("/projects/{project_id}/export/{fmt}")
def export_project(project_id: str, fmt: str, request: Request) -> Response:
    repo: ProjectRepository = request.app.state.repository
    project = repo.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

    stem = _safe_filename_stem(project.title, project.project_id)
    fmt_key = fmt.strip().lower()

    if fmt_key == "gp5":
        data = export_gp5(project)
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{stem}.gp5"',
                "Content-Length": str(len(data)),
            },
        )

    if fmt_key == "midi":
        data = export_midi(project)
        return Response(
            content=data,
            media_type="audio/midi",
            headers={
                "Content-Disposition": f'attachment; filename="{stem}.mid"',
                "Content-Length": str(len(data)),
            },
        )

    if fmt_key == "backing_wav":
        try:
            path, content_type = repo.resolve_media_path(project_id, "backing")
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise HTTPException(
                status_code=404,
                detail="Backing track WAV is not available for this project",
            ) from exc
        return FileResponse(
            path=path,
            media_type=content_type,
            filename=f"{stem}_backing.wav",
        )

    if fmt_key == "corpus_zip":
        data = build_corpus_zip(project, repo)
        return Response(
            content=data,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{stem}_corpus.zip"',
                "Content-Length": str(len(data)),
            },
        )

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported export format {fmt!r}. Expected one of: gp5, midi, backing_wav, corpus_zip",
    )


@router.post("/projects/{project_id}/save-to-corpus", response_model=SaveToCorpusResponse)
def save_to_corpus(project_id: str, request: Request) -> SaveToCorpusResponse:
    repo: ProjectRepository = request.app.state.repository
    settings: Settings = request.app.state.settings
    project = repo.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f"Project not found: {project_id}")

    result = save_project_to_corpus(project, repo, settings.corpus_dir)
    return SaveToCorpusResponse(
        corpus_path=str(result["corpus_path"]),
        saved_at=str(result["saved_at"]),
        locked_note_count=int(result["locked_note_count"]),
    )
