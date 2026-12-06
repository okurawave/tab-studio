from __future__ import annotations

from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from app.exporters.audio import ExportError, export_audio
from app.exporters.gp5 import export_gp5
from app.exporters.midi import export_midi
from app.routers.deps import get_repo, load_project
from app.routers.schemas import ExportAudioBody

router = APIRouter(prefix="/projects/{project_id}/export", tags=["export"])


@router.post("/gp5")
def export_guitar_pro(project_id: str, request: Request) -> Response:
    project = load_project(get_repo(request), project_id)
    payload = export_gp5(project)
    filename = f"{_safe(project.title)}.gp5"
    return Response(
        content=payload,
        media_type="application/octet-stream",
        headers={"Content-Disposition": _disposition(filename)},
    )


@router.post("/midi")
def export_standard_midi(project_id: str, request: Request) -> Response:
    project = load_project(get_repo(request), project_id)
    payload = export_midi(project)
    filename = f"{_safe(project.title)}.mid"
    return Response(
        content=payload,
        media_type="audio/midi",
        headers={"Content-Disposition": _disposition(filename)},
    )


@router.post("/audio")
def export_audio_mix(project_id: str, body: ExportAudioBody, request: Request) -> Response:
    repo = get_repo(request)
    project = load_project(repo, project_id)
    try:
        payload, media_type, filename, extra = export_audio(
            project,
            repo,
            body.mode,
            body.stem_id,
            body.stem_gains,
            body.format,
        )
    except ExportError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    headers = {"Content-Disposition": _disposition(filename), **extra}
    return Response(content=payload, media_type=media_type, headers=headers)


@router.get("/project")
def export_project_json(project_id: str, request: Request) -> Response:
    project = load_project(get_repo(request), project_id)
    payload = project.model_dump_json(by_alias=True, indent=2).encode("utf-8")
    filename = f"{_safe(project.title)}.tabstudio.json"
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": _disposition(filename)},
    )


def _safe(title: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in {"-", "_"} else "-" for character in (title or "project"))
    return cleaned.strip("-") or "project"


def _disposition(filename: str) -> str:
    ascii_name = filename.encode("ascii", errors="replace").decode("ascii").replace("?", "_")
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"
