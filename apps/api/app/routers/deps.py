from __future__ import annotations

from fastapi import HTTPException, Request

from app.domain.models import InstrumentKind, Project
from app.jobs.runner import JobRunner
from app.storage.repository import ProjectNotFoundError, ProjectRepository


def get_repo(request: Request) -> ProjectRepository:
    return request.app.state.repo


def get_jobs(request: Request) -> JobRunner:
    return request.app.state.jobs


def load_project(repo: ProjectRepository, project_id: str) -> Project:
    try:
        return repo.load(project_id)
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Project '{exc.project_id}' was not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def parse_instrument(value: str | None) -> InstrumentKind:
    if not value:
        return InstrumentKind.GUITAR
    try:
        return InstrumentKind(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="instrumentKind must be 'Guitar' or 'Bass'.") from exc
