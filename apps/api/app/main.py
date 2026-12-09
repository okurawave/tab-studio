"""Tab Studio FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.jobs.runner import JobRunner
from app.routers import export, health, media, models, projects
from app.storage.repository import ProjectRepository


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and wire a Tab Studio FastAPI app instance (isolated per settings for tests)."""
    resolved_settings = settings or get_settings()
    resolved_settings.ensure_directories()

    repository = ProjectRepository(resolved_settings.projects_dir)
    job_runner = JobRunner(repository=repository, settings=resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        job_runner.shutdown(wait=False)

    app = FastAPI(
        title="Tab Studio API",
        version="0.2.0",
        description="Local GPU-capable AI Guitar Transcription & TAB Studio API",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.repository = repository
    app.state.job_runner = job_runner

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition", "Content-Range", "Accept-Ranges", "Content-Length"],
    )

    app.include_router(health.router, prefix="/api")
    app.include_router(models.router, prefix="/api")
    app.include_router(projects.router, prefix="/api")
    app.include_router(media.router, prefix="/api")
    app.include_router(export.router, prefix="/api")

    return app


app = create_app()
