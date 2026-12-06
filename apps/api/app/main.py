from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.engines.media import MediaDependencyError
from app.engines.ml_health import warmup_ml_health
from app.jobs.runner import JobRunner
from app.routers import api_router
from app.storage.repository import ProjectRepository

_LOCAL_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def create_app(data_dir: Path | None = None) -> FastAPI:
    settings = get_settings(data_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        warmup_ml_health()
        yield
        jobs: JobRunner = app.state.jobs
        jobs.shutdown()

    app = FastAPI(title="Tab Studio API", version=settings.version, lifespan=lifespan)
    app.state.settings = settings
    app.state.repo = ProjectRepository(settings.data_dir)
    app.state.jobs = JobRunner(app.state.repo)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_LOCAL_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "Accept-Ranges",
            "Content-Range",
            "Content-Length",
            "Content-Disposition",
            "X-Export-Fallback",
            "X-Export-Format",
        ],
    )
    app.include_router(api_router, prefix=settings.api_prefix)

    @app.exception_handler(MediaDependencyError)
    async def media_dependency_error(_request, exc: MediaDependencyError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    return app


app = create_app()
