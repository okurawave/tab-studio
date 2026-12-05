from fastapi import APIRouter

from app.routers import export, health, jobs, media, projects, workspace

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(projects.router)
api_router.include_router(jobs.router)
api_router.include_router(workspace.router)
api_router.include_router(media.router)
api_router.include_router(export.router)
