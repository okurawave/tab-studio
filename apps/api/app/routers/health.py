"""Health check router (`GET /api/health`)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.config import detect_hardware
from app.routers.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    settings = getattr(request.app.state, "settings", None)
    hw = detect_hardware(settings)
    return HealthResponse(
        status="ok",
        cuda_available=bool(hw["cuda_available"]),
        gpu_name=hw["gpu_name"] if isinstance(hw["gpu_name"], str) else None,
        ffmpeg_available=bool(hw["ffmpeg_available"]),
    )
