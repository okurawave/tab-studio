from __future__ import annotations

from fastapi import APIRouter, Request

from app.engines.optional_imports import capability_flags
from app.routers.schemas import HealthCapabilities, HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    flags = capability_flags()
    return HealthResponse(
        status="ok",
        version=request.app.state.settings.version,
        capabilities=HealthCapabilities(
            demucs=flags["demucs"],
            basic_pitch=flags["basicPitch"],
            librosa=flags["librosa"],
            yt_dlp=flags["ytDlp"],
            ffmpeg=flags["ffmpeg"],
        ),
    )
