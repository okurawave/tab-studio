from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.engines.ml_health import collect_ml_runtime_health
from app.routers.schemas import (
    HealthCapabilities,
    HealthResponse,
    MlRuntimeHealth,
    RhythmBackendHealth,
    SeparationBackendHealth,
    TranscriptionBackendHealth,
)

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health(
    request: Request,
    refresh: bool = Query(default=False, description="Force re-running cached ML backend probes."),
) -> HealthResponse:
    snapshot = collect_ml_runtime_health(refresh=refresh)
    flags = snapshot.capabilities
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
        ml_runtime=MlRuntimeHealth(
            device=snapshot.device,
            onnx_runtime_available=snapshot.onnx_runtime_available,
            onnx_providers=snapshot.onnx_providers,
            default_transcription_backend=snapshot.default_transcription_backend,
            default_separation_backend=snapshot.default_separation_backend,
            transcription=TranscriptionBackendHealth(
                backend="basic-pitch-onnx",
                package_available=snapshot.transcription.package_available,
                onnx_model_ready=snapshot.transcription.onnx_model_ready,
                model_loaded=snapshot.transcription.model_loaded,
                inference_verified=snapshot.transcription.inference_verified,
                model_path=snapshot.transcription.model_path,
                device=snapshot.transcription.device,
                reason=snapshot.transcription.reason,
            ),
            separation=SeparationBackendHealth(
                backend="demucs",
                package_available=snapshot.separation.package_available,
                model_ready=snapshot.separation.model_ready,
                inference_verified=snapshot.separation.inference_verified,
                device=snapshot.separation.device,
                reason=snapshot.separation.reason,
            ),
            rhythm=RhythmBackendHealth(
                backend=snapshot.rhythm.backend,
                package_available=snapshot.rhythm.package_available,
                reason=snapshot.rhythm.reason,
            ),
        ),
    )
