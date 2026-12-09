"""Model & hardware capability discovery router (`GET /api/models`)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.config import Settings, detect_hardware
from app.pipeline.rhythm_chords import list_available_beat_trackers
from app.pipeline.separation import list_available_separators
from app.pipeline.transcriber import get_transcriber, list_transcribers
from app.routers.schemas import ModelOption, ModelsResponse

router = APIRouter(tags=["models"])


def _to_model_option(raw: dict[str, object], default_kind: str) -> ModelOption:
    kind = str(raw.get("kind") or default_kind)
    return ModelOption(
        id=str(raw["id"]),
        name=str(raw.get("name") or raw["id"]),
        kind=kind,
        available=bool(raw.get("available", True)),
        is_custom=(kind == "custom" or str(raw["id"]).startswith("custom:")),
        device=str(raw.get("device") or "cpu"),
        description=str(raw.get("description") or ""),
    )


@router.get("/models", response_model=ModelsResponse)
def get_models(request: Request) -> ModelsResponse:
    settings: Settings = request.app.state.settings
    hw = detect_hardware(settings)

    transcribers_raw = list_transcribers(settings.custom_models_dir)
    separators_raw = list_available_separators()
    beat_trackers_raw = list_available_beat_trackers()

    active = get_transcriber(None, custom_models_dir=settings.custom_models_dir)

    return ModelsResponse(
        device=str(hw["device"]),
        gpu_name=hw["gpu_name"] if isinstance(hw["gpu_name"], str) else None,
        active_transcriber=active.id,
        available_transcribers=[_to_model_option(item, "oss") for item in transcribers_raw],
        available_separators=[_to_model_option(item, "separator") for item in separators_raw],
        available_beat_trackers=[_to_model_option(item, "beat_tracker") for item in beat_trackers_raw],
    )
