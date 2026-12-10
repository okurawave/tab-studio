from __future__ import annotations

from pathlib import Path

from app.pipeline.transcriber.base import TranscriberBackend, TranscriberMeta
from app.pipeline.transcriber.custom_backend import (
    CustomCheckpointTranscriber,
    CustomModelManifest,
    discover_custom_transcribers,
)
from app.pipeline.transcriber.ensemble import HybridEnsembleTranscriber
from app.pipeline.transcriber.oss_backends import (
    BasicPitchTranscriber,
    GuitarDSPTranscriber,
    YourMT3Transcriber,
)


def _builtin_transcribers() -> list[TranscriberBackend]:
    return [
        HybridEnsembleTranscriber(),
        YourMT3Transcriber(),
        BasicPitchTranscriber(),
        GuitarDSPTranscriber(),
    ]


def discover_transcribers(custom_models_dir: Path | str | None = None) -> list[TranscriberBackend]:
    """Return all built-in + custom discovered transcriber backends."""
    custom = discover_custom_transcribers(custom_models_dir)
    return [*custom, *_builtin_transcribers()]


def list_transcribers(custom_models_dir: Path | str | None = None) -> list[dict[str, object]]:
    """Return serializable metadata dicts for all transcribers (for `GET /api/models`)."""
    items: list[dict[str, object]] = []
    for backend in discover_transcribers(custom_models_dir):
        meta = TranscriberMeta(
            id=backend.id,
            name=backend.name,
            kind=backend.kind,
            available=backend.is_available(),
            device=backend.preferred_device(),
            description=backend.description,
        )
        items.append(meta.to_dict())
    return items


def get_transcriber(
    name: str | None = None,
    custom_models_dir: Path | str | None = None,
) -> TranscriberBackend:
    """Resolve a requested transcriber by id, or pick the best available default."""
    all_backends = discover_transcribers(custom_models_dir)
    by_id = {b.id: b for b in all_backends}

    if name and name.lower() not in ("auto", "default"):
        requested = by_id.get(name)
        if requested is not None and requested.is_available():
            return requested
        # Allow shorthand custom name without `custom:` prefix
        prefixed = by_id.get(f"custom:{name}")
        if prefixed is not None and prefixed.is_available():
            return prefixed

    # Priority order for auto selection: available custom -> hybrid_ensemble -> yourmt3 -> basic_pitch -> guitar_dsp
    for backend in all_backends:
        if backend.is_available():
            return backend

    return GuitarDSPTranscriber()


__all__ = [
    "BasicPitchTranscriber",
    "CustomCheckpointTranscriber",
    "CustomModelManifest",
    "GuitarDSPTranscriber",
    "HybridEnsembleTranscriber",
    "TranscriberBackend",
    "TranscriberMeta",
    "YourMT3Transcriber",
    "discover_custom_transcribers",
    "discover_transcribers",
    "get_transcriber",
    "list_transcribers",
]
