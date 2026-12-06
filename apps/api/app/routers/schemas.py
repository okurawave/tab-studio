from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from app.domain.models import (
    AnalysisJob,
    CamelModel,
    FingeringLayer,
    InstrumentKind,
    InstrumentProfile,
    Project,
    SeparationBackend,
    SourceType,
    TabGenerationMode,
    TimelineSync,
    Track,
    TranscriptionBackend,
    UserConstraint,
)


class HealthCapabilities(CamelModel):
    demucs: bool
    basic_pitch: bool
    librosa: bool
    yt_dlp: bool
    ffmpeg: bool


class TranscriptionBackendHealth(CamelModel):
    backend: str
    package_available: bool
    onnx_model_ready: bool
    model_loaded: bool
    inference_verified: bool
    model_path: str | None = None
    device: str
    reason: str | None = None


class SeparationBackendHealth(CamelModel):
    backend: str
    package_available: bool
    model_ready: bool
    inference_verified: bool
    device: str
    reason: str | None = None


class RhythmBackendHealth(CamelModel):
    backend: str
    package_available: bool
    reason: str | None = None


class MlRuntimeHealth(CamelModel):
    device: str
    onnx_runtime_available: bool
    onnx_providers: list[str] = Field(default_factory=list)
    default_transcription_backend: str
    default_separation_backend: str
    transcription: TranscriptionBackendHealth
    separation: SeparationBackendHealth
    rhythm: RhythmBackendHealth


class HealthResponse(CamelModel):
    status: str
    version: str
    capabilities: HealthCapabilities
    ml_runtime: MlRuntimeHealth


class ProjectSummary(CamelModel):
    project_id: str
    title: str
    artist: str
    duration_ms: float
    source_type: SourceType
    updated_at: datetime
    track_count: int


class ProjectListResponse(CamelModel):
    projects: list[ProjectSummary]


class ProjectJobResponse(CamelModel):
    project: Project
    job: AnalysisJob


class DemoCreate(CamelModel):
    title: str | None = None
    instrument_kind: InstrumentKind | None = None
    transcription_backend: TranscriptionBackend | None = None
    separation_backend: SeparationBackend | None = None


class YouTubeImport(CamelModel):
    url: str
    title: str | None = None
    artist: str | None = None
    instrument_kind: InstrumentKind | None = None
    string_count: int | None = Field(default=None, ge=4, le=8)
    transcription_backend: TranscriptionBackend | None = None
    separation_backend: SeparationBackend | None = None


class TimeSignatureBody(CamelModel):
    numerator: int = Field(ge=1, le=16)
    denominator: int


class RecomputeFingeringBody(CamelModel):
    instrument_profile: InstrumentProfile | None = None
    mode: TabGenerationMode | None = None
    constraints: list[UserConstraint] | None = None


class RecomputeFingeringResponse(CamelModel):
    track: Track
    fingering_layer: FingeringLayer


class AdjustBeatGridBody(CamelModel):
    tempo_multiplier: float | None = Field(default=None, gt=0)
    first_beat_offset_ms: float | None = None
    time_signature: TimeSignatureBody | None = None


class AdjustBeatGridResponse(CamelModel):
    timeline_sync: TimelineSync
    tracks: list[Track]


class DeletedResponse(CamelModel):
    deleted: bool
    project_id: str


class PeaksResponse(CamelModel):
    stem_id: str
    duration_ms: float
    buckets: int
    peaks: list[float]


class SpectrogramResponse(CamelModel):
    stem_id: str
    duration_ms: float
    min_freq_hz: float
    max_freq_hz: float
    frames: int
    bins: int
    magnitudes: list[list[float]]


class ExportAudioBody(CamelModel):
    mode: Literal["stem", "backing_no_guitar", "custom_mix"]
    stem_id: str | None = None
    stem_gains: dict[str, float] | None = None
    format: Literal["wav", "mp3"]
