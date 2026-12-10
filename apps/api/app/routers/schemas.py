"""FastAPI request and response schemas (snake_case wire contract)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from app.domain.models import (
    ArticulationKind,
    FingeringMode,
    GuitarScore,
    GuitarStyleHint,
    ProjectSummary,
)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    cuda_available: bool
    gpu_name: str | None = None
    ffmpeg_available: bool


class ModelOption(BaseModel):
    id: str
    name: str
    kind: str
    available: bool = True
    is_custom: bool = False
    device: str = "cpu"
    description: str = ""


class ModelsResponse(BaseModel):
    device: str
    gpu_name: str | None = None
    active_transcriber: str
    available_transcribers: list[ModelOption] = Field(default_factory=list)
    available_separators: list[ModelOption] = Field(default_factory=list)
    available_beat_trackers: list[ModelOption] = Field(default_factory=list)


class ProjectListResponse(BaseModel):
    projects: list[ProjectSummary] = Field(default_factory=list)


class ProjectJobCreatedResponse(BaseModel):
    project_id: str
    job_id: str


class CreateFromUrlRequest(BaseModel):
    url: str = Field(min_length=4)
    style_hint: GuitarStyleHint = GuitarStyleHint.AUTO
    transcriber: str | None = None
    title: str | None = None


class CreateDemoRequest(BaseModel):
    style_hint: GuitarStyleHint = GuitarStyleHint.ELECTRIC_BAND
    transcriber: str | None = None


class ReanalyzeRequest(BaseModel):
    style_hint: GuitarStyleHint | None = None
    transcriber: str | None = None
    from_stage: Literal["separation", "transcription"] | None = None


class UpdateNotePatch(BaseModel):
    action: Literal["update_note"] = "update_note"
    note_id: str
    string_number: int | None = Field(default=None, ge=1, le=6)
    fret: int | None = Field(default=None, ge=0, le=24)
    pitch_midi: int | None = Field(default=None, ge=0, le=127)
    articulations: list[ArticulationKind] | None = None
    bend_semitones: float | None = Field(default=None, ge=0.25, le=3.0)
    bend_release: bool | None = None
    slide_type: Literal["shift", "in_up", "out_down"] | None = None
    delete: bool = False
    track_id: str | None = None


class ShiftStringPatch(BaseModel):
    action: Literal["shift_string"] = "shift_string"
    note_id: str
    target_string: int | None = Field(default=None, ge=1, le=6)
    delta_string: int | None = Field(default=None, ge=-5, le=5)
    track_id: str | None = None


class SetSetupPatch(BaseModel):
    action: Literal["set_setup"] = "set_setup"
    tuning_name: str | None = None
    open_strings_midi: list[int] | None = None
    capo_fret: int | None = Field(default=None, ge=0, le=12)
    is_acoustic: bool | None = None
    fingering_mode: FingeringMode | None = None
    track_id: str | None = None

    @field_validator("open_strings_midi")
    @classmethod
    def _validate_six_strings(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if len(value) != 6:
            raise ValueError("open_strings_midi must contain exactly 6 MIDI values (high E to low E)")
        for midi in value:
            if not (12 <= midi <= 108):
                raise ValueError(f"open string MIDI pitch out of range: {midi}")
        return list(value)


class RegridRhythmPatch(BaseModel):
    action: Literal["regrid_rhythm"] = "regrid_rhythm"
    tempo_multiplier: float = Field(default=1.0, gt=0.1, le=4.0)
    beat_offset: int = Field(default=0, ge=-16, le=16)
    track_id: str | None = None


class ReplaceScorePatch(BaseModel):
    action: Literal["replace_score"] = "replace_score"
    score: GuitarScore
    track_id: str | None = None


class SelectTrackPatch(BaseModel):
    action: Literal["select_track"] = "select_track"
    track_id: str


ScorePatchRequest = Annotated[
    UpdateNotePatch
    | ShiftStringPatch
    | SetSetupPatch
    | RegridRhythmPatch
    | ReplaceScorePatch
    | SelectTrackPatch,
    Field(discriminator="action"),
]


class SaveToCorpusResponse(BaseModel):
    corpus_path: str
    saved_at: str
    locked_note_count: int
