from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator

from app.domain.ids import new_id, utc_now_iso

PPQ = 960


class GuitarStyleHint(StrEnum):
    AUTO = "auto"
    ELECTRIC_BAND = "electric_band"
    ACOUSTIC_BAND = "acoustic_band"
    SOLO_GUITAR = "solo_guitar"


class FingeringMode(StrEnum):
    STANDARD = "standard"
    ERGONOMIC = "ergonomic"
    EASY = "easy"


class ArticulationKind(StrEnum):
    HAMMER_ON = "hammer_on"
    PULL_OFF = "pull_off"
    SLIDE = "slide"
    BEND = "bend"
    DEAD_NOTE = "dead_note"
    HARMONIC = "harmonic"


class ProjectStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class JobStage(StrEnum):
    QUEUED = "queued"
    INGEST = "ingest"
    SEPARATION = "separation"
    RHYTHM_CHORDS = "rhythm_chords"
    TRANSCRIPTION = "transcription"
    QUANTIZE_FINGERING = "quantize_fingering"
    COMPLETED = "completed"
    FAILED = "failed"


class InstrumentSetup(BaseModel):
    tuning_name: str = "Standard"
    # Index 0 = string 1 (high E4=64), index 5 = string 6 (low E2=40)
    open_strings_midi: list[int] = Field(default_factory=lambda: [64, 59, 55, 50, 45, 40])
    capo_fret: int = Field(default=0, ge=0, le=12)
    is_acoustic: bool = False
    fingering_mode: FingeringMode = FingeringMode.STANDARD

    @field_validator("open_strings_midi")
    @classmethod
    def _validate_six_strings(cls, value: list[int]) -> list[int]:
        if len(value) != 6:
            raise ValueError("open_strings_midi must contain exactly 6 MIDI values (high E to low E)")
        for midi in value:
            if not (12 <= midi <= 108):
                raise ValueError(f"open string MIDI pitch out of range: {midi}")
        return list(value)


class TabNote(BaseModel):
    note_id: str = Field(default_factory=lambda: new_id("note"))
    pitch_midi: int = Field(ge=0, le=127)
    string_number: int = Field(ge=1, le=6)
    fret: int = Field(ge=0, le=24)
    velocity: int = Field(default=90, ge=1, le=127)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    tied_from_prev: bool = False
    articulations: list[ArticulationKind] = Field(default_factory=list)
    user_locked: bool = False


class ScoreBeat(BaseModel):
    beat_id: str = Field(default_factory=lambda: new_id("beat"))
    start_tick: int = Field(ge=0)
    duration_tick: int = Field(gt=0)
    tuplet: tuple[int, int] | None = None
    dotted: bool = False
    is_rest: bool = False
    strum_direction: str | None = None
    notes: list[TabNote] = Field(default_factory=list)


class ChordSymbol(BaseModel):
    tick: int = Field(ge=0)
    label: str
    root_pc: int = Field(ge=0, le=11)
    quality: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class ScoreMeasure(BaseModel):
    index: int = Field(ge=0)
    start_tick: int = Field(ge=0)
    numerator: int = Field(default=4, ge=1)
    denominator: int = Field(default=4, ge=1)
    bpm: float = Field(default=120.0, gt=0.0)
    chords: list[ChordSymbol] = Field(default_factory=list)
    beats: list[ScoreBeat] = Field(default_factory=list)


class BeatAnchor(BaseModel):
    tick: int = Field(ge=0)
    time_ms: float = Field(ge=0.0)


class CapoCandidate(BaseModel):
    tuning_name: str
    open_strings_midi: list[int]
    capo_fret: int = Field(ge=0, le=12)
    playability_score: float
    reason: str


class RawNoteEvent(BaseModel):
    onset_sec: float = Field(ge=0.0)
    offset_sec: float = Field(ge=0.0)
    pitch_midi: int = Field(ge=0, le=127)
    confidence: float = Field(ge=0.0, le=1.0)
    string_hint: int | None = Field(default=None, ge=1, le=6)
    fret_hint: int | None = Field(default=None, ge=0, le=24)
    articulation_hint: str | None = None

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.offset_sec - self.onset_sec)


class GuitarScore(BaseModel):
    ppq: int = PPQ
    bpm: float = Field(default=120.0, gt=0.0)
    time_signature: tuple[int, int] = (4, 4)
    tempo_multiplier: float = Field(default=1.0, gt=0.0)
    beat_offset: int = 0
    setup: InstrumentSetup = Field(default_factory=InstrumentSetup)
    beat_anchors: list[BeatAnchor] = Field(default_factory=list)
    measures: list[ScoreMeasure] = Field(default_factory=list)


class MediaAssets(BaseModel):
    has_full_mix: bool = False
    has_guitar: bool = False
    has_backing: bool = False
    has_video: bool = False
    duration_ms: float = Field(default=0.0, ge=0.0)
    sample_rate: int = Field(default=44100, gt=0)


class AnalysisInfo(BaseModel):
    mix_classification: str = "band_mix"
    separation_engine: str = ""
    beat_engine: str = ""
    transcriber_engine: str = ""
    device_used: str = "cpu"
    elapsed_sec: float = Field(default=0.0, ge=0.0)


class ProjectSummary(BaseModel):
    project_id: str
    title: str
    artist: str = ""
    source_url: str | None = None
    source_type: str = "url"
    style_hint: GuitarStyleHint = GuitarStyleHint.AUTO
    status: ProjectStatus = ProjectStatus.QUEUED
    created_at: str
    updated_at: str
    duration_ms: float = 0.0
    bpm: float = 120.0
    tuning_name: str = "Standard"
    capo_fret: int = 0
    has_video: bool = False
    measure_count: int = 0


class Project(BaseModel):
    project_id: str = Field(default_factory=lambda: new_id("proj"))
    title: str
    artist: str = ""
    source_url: str | None = None
    source_type: str = "url"
    style_hint: GuitarStyleHint = GuitarStyleHint.AUTO
    status: ProjectStatus = ProjectStatus.QUEUED
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    media: MediaAssets = Field(default_factory=MediaAssets)
    analysis: AnalysisInfo = Field(default_factory=AnalysisInfo)
    score: GuitarScore = Field(default_factory=GuitarScore)
    capo_candidates: list[CapoCandidate] = Field(default_factory=list)
    raw_notes: list[RawNoteEvent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None

    def to_summary(self) -> ProjectSummary:
        return ProjectSummary(
            project_id=self.project_id,
            title=self.title,
            artist=self.artist,
            source_url=self.source_url,
            source_type=self.source_type,
            style_hint=self.style_hint,
            status=self.status,
            created_at=self.created_at,
            updated_at=self.updated_at,
            duration_ms=self.media.duration_ms,
            bpm=self.score.bpm,
            tuning_name=self.score.setup.tuning_name,
            capo_fret=self.score.setup.capo_fret,
            has_video=self.media.has_video,
            measure_count=len(self.score.measures),
        )


class JobProgress(BaseModel):
    job_id: str
    project_id: str
    stage: JobStage = JobStage.QUEUED
    status: ProjectStatus = ProjectStatus.QUEUED
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str = ""
    updated_at: str = Field(default_factory=utc_now_iso)
    error: str | None = None
