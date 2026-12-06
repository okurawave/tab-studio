from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CamelModel(BaseModel):
    """Wire models serialize as camelCase and accept either casing on input."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        use_enum_values=False,
    )


class SourceType(str, Enum):
    AUDIO_FILE = "AudioFile"
    VIDEO_FILE = "VideoFile"
    YOUTUBE_REFERENCE = "YouTubeReference"
    DIRECT_RECORDING = "DirectRecording"


class StemRole(str, Enum):
    FULL_MIX = "FullMix"
    GUITAR = "Guitar"
    GUITAR_LEAD = "GuitarLead"
    GUITAR_RHYTHM = "GuitarRhythm"
    BASS = "Bass"
    DRUMS = "Drums"
    VOCALS = "Vocals"
    OTHER = "Other"
    BACKING_NO_GUITAR = "BackingNoGuitar"


class SectionKind(str, Enum):
    INTRO = "Intro"
    VERSE = "Verse"
    PRE_CHORUS = "PreChorus"
    CHORUS = "Chorus"
    SOLO = "Solo"
    BRIDGE = "Bridge"
    OUTRO = "Outro"
    CUSTOM = "Custom"


class InstrumentKind(str, Enum):
    GUITAR = "Guitar"
    BASS = "Bass"


class Articulation(str, Enum):
    BEND = "Bend"
    VIBRATO = "Vibrato"
    HAMMER_ON = "HammerOn"
    PULL_OFF = "PullOff"
    SLIDE = "Slide"
    TAP = "Tap"
    HARMONIC = "Harmonic"
    PALM_MUTE = "PalmMute"
    DEAD_NOTE = "DeadNote"
    TREMOLO_PICKING = "TremoloPicking"
    WHAMMY_BAR = "WhammyBar"


class ReviewStatus(str, Enum):
    AUTO_ESTIMATED = "AutoEstimated"
    NEEDS_REVIEW = "NeedsReview"
    USER_CONFIRMED = "UserConfirmed"


class HypothesisTargetType(str, Enum):
    MUSICAL_EVENT = "MusicalEvent"
    FINGERING = "Fingering"
    TUNING = "Tuning"
    CAPO = "Capo"
    BEAT_GRID = "BeatGrid"
    TRACK_ASSIGNMENT = "TrackAssignment"


class HypothesisSource(str, Enum):
    AUDIO = "Audio"
    VIDEO_FRETBOARD = "VideoFretboard"
    VIDEO_TAB_OCR = "VideoTabOCR"
    USER_CONSTRAINT = "UserConstraint"


class TabGenerationMode(str, Enum):
    ORIGINAL_REPRODUCTION = "OriginalReproduction"
    OPTIMIZED_FINGERING = "OptimizedFingering"
    SIMPLIFIED = "Simplified"


class ConstraintScope(str, Enum):
    GLOBAL_TRACK = "GlobalTrack"
    TIME_RANGE = "TimeRange"
    SINGLE_EVENT = "SingleEvent"


class ConstraintType(str, Enum):
    LOCK_TUNING = "LockTuning"
    LOCK_CAPO = "LockCapo"
    LOCK_BEAT_GRID = "LockBeatGrid"
    LOCK_PITCH = "LockPitch"
    LOCK_FINGERING = "LockFingering"
    LOCK_ARTICULATION = "LockArticulation"
    EXCLUDE_REGION = "ExcludeRegion"


class JobStatus(str, Enum):
    QUEUED = "Queued"
    RUNNING = "Running"
    COMPLETED = "Completed"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


class AnalysisStage(str, Enum):
    INGEST = "Ingest"
    STEM_SEPARATION = "StemSeparation"
    RHYTHM_AND_STRUCTURE = "RhythmAndStructure"
    NOTE_TRANSCRIPTION = "NoteTranscription"
    FINGERING_OPTIMIZATION = "FingeringOptimization"
    COMPLETED = "Completed"


class FingeringSource(str, Enum):
    AUTO_ESTIMATED = "AutoEstimated"
    VIDEO_ASSISTED = "VideoAssisted"
    USER_CONFIRMED = "UserConfirmed"


class TranscriptionBackend(str, Enum):
    AUTO = "auto"
    BASIC_PITCH_ONNX = "basic-pitch-onnx"
    DSP = "dsp"


class SeparationBackend(str, Enum):
    AUTO = "auto"
    DEMUCS = "demucs"
    DSP = "dsp"
    NONE = "none"


class AnalysisOptions(CamelModel):
    transcription_backend: TranscriptionBackend = TranscriptionBackend.AUTO
    separation_backend: SeparationBackend = SeparationBackend.AUTO


class AnalysisMetadata(CamelModel):
    requested_backends: dict[str, str] = Field(default_factory=dict)
    active_backends: dict[str, str] = Field(default_factory=dict)
    fallback_used: bool = False
    fallback_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class VideoMeta(CamelModel):
    width: int
    height: int
    fps: float


class MediaAsset(CamelModel):
    asset_id: str
    source_type: SourceType
    source_uri_or_path: str
    original_filename: str
    duration_ms: float
    sample_rate: int
    has_video_track: bool = False
    video_meta: VideoMeta | None = None


class AudioStem(CamelModel):
    stem_id: str
    asset_id: str
    role: StemRole
    label: str
    time_offset_ms: float = 0.0
    ready: bool = False


class TempoPoint(CamelModel):
    real_time_ms: float
    musical_tick: int
    bpm: float


class TimeSignaturePoint(CamelModel):
    measure_index: int
    numerator: int
    denominator: int


class BeatMarker(CamelModel):
    real_time_ms: float
    beat_index: int
    is_user_locked: bool = False


class Section(CamelModel):
    section_id: str
    kind: SectionKind
    label: str
    start_ms: float
    end_ms: float
    start_measure: int
    end_measure: int


class ChordSpan(CamelModel):
    chord_id: str
    symbol: str
    start_ms: float
    end_ms: float
    start_tick: int
    end_tick: int
    confidence: float = Field(ge=0.0, le=1.0)
    review_status: ReviewStatus = ReviewStatus.AUTO_ESTIMATED


class TimelineSync(CamelModel):
    ppq: int = 480
    tempo_map: list[TempoPoint] = Field(default_factory=list)
    time_signature_map: list[TimeSignaturePoint] = Field(default_factory=list)
    beat_markers: list[BeatMarker] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    chords: list[ChordSpan] = Field(default_factory=list)


class InstrumentProfile(CamelModel):
    instrument_kind: InstrumentKind
    string_count: int = Field(ge=4, le=8)
    fret_count: int = Field(ge=12, le=30)
    tuning_pitches: list[int]
    capo_fret: int = 0
    preferred_position_range: tuple[int, int] | None = None
    open_string_preference: float = Field(default=0.5, ge=0.0, le=1.0)


class PitchContourPoint(CamelModel):
    offset_ms: float
    semitone_delta: float


class MusicalEvent(CamelModel):
    event_id: str
    track_id: str
    onset_ms: float
    duration_ms: float
    onset_tick: int
    duration_tick: int
    pitch_midi: int | None = None
    pitch_contour: list[PitchContourPoint] = Field(default_factory=list)
    velocity: int = Field(ge=0, le=127)
    articulations: list[Articulation] = Field(default_factory=list)
    review_status: ReviewStatus = ReviewStatus.AUTO_ESTIMATED
    confidence: float = Field(ge=0.0, le=1.0)


class HypothesisCandidate(CamelModel):
    candidate_id: str
    label: str
    payload: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    source: HypothesisSource


class TranscriptionHypothesis(CamelModel):
    hypothesis_id: str
    target_type: HypothesisTargetType
    target_id: str
    selected_candidate_id: str | None = None
    candidates: list[HypothesisCandidate] = Field(default_factory=list)


class FingeringAssignment(CamelModel):
    event_id: str
    string_index: int = Field(ge=1)
    fret: int = Field(ge=0)
    finger: int | None = None
    source: FingeringSource
    confidence: float = Field(ge=0.0, le=1.0)


class FingeringLayer(CamelModel):
    layer_id: str
    track_id: str
    mode: TabGenerationMode
    assignments: dict[str, FingeringAssignment] = Field(default_factory=dict)


class Track(CamelModel):
    track_id: str
    name: str
    linked_stem_id: str | None = None
    instrument_profile: InstrumentProfile
    active_generation_mode: TabGenerationMode = TabGenerationMode.OPTIMIZED_FINGERING
    events: list[MusicalEvent] = Field(default_factory=list)
    fingering_layers: dict[TabGenerationMode, FingeringLayer] = Field(default_factory=dict)


class UserConstraint(CamelModel):
    constraint_id: str
    scope: ConstraintScope
    constraint_type: ConstraintType
    target_id: str | None = None
    start_ms: float | None = None
    end_ms: float | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    is_active: bool = True


class EditOperation(CamelModel):
    operation_id: str
    timestamp: datetime
    action_type: str
    description: str
    before_snapshot: dict[str, Any] = Field(default_factory=dict)
    after_snapshot: dict[str, Any] = Field(default_factory=dict)


class StemMixChannel(CamelModel):
    gain: float = 1.0
    muted: bool = False
    solo: bool = False


class PracticeState(CamelModel):
    loop_enabled: bool = False
    loop_start_ms: float = 0.0
    loop_end_ms: float = 0.0
    playback_rate: float = 1.0
    transpose_semitones: int = 0
    metronome_enabled: bool = False
    count_in_beats: int = 0
    tab_synth_gain: float = 0.8
    tab_synth_muted: bool = False
    stem_mix: dict[str, StemMixChannel] = Field(default_factory=dict)


class Project(CamelModel):
    project_id: str
    schema_version: int = 1
    title: str
    artist: str = ""
    notes: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    training_data_consent: bool = False
    media_asset: MediaAsset
    stems: list[AudioStem] = Field(default_factory=list)
    timeline_sync: TimelineSync = Field(default_factory=TimelineSync)
    tracks: list[Track] = Field(default_factory=list)
    hypotheses: list[TranscriptionHypothesis] = Field(default_factory=list)
    constraints: list[UserConstraint] = Field(default_factory=list)
    edit_history: list[EditOperation] = Field(default_factory=list)
    practice_state: PracticeState = Field(default_factory=PracticeState)
    analysis_metadata: AnalysisMetadata | None = None


class StageResult(CamelModel):
    status: JobStatus
    duration_ms: float | None = None
    engine_name: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None


class AnalysisJob(CamelModel):
    job_id: str
    project_id: str
    status: JobStatus
    current_stage: AnalysisStage
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str = ""
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    stage_results: dict[str, StageResult] = Field(default_factory=dict)
    requested_backends: dict[str, str] = Field(default_factory=dict)
    active_backends: dict[str, str] = Field(default_factory=dict)
    fallback_used: bool = False
    fallback_reasons: list[str] = Field(default_factory=list)
