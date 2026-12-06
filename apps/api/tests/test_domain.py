from __future__ import annotations

from datetime import datetime, timezone

from app.domain.models import (
    AnalysisJob,
    AnalysisStage,
    Articulation,
    AudioStem,
    BeatMarker,
    ChordSpan,
    ConstraintScope,
    ConstraintType,
    EditOperation,
    FingeringAssignment,
    FingeringLayer,
    FingeringSource,
    HypothesisCandidate,
    HypothesisSource,
    HypothesisTargetType,
    InstrumentKind,
    InstrumentProfile,
    JobStatus,
    MediaAsset,
    MusicalEvent,
    PitchContourPoint,
    PracticeState,
    Project,
    ReviewStatus,
    Section,
    SectionKind,
    SourceType,
    StageResult,
    StemMixChannel,
    StemRole,
    TabGenerationMode,
    TempoPoint,
    TimeSignaturePoint,
    TimelineSync,
    Track,
    TranscriptionHypothesis,
    UserConstraint,
    VideoMeta,
)


def _project() -> Project:
    now = datetime(2026, 5, 1, tzinfo=timezone.utc)
    return Project(
        project_id="proj-1",
        title="Blue Bossa",
        artist="Demo",
        notes="sketch",
        created_at=now,
        updated_at=now,
        media_asset=MediaAsset(
            asset_id="asset-1",
            source_type=SourceType.AUDIO_FILE,
            source_uri_or_path="media/audio.wav",
            original_filename="blue.wav",
            duration_ms=8000,
            sample_rate=44100,
            has_video_track=False,
            video_meta=None,
        ),
        stems=[
            AudioStem(
                stem_id="stem-1",
                asset_id="asset-1",
                role=StemRole.GUITAR,
                label="Guitar",
                time_offset_ms=0,
                ready=True,
            )
        ],
        timeline_sync=TimelineSync(
            tempo_map=[TempoPoint(real_time_ms=0, musical_tick=0, bpm=120)],
            time_signature_map=[TimeSignaturePoint(measure_index=0, numerator=4, denominator=4)],
            beat_markers=[BeatMarker(real_time_ms=0, beat_index=0, is_user_locked=False)],
            sections=[
                Section(
                    section_id="sec-1",
                    kind=SectionKind.VERSE,
                    label="Verse",
                    start_ms=0,
                    end_ms=8000,
                    start_measure=0,
                    end_measure=3,
                )
            ],
            chords=[
                ChordSpan(
                    chord_id="ch-1",
                    symbol="Am",
                    start_ms=0,
                    end_ms=2000,
                    start_tick=0,
                    end_tick=1920,
                    confidence=0.8,
                    review_status=ReviewStatus.AUTO_ESTIMATED,
                )
            ],
        ),
        tracks=[
            Track(
                track_id="track-1",
                name="Guitar",
                linked_stem_id="stem-1",
                instrument_profile=InstrumentProfile(
                    instrument_kind=InstrumentKind.GUITAR,
                    string_count=6,
                    fret_count=22,
                    tuning_pitches=[40, 45, 50, 55, 59, 64],
                    capo_fret=0,
                    preferred_position_range=(0, 12),
                    open_string_preference=0.4,
                ),
                active_generation_mode=TabGenerationMode.OPTIMIZED_FINGERING,
                events=[
                    MusicalEvent(
                        event_id="evt-1",
                        track_id="track-1",
                        onset_ms=0,
                        duration_ms=400,
                        onset_tick=0,
                        duration_tick=384,
                        pitch_midi=64,
                        pitch_contour=[PitchContourPoint(offset_ms=20, semitone_delta=0.4)],
                        velocity=96,
                        articulations=[Articulation.BEND],
                        review_status=ReviewStatus.NEEDS_REVIEW,
                        confidence=0.66,
                    )
                ],
                fingering_layers={
                    TabGenerationMode.OPTIMIZED_FINGERING: FingeringLayer(
                        layer_id="layer-1",
                        track_id="track-1",
                        mode=TabGenerationMode.OPTIMIZED_FINGERING,
                        assignments={
                            "evt-1": FingeringAssignment(
                                event_id="evt-1",
                                string_index=1,
                                fret=0,
                                finger=None,
                                source=FingeringSource.AUTO_ESTIMATED,
                                confidence=0.9,
                            )
                        },
                    )
                },
            )
        ],
        hypotheses=[
            TranscriptionHypothesis(
                hypothesis_id="hyp-1",
                target_type=HypothesisTargetType.MUSICAL_EVENT,
                target_id="evt-1",
                selected_candidate_id="cand-1",
                candidates=[
                    HypothesisCandidate(
                        candidate_id="cand-1",
                        label="E4",
                        payload={"pitchMidi": 64},
                        confidence=0.8,
                        source=HypothesisSource.AUDIO,
                    )
                ],
            )
        ],
        constraints=[
            UserConstraint(
                constraint_id="con-1",
                scope=ConstraintScope.SINGLE_EVENT,
                constraint_type=ConstraintType.LOCK_FINGERING,
                target_id="evt-1",
                payload={"stringIndex": 1, "fret": 0},
                is_active=True,
            )
        ],
        edit_history=[
            EditOperation(
                operation_id="op-1",
                timestamp=now,
                action_type="edit-note",
                description="Moved a fret",
                before_snapshot={"fret": 1},
                after_snapshot={"fret": 0},
            )
        ],
        practice_state=PracticeState(
            loop_enabled=True,
            loop_start_ms=0,
            loop_end_ms=2000,
            playback_rate=0.75,
            transpose_semitones=-2,
            metronome_enabled=True,
            count_in_beats=4,
            tab_synth_gain=0.5,
            tab_synth_muted=False,
            stem_mix={"stem-1": StemMixChannel(gain=0.8, muted=False, solo=True)},
        ),
    )


def test_training_data_consent_defaults_to_false() -> None:
    project = _project()
    assert project.training_data_consent is False
    dumped = project.model_dump(by_alias=True)
    assert dumped["trainingDataConsent"] is False
    omitted = Project.model_validate(
        {
            "projectId": "p",
            "title": "t",
            "mediaAsset": dumped["mediaAsset"],
        }
    )
    assert omitted.training_data_consent is False
    assert omitted.schema_version == 1


def test_camel_case_round_trip() -> None:
    project = _project()
    raw = project.model_dump_json(by_alias=True)
    assert "projectId" in raw
    assert "trainingDataConsent" in raw
    assert "onsetMs" in raw
    assert "fingeringLayers" in raw
    restored = Project.model_validate_json(raw)
    assert restored == project
    assert restored.model_dump(by_alias=True)["tracks"][0]["fingeringLayers"]["OptimizedFingering"]["mode"] == (
        "OptimizedFingering"
    )


def test_snake_case_input_is_accepted() -> None:
    project = _project()
    payload = project.model_dump(by_alias=False, mode="json")
    restored = Project.model_validate(payload)
    assert restored.project_id == "proj-1"
    assert restored.tracks[0].events[0].onset_ms == 0


def test_enum_wire_values_match_the_contract() -> None:
    assert [item.value for item in SourceType] == [
        "AudioFile",
        "VideoFile",
        "YouTubeReference",
        "DirectRecording",
    ]
    assert [item.value for item in StemRole] == [
        "FullMix",
        "Guitar",
        "GuitarLead",
        "GuitarRhythm",
        "Bass",
        "Drums",
        "Vocals",
        "Other",
        "BackingNoGuitar",
    ]
    assert [item.value for item in SectionKind] == [
        "Intro",
        "Verse",
        "PreChorus",
        "Chorus",
        "Solo",
        "Bridge",
        "Outro",
        "Custom",
    ]
    assert [item.value for item in Articulation] == [
        "Bend",
        "Vibrato",
        "HammerOn",
        "PullOff",
        "Slide",
        "Tap",
        "Harmonic",
        "PalmMute",
        "DeadNote",
        "TremoloPicking",
        "WhammyBar",
    ]
    assert [item.value for item in ReviewStatus] == ["AutoEstimated", "NeedsReview", "UserConfirmed"]
    assert [item.value for item in HypothesisTargetType] == [
        "MusicalEvent",
        "Fingering",
        "Tuning",
        "Capo",
        "BeatGrid",
        "TrackAssignment",
    ]
    assert [item.value for item in TabGenerationMode] == [
        "OriginalReproduction",
        "OptimizedFingering",
        "Simplified",
    ]
    assert [item.value for item in ConstraintType] == [
        "LockTuning",
        "LockCapo",
        "LockBeatGrid",
        "LockPitch",
        "LockFingering",
        "LockArticulation",
        "ExcludeRegion",
    ]
    assert [item.value for item in JobStatus] == ["Queued", "Running", "Completed", "Failed", "Cancelled"]
    assert [item.value for item in AnalysisStage] == [
        "Ingest",
        "StemSeparation",
        "RhythmAndStructure",
        "NoteTranscription",
        "FingeringOptimization",
        "Completed",
    ]
    job = AnalysisJob(
        job_id="job-1",
        project_id="proj-1",
        status=JobStatus.RUNNING,
        current_stage=AnalysisStage.NOTE_TRANSCRIPTION,
        progress=0.5,
        stage_results={"NoteTranscription": StageResult(status=JobStatus.RUNNING, duration_ms=None, engine_name=None)},
    )
    assert job.model_dump(by_alias=True)["currentStage"] == "NoteTranscription"


def test_video_meta_round_trip() -> None:
    project = _project()
    project.media_asset.has_video_track = True
    project.media_asset.video_meta = VideoMeta(width=1920, height=1080, fps=29.97)
    restored = Project.model_validate_json(project.model_dump_json(by_alias=True))
    assert restored.media_asset.video_meta is not None
    assert restored.media_asset.video_meta.width == 1920
