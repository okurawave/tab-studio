from __future__ import annotations

from app.domain.ids import new_id
from app.domain.models import (
    AudioStem,
    InstrumentKind,
    MediaAsset,
    PracticeState,
    Project,
    SourceType,
    StemMixChannel,
    StemRole,
    Track,
    VideoMeta,
    utcnow,
)
from app.domain.profiles import default_profile
from app.engines.stems import STEM_LABELS


def make_project(
    *,
    title: str,
    artist: str,
    source_type: SourceType,
    source_uri_or_path: str,
    original_filename: str,
    duration_ms: float,
    sample_rate: int,
    has_video_track: bool = False,
    video_meta: VideoMeta | None = None,
    instrument_kind: InstrumentKind = InstrumentKind.GUITAR,
    string_count: int | None = None,
) -> Project:
    now = utcnow()
    asset_id = new_id()
    full_mix = AudioStem(
        stem_id=new_id(),
        asset_id=asset_id,
        role=StemRole.FULL_MIX,
        label=STEM_LABELS[StemRole.FULL_MIX],
        time_offset_ms=0.0,
        ready=True,
    )
    profile = default_profile(instrument_kind, string_count)
    track_name = "Bass" if instrument_kind == InstrumentKind.BASS else "Guitar"
    track = Track(
        track_id=new_id(),
        name=track_name,
        linked_stem_id=full_mix.stem_id,
        instrument_profile=profile,
    )
    return Project(
        project_id=new_id(),
        title=title or "Untitled",
        artist=artist or "",
        created_at=now,
        updated_at=now,
        training_data_consent=False,
        media_asset=MediaAsset(
            asset_id=asset_id,
            source_type=source_type,
            source_uri_or_path=source_uri_or_path,
            original_filename=original_filename,
            duration_ms=duration_ms,
            sample_rate=sample_rate,
            has_video_track=has_video_track,
            video_meta=video_meta,
        ),
        stems=[full_mix],
        tracks=[track],
        practice_state=PracticeState(stem_mix={full_mix.stem_id: StemMixChannel()}),
    )
