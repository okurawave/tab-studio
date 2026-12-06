from __future__ import annotations

from app.domain.models import InstrumentKind, InstrumentProfile

GUITAR_TUNINGS: dict[int, list[int]] = {
    6: [40, 45, 50, 55, 59, 64],
    7: [35, 40, 45, 50, 55, 59, 64],
    8: [30, 35, 40, 45, 50, 55, 59, 64],
}

BASS_TUNINGS: dict[int, list[int]] = {
    4: [28, 33, 38, 43],
    5: [23, 28, 33, 38, 43],
    6: [23, 28, 33, 38, 43, 47],
}


def _fourths(lowest: int, count: int) -> list[int]:
    return [lowest + 5 * index for index in range(count)]


def default_profile(kind: InstrumentKind, string_count: int | None = None) -> InstrumentProfile:
    """Build a standard guitar or bass profile. Tuning runs low string to high string."""
    if kind == InstrumentKind.BASS:
        count = string_count or 4
        tuning = BASS_TUNINGS.get(count) or _fourths(28, count)
        return InstrumentProfile(
            instrument_kind=kind,
            string_count=count,
            fret_count=22,
            tuning_pitches=tuning,
            capo_fret=0,
            preferred_position_range=(0, 12),
            open_string_preference=0.35,
        )
    count = string_count or 6
    tuning = GUITAR_TUNINGS.get(count) or _fourths(40, count)
    return InstrumentProfile(
        instrument_kind=InstrumentKind.GUITAR,
        string_count=count,
        fret_count=22,
        tuning_pitches=tuning,
        capo_fret=0,
        preferred_position_range=(0, 12),
        open_string_preference=0.45,
    )


def open_midi_for_string(profile: InstrumentProfile, string_index: int) -> int:
    """String 1 is the highest pitch; tuning_pitches are stored low to high."""
    return int(profile.tuning_pitches[profile.string_count - string_index])
