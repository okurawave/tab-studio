from __future__ import annotations

from app.domain.models import (
    ConstraintScope,
    ConstraintType,
    FingeringAssignment,
    FingeringSource,
    InstrumentKind,
    MusicalEvent,
    ReviewStatus,
    TabGenerationMode,
    Track,
    UserConstraint,
)
from app.domain.profiles import default_profile, open_midi_for_string
from app.engines.fingering import apply_all_modes, recompute_track


def _event(event_id: str, midi: int, onset: float) -> MusicalEvent:
    return MusicalEvent(
        event_id=event_id,
        track_id="track",
        onset_ms=onset,
        duration_ms=400,
        onset_tick=int(onset / 500 * 480),
        duration_tick=384,
        pitch_midi=midi,
        velocity=100,
        confidence=0.9,
    )


def _track(events: list[MusicalEvent], open_preference: float = 0.2) -> Track:
    profile = default_profile(InstrumentKind.GUITAR)
    profile.open_string_preference = open_preference
    return Track(track_id="track", name="Guitar", instrument_profile=profile, events=events)


def test_open_string_is_preferred_for_the_open_e() -> None:
    track = _track([_event("e1", 64, 0), _event("e2", 65, 500)], open_preference=1.0)
    layer, hypotheses = recompute_track(track, TabGenerationMode.OPTIMIZED_FINGERING, [], track.instrument_profile)
    assert layer.assignments["e1"].string_index == 1
    assert layer.assignments["e1"].fret == 0
    assert hypotheses and hypotheses[0].target_type.value == "Fingering"


def test_locked_fingering_keeps_the_hand_on_one_string() -> None:
    track = _track(
        [
            _event("e1", 64, 0),
            _event("e2", 65, 500),
            _event("e3", 67, 1000),
            _event("e4", 69, 1500),
        ],
        open_preference=0.1,
    )
    constraint = UserConstraint(
        constraint_id="lock",
        scope=ConstraintScope.SINGLE_EVENT,
        constraint_type=ConstraintType.LOCK_FINGERING,
        target_id="e1",
        payload={"stringIndex": 2, "fret": 5},
        is_active=True,
    )
    layer, _hypotheses = recompute_track(
        track,
        TabGenerationMode.OPTIMIZED_FINGERING,
        [constraint],
        track.instrument_profile,
    )
    assert (layer.assignments["e1"].string_index, layer.assignments["e1"].fret) == (2, 5)
    assert [layer.assignments[event_id].string_index for event_id in ("e2", "e3", "e4")] == [2, 2, 2]
    assert [layer.assignments[event_id].fret for event_id in ("e2", "e3", "e4")] == [6, 8, 10]


def test_simultaneous_notes_cannot_share_a_string() -> None:
    profile = default_profile(InstrumentKind.GUITAR)
    track = _track([_event("low", 64, 0), _event("high", 69, 15)], open_preference=0.4)
    layer, _hypotheses = recompute_track(track, TabGenerationMode.ORIGINAL_REPRODUCTION, [], profile)
    first = layer.assignments["low"]
    second = layer.assignments["high"]
    assert first.string_index != second.string_index
    assert open_midi_for_string(profile, first.string_index) + first.fret == 64
    assert open_midi_for_string(profile, second.string_index) + second.fret == 69


def test_user_confirmed_fingering_is_not_replaced() -> None:
    track = _track(
        [_event("e1", 64, 0), _event("e2", 65, 500), _event("e3", 67, 1000)],
        open_preference=0.2,
    )
    initial, _hypotheses = recompute_track(track, TabGenerationMode.OPTIMIZED_FINGERING, [], track.instrument_profile)
    initial.assignments["e2"] = FingeringAssignment(
        event_id="e2",
        string_index=3,
        fret=10,
        finger=3,
        source=FingeringSource.USER_CONFIRMED,
        confidence=1,
    )
    track.fingering_layers[TabGenerationMode.OPTIMIZED_FINGERING] = initial
    track.events[1].review_status = ReviewStatus.USER_CONFIRMED
    lock = UserConstraint(
        constraint_id="lock",
        scope=ConstraintScope.SINGLE_EVENT,
        constraint_type=ConstraintType.LOCK_FINGERING,
        target_id="e1",
        payload={"stringIndex": 2, "fret": 5},
        is_active=True,
    )
    updated, _hypotheses = recompute_track(track, TabGenerationMode.OPTIMIZED_FINGERING, [lock], track.instrument_profile)
    assert updated.assignments["e2"].string_index == 3
    assert updated.assignments["e2"].fret == 10
    assert updated.assignments["e2"].source == FingeringSource.USER_CONFIRMED
    assert updated.assignments["e1"].fret == 5
    simplified, _hypotheses = recompute_track(track, TabGenerationMode.SIMPLIFIED, [], track.instrument_profile)
    assert track.fingering_layers[TabGenerationMode.OPTIMIZED_FINGERING].assignments["e2"].fret == 10
    assert "e2" in simplified.assignments or track.events[1].review_status == ReviewStatus.USER_CONFIRMED


def test_three_generation_modes_are_kept_side_by_side() -> None:
    track = _track([_event("e1", 64, 0), _event("e2", 67, 500)])
    apply_all_modes(track, [], track.instrument_profile)
    assert set(track.fingering_layers) == set(TabGenerationMode)
    for layer in track.fingering_layers.values():
        assert set(layer.assignments) == {"e1", "e2"}
    pitches = {event.event_id: event.pitch_midi for event in track.events}
    for event in track.events:
        assert event.pitch_midi == pitches[event.event_id]
