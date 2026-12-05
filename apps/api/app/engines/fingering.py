from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.domain.ids import new_id
from app.domain.models import (
    ConstraintScope,
    ConstraintType,
    FingeringAssignment,
    FingeringLayer,
    FingeringSource,
    HypothesisCandidate,
    HypothesisSource,
    HypothesisTargetType,
    InstrumentProfile,
    MusicalEvent,
    ReviewStatus,
    TabGenerationMode,
    Track,
    TranscriptionHypothesis,
    UserConstraint,
)
from app.domain.profiles import open_midi_for_string

SIMULTANEOUS_MS = 40.0
BEAM = 36

_MODE_WEIGHTS: dict[TabGenerationMode, dict[str, float]] = {
    TabGenerationMode.ORIGINAL_REPRODUCTION: {
        "move": 1.15,
        "string": 0.22,
        "stretch": 1.25,
        "open": 0.85,
        "high_fret": 0.12,
        "position": 0.45,
    },
    TabGenerationMode.OPTIMIZED_FINGERING: {
        "move": 1.7,
        "string": 0.28,
        "stretch": 1.5,
        "open": 0.35,
        "high_fret": 0.08,
        "position": 0.7,
    },
    TabGenerationMode.SIMPLIFIED: {
        "move": 0.7,
        "string": 0.12,
        "stretch": 0.45,
        "open": 1.45,
        "high_fret": 0.38,
        "position": 0.25,
    },
}


@dataclass(frozen=True)
class Placement:
    event_id: str
    string_index: int
    fret: int


def recompute_track(
    track: Track,
    mode: TabGenerationMode,
    constraints: list[UserConstraint],
    profile: InstrumentProfile | None = None,
) -> tuple[FingeringLayer, list[TranscriptionHypothesis]]:
    """Viterbi fingering for one generation mode. UserConfirmed assignments are preserved."""
    active_profile = profile or track.instrument_profile
    active_profile = _apply_profile_locks(active_profile, constraints, track.track_id)
    existing = track.fingering_layers.get(mode)
    weights = _MODE_WEIGHTS[mode]
    playable_events = _events_for_mode(track.events, mode, constraints, track.track_id)
    locks = _locks(track, constraints, existing, playable_events)
    frames = _frames(playable_events)
    states = [_enumerate(frame, active_profile, locks, weights) for frame in frames]
    path = _viterbi(states, active_profile, weights)
    assignments: dict[str, FingeringAssignment] = {}
    chosen: dict[str, Placement] = {}
    for combo in path:
        fingers = _fingers(combo, active_profile.capo_fret)
        for placement in combo:
            chosen[placement.event_id] = placement
            preserved = _preserved_assignment(existing, placement.event_id, locks)
            if preserved is not None and _is_hard_lock(track, placement.event_id, locks):
                assignments[placement.event_id] = preserved
                continue
            assignments[placement.event_id] = FingeringAssignment(
                event_id=placement.event_id,
                string_index=placement.string_index,
                fret=placement.fret,
                finger=fingers.get(placement.event_id),
                source=_source_for(track, placement.event_id, preserved),
                confidence=_assignment_confidence(placement, combo, active_profile, weights),
            )
    layer = FingeringLayer(
        layer_id=existing.layer_id if existing is not None else new_id(),
        track_id=track.track_id,
        mode=mode,
        assignments=assignments,
    )
    hypotheses = _fingering_hypotheses(playable_events, chosen, active_profile, weights, path)
    return layer, hypotheses


def apply_all_modes(track: Track, constraints: list[UserConstraint], profile: InstrumentProfile | None = None) -> list[TranscriptionHypothesis]:
    hypotheses: list[TranscriptionHypothesis] = []
    event_ids = {event.event_id for event in track.events}
    for mode in TabGenerationMode:
        layer, mode_hypotheses = recompute_track(track, mode, constraints, profile)
        track.fingering_layers[mode] = layer
        hypotheses.extend(mode_hypotheses)
    if profile is not None:
        track.instrument_profile = _apply_profile_locks(profile, constraints, track.track_id)
    return [item for item in hypotheses if item.target_id in event_ids]


def _events_for_mode(
    events: list[MusicalEvent],
    mode: TabGenerationMode,
    constraints: list[UserConstraint],
    track_id: str,
) -> list[MusicalEvent]:
    ordered = sorted(events, key=lambda event: (event.onset_ms, event.event_id))
    visible: list[MusicalEvent] = []
    for event in ordered:
        if _excluded(event, constraints, track_id):
            continue
        if mode == TabGenerationMode.SIMPLIFIED and _is_ornament(event, ordered):
            continue
        visible.append(event)
    return visible


def _is_ornament(event: MusicalEvent, events: list[MusicalEvent]) -> bool:
    if event.review_status == ReviewStatus.USER_CONFIRMED:
        return False
    if event.duration_ms >= 90:
        return False
    for other in events:
        if other.event_id == event.event_id or other.duration_ms < event.duration_ms:
            continue
        if abs(other.onset_ms - event.onset_ms) <= 80:
            return True
    return False


def _excluded(event: MusicalEvent, constraints: list[UserConstraint], track_id: str) -> bool:
    for constraint in constraints:
        if not constraint.is_active or constraint.constraint_type != ConstraintType.EXCLUDE_REGION:
            continue
        if constraint.scope == ConstraintScope.GLOBAL_TRACK and constraint.target_id not in {None, track_id}:
            continue
        if constraint.scope == ConstraintScope.SINGLE_EVENT:
            if constraint.target_id == event.event_id:
                return True
            continue
        if constraint.start_ms is None or constraint.end_ms is None:
            if constraint.scope == ConstraintScope.GLOBAL_TRACK:
                return True
            continue
        if constraint.start_ms <= event.onset_ms <= constraint.end_ms:
            return True
    return False


def _locks(
    track: Track,
    constraints: list[UserConstraint],
    existing: FingeringLayer | None,
    events: list[MusicalEvent],
) -> dict[str, Placement]:
    locks: dict[str, Placement] = {}
    by_id = {event.event_id: event for event in track.events}
    if existing is not None:
        for event in events:
            if event.review_status != ReviewStatus.USER_CONFIRMED:
                continue
            assignment = existing.assignments.get(event.event_id)
            if assignment is not None:
                locks[event.event_id] = Placement(event.event_id, assignment.string_index, assignment.fret)
    for constraint in constraints:
        if not constraint.is_active or constraint.constraint_type != ConstraintType.LOCK_FINGERING:
            continue
        if constraint.scope == ConstraintScope.SINGLE_EVENT and constraint.target_id in by_id:
            if constraint.target_id in locks:
                continue
            placement = _payload_placement(constraint.target_id, constraint.payload)
            if placement is None and existing is not None and constraint.target_id in existing.assignments:
                assignment = existing.assignments[constraint.target_id]
                placement = Placement(constraint.target_id, assignment.string_index, assignment.fret)
            if placement is not None:
                locks[constraint.target_id] = placement
            continue
        targets = _constraint_targets(constraint, events, track.track_id)
        if existing is None:
            continue
        for event_id in targets:
            if event_id in locks or event_id not in existing.assignments:
                continue
            assignment = existing.assignments[event_id]
            locks[event_id] = Placement(event_id, assignment.string_index, assignment.fret)
    return locks


def _constraint_targets(constraint: UserConstraint, events: list[MusicalEvent], track_id: str) -> list[str]:
    if constraint.scope == ConstraintScope.SINGLE_EVENT and constraint.target_id:
        return [constraint.target_id]
    if constraint.scope == ConstraintScope.GLOBAL_TRACK and constraint.target_id not in {None, track_id}:
        return []
    if constraint.scope == ConstraintScope.TIME_RANGE and constraint.start_ms is not None and constraint.end_ms is not None:
        return [event.event_id for event in events if constraint.start_ms <= event.onset_ms <= constraint.end_ms]
    if constraint.scope == ConstraintScope.GLOBAL_TRACK:
        return [event.event_id for event in events]
    return []


def _payload_placement(event_id: str, payload: dict) -> Placement | None:
    if "stringIndex" not in payload or "fret" not in payload:
        return None
    return Placement(event_id, int(payload["stringIndex"]), int(payload["fret"]))


def _apply_profile_locks(profile: InstrumentProfile, constraints: list[UserConstraint], track_id: str) -> InstrumentProfile:
    updated = profile.model_copy(deep=True)
    for constraint in constraints:
        if not constraint.is_active:
            continue
        if constraint.scope == ConstraintScope.GLOBAL_TRACK and constraint.target_id not in {None, track_id}:
            continue
        if constraint.constraint_type == ConstraintType.LOCK_CAPO and "capoFret" in constraint.payload:
            updated.capo_fret = int(constraint.payload["capoFret"])
        if constraint.constraint_type == ConstraintType.LOCK_TUNING and constraint.payload.get("tuningPitches"):
            tuning = [int(pitch) for pitch in constraint.payload["tuningPitches"]]
            updated.tuning_pitches = tuning
            updated.string_count = len(tuning)
    return updated


def _frames(events: list[MusicalEvent]) -> list[list[MusicalEvent]]:
    frames: list[list[MusicalEvent]] = []
    for event in events:
        if not frames or event.onset_ms - frames[-1][0].onset_ms > SIMULTANEOUS_MS:
            frames.append([event])
        else:
            frames[-1].append(event)
    return frames


def _enumerate(
    frame: list[MusicalEvent],
    profile: InstrumentProfile,
    locks: dict[str, Placement],
    weights: dict[str, float],
) -> list[tuple[Placement, ...]]:
    options: list[list[Placement]] = []
    for event in frame:
        forced = locks.get(event.event_id)
        if forced is not None:
            options.append([forced])
            continue
        candidates = _candidates(event, profile)
        if not candidates:
            fallback = _nearest(event, profile)
            candidates = [fallback] if fallback is not None else []
        options.append(candidates)
    combos: list[list[Placement]] = [[]]
    for choices in options:
        expanded: list[list[Placement]] = []
        for partial in combos:
            used = {item.string_index for item in partial}
            for placement in choices:
                if placement.string_index in used:
                    continue
                expanded.append([*partial, placement])
        if not expanded:
            continue
        combos = expanded
        if len(combos) > 240:
            combos.sort(key=lambda combo: sum(_local_cost(item, profile, weights) for item in combo))
            combos = combos[:240]
    if not combos or combos == [[]]:
        greedy = _greedy(frame, profile, locks)
        return [tuple(greedy)] if greedy else []
    unique: list[tuple[Placement, ...]] = []
    seen: set[tuple[tuple[str, int, int], ...]] = set()
    for combo in combos:
        if len(combo) != len(frame):
            continue
        key = tuple(sorted((item.event_id, item.string_index, item.fret) for item in combo))
        if key in seen:
            continue
        seen.add(key)
        unique.append(tuple(combo))
    if not unique:
        greedy = _greedy(frame, profile, locks)
        return [tuple(greedy)] if greedy else []
    unique.sort(key=lambda combo: _combo_cost(combo, profile, weights))
    return unique[:BEAM]


def _candidates(event: MusicalEvent, profile: InstrumentProfile) -> list[Placement]:
    if event.pitch_midi is None:
        middle = max(1, (profile.string_count + 1) // 2)
        return [Placement(event.event_id, middle, profile.capo_fret)]
    found: list[Placement] = []
    string_count = min(profile.string_count, len(profile.tuning_pitches))
    for string_index in range(1, string_count + 1):
        open_midi = open_midi_for_string(profile, string_index)
        fret = int(event.pitch_midi) - open_midi
        if profile.capo_fret > 0:
            if profile.capo_fret <= fret <= profile.fret_count:
                found.append(Placement(event.event_id, string_index, fret))
        elif 0 <= fret <= profile.fret_count:
            found.append(Placement(event.event_id, string_index, fret))
    return found


def _nearest(event: MusicalEvent, profile: InstrumentProfile) -> Placement | None:
    if event.pitch_midi is None:
        return Placement(event.event_id, 1, profile.capo_fret)
    best: Placement | None = None
    best_distance = 10**6
    for string_index in range(1, profile.string_count + 1):
        open_midi = open_midi_for_string(profile, string_index)
        raw = int(event.pitch_midi) - open_midi
        fret = int(np.clip(raw, profile.capo_fret, profile.fret_count))
        distance = abs(raw - fret)
        if distance < best_distance:
            best_distance = distance
            best = Placement(event.event_id, string_index, fret)
    return best


def _greedy(frame: list[MusicalEvent], profile: InstrumentProfile, locks: dict[str, Placement]) -> list[Placement]:
    used: set[int] = set()
    chosen: list[Placement] = []
    ordered = sorted(frame, key=lambda event: event.event_id)
    for event in ordered:
        forced = locks.get(event.event_id)
        if forced is not None:
            chosen.append(forced)
            used.add(forced.string_index)
            continue
        options = [item for item in _candidates(event, profile) if item.string_index not in used]
        if not options:
            fallback = _nearest(event, profile)
            if fallback is None:
                continue
            if fallback.string_index in used:
                free = [index for index in range(1, profile.string_count + 1) if index not in used]
                if not free:
                    continue
                fallback = Placement(event.event_id, free[0], fallback.fret)
            options = [fallback]
        options.sort(key=lambda item: (item.fret, item.string_index))
        pick = options[0]
        chosen.append(pick)
        used.add(pick.string_index)
    return chosen


def _viterbi(
    states: list[list[tuple[Placement, ...]]],
    profile: InstrumentProfile,
    weights: dict[str, float],
) -> list[tuple[Placement, ...]]:
    if not states or any(not frame for frame in states):
        return [combo[0] for combo in states if combo]
    costs: list[list[float]] = []
    pointers: list[list[int]] = []
    for index, frame in enumerate(states):
        frame_costs: list[float] = []
        frame_pointers: list[int] = []
        for combo in frame:
            local = _combo_cost(combo, profile, weights)
            if index == 0:
                frame_costs.append(local)
                frame_pointers.append(-1)
                continue
            best_cost = None
            best_index = 0
            for previous_index, previous in enumerate(states[index - 1]):
                total = costs[index - 1][previous_index] + _transition(previous, combo, weights) + local
                if best_cost is None or total < best_cost:
                    best_cost = total
                    best_index = previous_index
            frame_costs.append(float(best_cost if best_cost is not None else local))
            frame_pointers.append(best_index)
        costs.append(frame_costs)
        pointers.append(frame_pointers)
    cursor = int(np.argmin(costs[-1]))
    chosen: list[tuple[Placement, ...]] = []
    for index in range(len(states) - 1, -1, -1):
        chosen.append(states[index][cursor])
        cursor = pointers[index][cursor]
        if cursor < 0:
            break
    chosen.reverse()
    return chosen


def _combo_cost(combo: tuple[Placement, ...] | list[Placement], profile: InstrumentProfile, weights: dict[str, float]) -> float:
    cost = sum(_local_cost(item, profile, weights) for item in combo)
    pressed = [item.fret for item in combo if item.fret > profile.capo_fret]
    if len(pressed) >= 2:
        span = max(pressed) - min(pressed)
        if span > 3:
            cost += weights["stretch"] * (span - 3) ** 2
    return cost


def _local_cost(placement: Placement, profile: InstrumentProfile, weights: dict[str, float]) -> float:
    relative = placement.fret - profile.capo_fret
    cost = weights["high_fret"] * max(0, relative)
    if profile.preferred_position_range is not None:
        low, high = profile.preferred_position_range
        if placement.fret < low:
            cost += weights["position"] * (low - placement.fret)
        elif placement.fret > high:
            cost += weights["position"] * (placement.fret - high)
    is_open = placement.fret == 0 or (profile.capo_fret > 0 and placement.fret == profile.capo_fret)
    if is_open:
        cost -= weights["open"] * profile.open_string_preference
    return cost


def _transition(previous: tuple[Placement, ...], current: tuple[Placement, ...], weights: dict[str, float]) -> float:
    previous_pos = _hand_position(previous)
    current_pos = _hand_position(current)
    if previous_pos is None or current_pos is None:
        move = 0.25 if previous_pos != current_pos else 0.0
    else:
        move = abs(previous_pos - current_pos)
    previous_string = float(np.mean([item.string_index for item in previous])) if previous else 0.0
    current_string = float(np.mean([item.string_index for item in current])) if current else 0.0
    return weights["move"] * move + weights["string"] * abs(previous_string - current_string)


def _hand_position(combo: tuple[Placement, ...] | list[Placement]) -> float | None:
    frets = [item.fret for item in combo if item.fret > 0]
    if not frets:
        return None
    return float(min(frets))


def _fingers(combo: tuple[Placement, ...] | list[Placement], capo: int) -> dict[str, int | None]:
    result = {item.event_id: None for item in combo}
    pressed = [item for item in combo if item.fret > capo]
    if not pressed:
        return result
    distinct = sorted({item.fret for item in pressed})
    finger_for_fret = {fret: min(4, index + 1) for index, fret in enumerate(distinct)}
    for item in pressed:
        result[item.event_id] = finger_for_fret[item.fret]
    return result


def _preserved_assignment(
    existing: FingeringLayer | None,
    event_id: str,
    locks: dict[str, Placement],
) -> FingeringAssignment | None:
    if existing is None or event_id not in locks:
        return None
    return existing.assignments.get(event_id)


def _is_hard_lock(track: Track, event_id: str, locks: dict[str, Placement]) -> bool:
    if event_id not in locks:
        return False
    for event in track.events:
        if event.event_id == event_id:
            return event.review_status == ReviewStatus.USER_CONFIRMED
    return False


def _source_for(track: Track, event_id: str, preserved: FingeringAssignment | None) -> FingeringSource:
    for event in track.events:
        if event.event_id == event_id and event.review_status == ReviewStatus.USER_CONFIRMED:
            if preserved is not None:
                return preserved.source
            return FingeringSource.USER_CONFIRMED
    return FingeringSource.AUTO_ESTIMATED


def _assignment_confidence(
    placement: Placement,
    combo: tuple[Placement, ...],
    profile: InstrumentProfile,
    weights: dict[str, float],
) -> float:
    local = _local_cost(placement, profile, weights)
    base = 0.78 - max(0.0, local) * 0.08
    if len(combo) > 1:
        base -= 0.04 * (len(combo) - 1)
    return float(np.clip(base, 0.2, 0.97))


def _fingering_hypotheses(
    events: list[MusicalEvent],
    chosen: dict[str, Placement],
    profile: InstrumentProfile,
    weights: dict[str, float],
    path: list[tuple[Placement, ...]],
) -> list[TranscriptionHypothesis]:
    del path
    hypotheses: list[TranscriptionHypothesis] = []
    by_id = {event.event_id: event for event in events}
    for event_id, placement in chosen.items():
        event = by_id.get(event_id)
        if event is None:
            continue
        options = _candidates(event, profile) or [placement]
        options.sort(key=lambda item: _local_cost(item, profile, weights))
        selected = None
        candidates: list[HypothesisCandidate] = []
        seen: set[tuple[int, int]] = set()
        ordered = [placement, *options]
        for option in ordered:
            key = (option.string_index, option.fret)
            if key in seen:
                continue
            seen.add(key)
            cost = _local_cost(option, profile, weights)
            chosen_cost = _local_cost(placement, profile, weights)
            confidence = 0.86 if option == placement else max(0.08, 0.7 - abs(cost - chosen_cost))
            candidate_id = new_id()
            if option.string_index == placement.string_index and option.fret == placement.fret and selected is None:
                selected = candidate_id
            candidates.append(
                HypothesisCandidate(
                    candidate_id=candidate_id,
                    label=f"string {option.string_index} fret {option.fret}",
                    payload={"stringIndex": option.string_index, "fret": option.fret},
                    confidence=float(np.clip(confidence, 0.05, 0.98)),
                    source=HypothesisSource.AUDIO,
                )
            )
            if len(candidates) >= 4:
                break
        hypotheses.append(
            TranscriptionHypothesis(
                hypothesis_id=new_id(),
                target_type=HypothesisTargetType.FINGERING,
                target_id=event_id,
                selected_candidate_id=selected,
                candidates=candidates,
            )
        )
    return hypotheses
