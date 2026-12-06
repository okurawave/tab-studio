"""Parsers for raw API projects, Standard MIDI Files (.mid), and Guitar Pro 5 (.gp5)."""

from __future__ import annotations

import io
import struct
from collections import defaultdict, deque
from importlib.metadata import PackageNotFoundError, version as pkg_version
from typing import Any

from benchmarks.schema import ChordAnnotation, PredictedNote, PredictedTrack

try:
    import guitarpro
except ImportError:  # pragma: no cover - optional dependency
    guitarpro = None


def pyguitarpro_available() -> bool:
    return guitarpro is not None


def pyguitarpro_version() -> str | None:
    if guitarpro is None:
        return None
    direct = getattr(guitarpro, "__version__", None)
    if direct:
        return str(direct)
    try:
        return pkg_version("pyguitarpro")
    except PackageNotFoundError:
        return "installed"


def parse_raw_project(
    project_json: dict[str, Any],
    *,
    instrument_kind: str = "Guitar",
    generation_mode: str | None = None,
) -> PredictedTrack:
    """Extract normalized notes, fingering, tempo, beats, and chords from API project JSON."""
    tracks = project_json.get("tracks") or []
    target_track = _select_raw_track(tracks, instrument_kind)

    sync = project_json.get("timelineSync") or {}
    tempo_map = sync.get("tempoMap") or []
    bpm = float(tempo_map[0]["bpm"]) if tempo_map else None
    time_origin_ms = float(tempo_map[0].get("realTimeMs", 0.0)) if tempo_map else 0.0
    beats_ms = [float(b["realTimeMs"]) for b in (sync.get("beatMarkers") or [])]
    chords = [
        ChordAnnotation(
            symbol=str(c["symbol"]),
            start_ms=float(c["startMs"]),
            end_ms=float(c["endMs"]),
        )
        for c in (sync.get("chords") or [])
    ]

    if target_track is None:
        return PredictedTrack(
            layer="raw_transcription",
            track_name="",
            instrument_kind=instrument_kind,
            bpm=bpm,
            beats_ms=beats_ms,
            notes=[],
            chords=chords,
            has_fingering=False,
            fingering_unavailable_reason="No track found in project response.",
            time_origin_ms=time_origin_ms,
        )

    layers = target_track.get("fingeringLayers") or {}
    chosen_mode = generation_mode or target_track.get("activeGenerationMode")
    layer_data = layers.get(chosen_mode) if chosen_mode else None
    if layer_data is None:
        for fallback_mode in ("OriginalReproduction", "OptimizedFingering", "Simplified"):
            if fallback_mode in layers:
                chosen_mode = fallback_mode
                layer_data = layers[fallback_mode]
                break
    assignments = (layer_data or {}).get("assignments") or {}

    notes: list[PredictedNote] = []
    for event in target_track.get("events") or []:
        pitch = event.get("pitchMidi")
        if pitch is None:
            continue
        onset_ms = float(event["onsetMs"])
        duration_ms = max(0.0, float(event.get("durationMs", 0.0)))
        assignment = assignments.get(event.get("eventId"))
        string_idx = int(assignment["stringIndex"]) if assignment and assignment.get("stringIndex") is not None else None
        fret_val = int(assignment["fret"]) if assignment and assignment.get("fret") is not None else None
        notes.append(
            PredictedNote(
                onset_ms=onset_ms,
                offset_ms=onset_ms + duration_ms,
                midi=int(pitch),
                string=string_idx,
                fret=fret_val,
                velocity=int(event.get("velocity", 100)),
                confidence=float(event.get("confidence", 1.0)),
            )
        )
    notes.sort(key=lambda n: (n.onset_ms, n.midi))

    profile = target_track.get("instrumentProfile") or {}
    return PredictedTrack(
        layer="raw_transcription",
        track_name=str(target_track.get("name", "")),
        instrument_kind=str(profile.get("instrumentKind", instrument_kind)),
        bpm=bpm,
        beats_ms=beats_ms,
        notes=notes,
        chords=chords,
        has_fingering=bool(assignments) or not notes,
        time_origin_ms=time_origin_ms,
        metadata={
            "generation_mode": chosen_mode,
            "track_count": len(tracks),
            "event_count": len(notes),
        },
    )


def _select_raw_track(tracks: list[dict[str, Any]], instrument_kind: str) -> dict[str, Any] | None:
    if not tracks:
        return None
    target = instrument_kind.lower()
    for track in tracks:
        profile = track.get("instrumentProfile") or {}
        if str(profile.get("instrumentKind", "")).lower() == target:
            return track
    return tracks[0]


def parse_midi_bytes(
    midi_bytes: bytes,
    *,
    track_index: int = 0,
    time_origin_ms: float = 0.0,
    fallback_duration_ms: float | None = None,
) -> PredictedTrack:
    """Parse a Standard MIDI File (Format 0 or 1) into a normalized ``PredictedTrack``.

    Because Standard MIDI Files carry no guitar string/fret metadata, ``has_fingering``
    is ``False`` and every note has ``string=None, fret=None``.
    """
    if len(midi_bytes) < 14 or midi_bytes[:4] != b"MThd":
        raise ValueError("Invalid MIDI data: missing MThd header.")
    header_len, fmt, num_tracks, division = struct.unpack(">IHHH", midi_bytes[4:14])
    if division & 0x8000:
        raise ValueError("SMPTE MIDI time division is not supported.")
    ppq = int(division)
    cursor = 8 + header_len

    tempo_events: list[tuple[int, int]] = []  # (tick, us_per_quarter)
    time_sigs: list[tuple[int, int, int]] = []  # (tick, numerator, denominator)
    parsed_tracks: list[dict[str, Any]] = []

    for _ in range(num_tracks):
        if cursor + 8 > len(midi_bytes) or midi_bytes[cursor : cursor + 4] != b"MTrk":
            break
        chunk_len = struct.unpack(">I", midi_bytes[cursor + 4 : cursor + 8])[0]
        chunk_start = cursor + 8
        chunk_end = min(len(midi_bytes), chunk_start + chunk_len)
        track_info = _parse_midi_track_chunk(midi_bytes[chunk_start:chunk_end])
        tempo_events.extend(track_info["tempo_events"])
        time_sigs.extend(track_info["time_sigs"])
        parsed_tracks.append(track_info)
        cursor = chunk_end

    if not tempo_events:
        tempo_events = [(0, 500_000)]
    else:
        tempo_events.sort(key=lambda item: item[0])
        if tempo_events[0][0] > 0:
            tempo_events.insert(0, (0, 500_000))

    if not time_sigs:
        time_sigs = [(0, 4, 4)]
    else:
        time_sigs.sort(key=lambda item: item[0])

    first_us = tempo_events[0][1]
    bpm = 60_000_000.0 / float(first_us) if first_us > 0 else 120.0

    # Format 1 typically uses track 0 as a pure tempo/meta track.
    candidate_tracks = parsed_tracks
    if fmt == 1 and len(parsed_tracks) > 1 and not parsed_tracks[0]["raw_notes"]:
        candidate_tracks = parsed_tracks[1:]

    selected = candidate_tracks[min(track_index, len(candidate_tracks) - 1)] if candidate_tracks else None
    raw_notes = selected["raw_notes"] if selected is not None else []
    track_name = selected["name"] if selected is not None else ""

    notes: list[PredictedNote] = []
    for start_tick, end_tick, pitch, velocity in raw_notes:
        onset_ms = time_origin_ms + _midi_tick_to_ms(start_tick, ppq, tempo_events)
        offset_ms = time_origin_ms + _midi_tick_to_ms(max(start_tick + 1, end_tick), ppq, tempo_events)
        notes.append(
            PredictedNote(
                onset_ms=round(onset_ms, 4),
                offset_ms=round(offset_ms, 4),
                midi=int(pitch),
                string=None,
                fret=None,
                velocity=int(velocity),
                confidence=1.0,
            )
        )
    notes.sort(key=lambda n: (n.onset_ms, n.midi))

    span_ms = max(
        float(fallback_duration_ms or 0.0),
        max((n.offset_ms for n in notes), default=time_origin_ms),
    )
    beats_ms = _midi_beats_ms(ppq, tempo_events, time_sigs, time_origin_ms, span_ms)

    return PredictedTrack(
        layer="midi_export",
        track_name=track_name,
        instrument_kind="Guitar",
        bpm=round(bpm, 4),
        beats_ms=beats_ms,
        notes=notes,
        chords=[],
        has_fingering=False,
        fingering_unavailable_reason="Standard MIDI files do not store guitar string/fret assignments.",
        time_origin_ms=time_origin_ms,
        metadata={
            "midi_format": fmt,
            "ppq": ppq,
            "track_count": len(parsed_tracks),
            "note_track_count": len(candidate_tracks),
            "byte_size": len(midi_bytes),
        },
    )


def _read_vlq(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    while offset < len(data):
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            break
    return value, offset


def _parse_midi_track_chunk(chunk: bytes) -> dict[str, Any]:
    offset = 0
    tick = 0
    running_status = 0
    name = ""
    tempo_events: list[tuple[int, int]] = []
    time_sigs: list[tuple[int, int, int]] = []
    active: dict[tuple[int, int], deque[tuple[int, int]]] = defaultdict(deque)
    raw_notes: list[tuple[int, int, int, int]] = []

    while offset < len(chunk):
        delta, offset = _read_vlq(chunk, offset)
        tick += delta
        if offset >= len(chunk):
            break
        status = chunk[offset]
        if status < 0x80:
            if running_status == 0:
                break
            status = running_status
        else:
            offset += 1
            if status < 0xF0:
                running_status = status

        if status == 0xFF:
            if offset >= len(chunk):
                break
            meta_type = chunk[offset]
            offset += 1
            length, offset = _read_vlq(chunk, offset)
            payload = chunk[offset : offset + length]
            offset += length
            if meta_type == 0x03 and not name:
                name = payload.decode("ascii", errors="replace")
            elif meta_type == 0x51 and len(payload) == 3:
                us_per_quarter = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                tempo_events.append((tick, us_per_quarter))
            elif meta_type == 0x58 and len(payload) >= 2:
                time_sigs.append((tick, int(payload[0]), 2 ** int(payload[1])))
            elif meta_type == 0x2F:
                break
            continue

        if status in (0xF0, 0xF7):
            length, offset = _read_vlq(chunk, offset)
            offset += length
            continue

        msg_type = status & 0xF0
        channel = status & 0x0F
        if msg_type in (0xC0, 0xD0):
            offset += 1
            continue

        if offset + 2 > len(chunk):
            break
        d1 = chunk[offset]
        d2 = chunk[offset + 1]
        offset += 2

        if msg_type == 0x90 and d2 > 0:
            active[(channel, d1)].append((tick, d2))
        elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
            queue = active.get((channel, d1))
            if queue:
                start_tick, velocity = queue.popleft()
                raw_notes.append((start_tick, tick, d1, velocity))

    for (_ch, pitch), queue in active.items():
        while queue:
            start_tick, velocity = queue.popleft()
            raw_notes.append((start_tick, max(start_tick + 1, tick), pitch, velocity))

    return {
        "name": name,
        "tempo_events": tempo_events,
        "time_sigs": time_sigs,
        "raw_notes": raw_notes,
        "end_tick": tick,
    }


def _midi_tick_to_ms(target_tick: int, ppq: int, tempo_events: list[tuple[int, int]]) -> float:
    if target_tick <= 0:
        return 0.0
    elapsed_ms = 0.0
    prev_tick = 0
    prev_us = tempo_events[0][1]
    for event_tick, event_us in tempo_events[1:]:
        if event_tick >= target_tick:
            break
        elapsed_ms += (event_tick - prev_tick) / float(ppq) * (prev_us / 1000.0)
        prev_tick = event_tick
        prev_us = event_us
    elapsed_ms += (target_tick - prev_tick) / float(ppq) * (prev_us / 1000.0)
    return elapsed_ms


def _midi_beats_ms(
    ppq: int,
    tempo_events: list[tuple[int, int]],
    time_sigs: list[tuple[int, int, int]],
    time_origin_ms: float,
    span_ms: float,
) -> list[float]:
    denom = time_sigs[0][2] if time_sigs else 4
    ticks_per_beat = max(1, int(round(ppq * 4 / max(denom, 1))))
    beats: list[float] = []
    tick = 0
    guard = 0
    while guard < 10_000:
        t_ms = time_origin_ms + _midi_tick_to_ms(tick, ppq, tempo_events)
        if t_ms > span_ms + 1e-3 and beats:
            break
        beats.append(round(t_ms, 4))
        tick += ticks_per_beat
        guard += 1
    return beats


def parse_gp5_bytes(
    gp5_bytes: bytes,
    *,
    track_index: int = 0,
    time_origin_ms: float = 0.0,
) -> tuple[PredictedTrack | None, str | None]:
    """Parse a Guitar Pro 5 (.gp5) binary via ``pyguitarpro``.

    Returns ``(predicted_track, unavailable_reason)``. When ``pyguitarpro`` is not
    installed, returns ``(None, reason)`` cleanly so callers can report status without crashing.
    """
    if guitarpro is None:
        return (
            None,
            "pyguitarpro is not installed; install pyguitarpro to evaluate GP5 exports.",
        )

    song = guitarpro.parse(io.BytesIO(gp5_bytes))
    bpm = float(song.tempo) if getattr(song, "tempo", None) else 120.0
    if not song.tracks:
        return (
            PredictedTrack(
                layer="gp5_export",
                track_name="",
                instrument_kind="Guitar",
                bpm=bpm,
                beats_ms=[],
                notes=[],
                has_fingering=True,
                time_origin_ms=time_origin_ms,
                metadata={"measure_count": len(song.measureHeaders), "track_count": 0, "byte_size": len(gp5_bytes)},
            ),
            None,
        )

    track = song.tracks[min(track_index, len(song.tracks) - 1)]
    open_midi_by_string: dict[int, int] = {int(s.number): int(s.value) for s in track.strings}
    ppq = 480.0
    beat_ms = 60_000.0 / max(bpm, 1e-6)

    # Mutable note records: [start_tick, end_tick, midi, string, fret, velocity]
    records: list[list[float | int]] = []
    active_by_string: dict[int, list[float | int]] = {}
    beats_ms: list[float] = []
    measure_start_tick = 0.0

    for measure in track.measures:
        ts = measure.header.timeSignature
        numerator = int(ts.numerator)
        denom_val = int(ts.denominator.value) if hasattr(ts.denominator, "value") else 4
        beat_ticks = ppq * 4.0 / max(denom_val, 1)
        measure_ticks = numerator * beat_ticks

        for beat_idx in range(numerator):
            b_tick = measure_start_tick + beat_idx * beat_ticks
            beats_ms.append(round(time_origin_ms + (b_tick / ppq) * beat_ms, 4))

        voice = measure.voices[0] if measure.voices else None
        if voice is not None:
            cursor_tick = measure_start_tick
            for beat in voice.beats:
                dur_ticks = _gp5_duration_ticks(beat.duration, ppq=ppq)
                is_rest = beat.status == guitarpro.BeatStatus.rest or not beat.notes
                if is_rest:
                    active_by_string.clear()
                else:
                    seen_strings: set[int] = set()
                    for note in beat.notes:
                        str_num = int(note.string)
                        seen_strings.add(str_num)
                        if note.type == guitarpro.NoteType.tie:
                            prev = active_by_string.get(str_num)
                            if prev is not None:
                                prev[1] = cursor_tick + dur_ticks
                            continue
                        if note.type == guitarpro.NoteType.dead:
                            active_by_string.pop(str_num, None)
                            continue
                        open_midi = open_midi_by_string.get(str_num)
                        if open_midi is None:
                            continue
                        fret_val = int(note.value)
                        midi_val = open_midi + fret_val
                        rec: list[float | int] = [
                            cursor_tick,
                            cursor_tick + dur_ticks,
                            midi_val,
                            str_num,
                            fret_val,
                            int(getattr(note, "velocity", 95)),
                        ]
                        records.append(rec)
                        active_by_string[str_num] = rec
                    for stale_str in list(active_by_string.keys()):
                        if stale_str not in seen_strings:
                            del active_by_string[stale_str]
                cursor_tick += dur_ticks

        measure_start_tick += measure_ticks

    notes: list[PredictedNote] = []
    for start_tick, end_tick, midi_val, str_num, fret_val, velocity in records:
        onset_ms = time_origin_ms + (float(start_tick) / ppq) * beat_ms
        offset_ms = time_origin_ms + (float(end_tick) / ppq) * beat_ms
        notes.append(
            PredictedNote(
                onset_ms=round(onset_ms, 4),
                offset_ms=round(offset_ms, 4),
                midi=int(midi_val),
                string=int(str_num),
                fret=int(fret_val),
                velocity=int(velocity),
                confidence=1.0,
            )
        )
    notes.sort(key=lambda n: (n.onset_ms, n.midi))

    return (
        PredictedTrack(
            layer="gp5_export",
            track_name=str(track.name or ""),
            instrument_kind="Guitar",
            bpm=round(bpm, 4),
            beats_ms=beats_ms,
            notes=notes,
            chords=[],
            has_fingering=True,
            time_origin_ms=time_origin_ms,
            metadata={
                "pyguitarpro_version": pyguitarpro_version(),
                "measure_count": len(track.measures),
                "track_count": len(song.tracks),
                "tuning": [int(s.value) for s in track.strings],
                "byte_size": len(gp5_bytes),
            },
        ),
        None,
    )


def _gp5_duration_ticks(duration: Any, *, ppq: float = 480.0) -> float:
    value = max(1, int(getattr(duration, "value", 4)))
    ticks = ppq * 4.0 / float(value)
    if getattr(duration, "isDotted", False):
        ticks *= 1.5
    tuplet = getattr(duration, "tuplet", None)
    if tuplet is not None:
        enters = int(getattr(tuplet, "enters", 1) or 1)
        times = int(getattr(tuplet, "times", 1) or 1)
        if enters > 0 and times > 0 and enters != times:
            ticks = ticks * float(times) / float(enters)
    return ticks
