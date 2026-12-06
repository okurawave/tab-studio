"""Guitar Pro 5.10 writer.

The binary layout follows the GP5.1 writer used by PyGuitarPro (version string
``FICHIER GUITAR PRO v5.10``): score info, lyrics, RSE master effect, page
setup, tempo, channels, directions, measure headers, tracks (tuning included),
then two voices of beats with string/fret notes.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

from app.domain.ids import new_id
from app.domain.models import InstrumentKind, Project, TabGenerationMode, Track
from app.domain.profiles import default_profile, open_midi_for_string

VERSION = "FICHIER GUITAR PRO v5.10"


@dataclass
class _Note:
    string: int
    fret: int
    velocity: int
    dead: bool = False
    tie: bool = False


@dataclass
class _Beat:
    duration_value: int
    dotted: bool
    rest: bool
    notes: list[_Note] = field(default_factory=list)


class _Writer:
    def __init__(self) -> None:
        self.buffer = bytearray()

    def byte(self, value: int) -> None:
        self.buffer += struct.pack("B", int(value) & 0xFF)

    def signed(self, value: int) -> None:
        self.buffer += struct.pack("b", int(value))

    def boolean(self, value: bool) -> None:
        self.byte(1 if value else 0)

    def short(self, value: int) -> None:
        self.buffer += struct.pack("<h", int(value))

    def int(self, value: int) -> None:
        self.buffer += struct.pack("<i", int(value))

    def placeholder(self, count: int) -> None:
        self.buffer += b"\x00" * count

    def bytestring(self, text: str, size: int | None = None) -> None:
        encoded = text.encode("latin-1", errors="replace")
        self.byte(len(encoded))
        self.buffer += encoded
        if size is not None:
            self.placeholder(max(0, size - len(encoded)))

    def int_byte_string(self, text: str) -> None:
        encoded = text.encode("latin-1", errors="replace")
        self.int(len(encoded) + 1)
        self.byte(len(encoded))
        self.buffer += encoded

    def int_string(self, text: str) -> None:
        encoded = text.encode("latin-1", errors="replace")
        self.int(len(encoded))
        self.buffer += encoded


def export_gp5(project: Project) -> bytes:
    tracks = list(project.tracks) or [_empty_track(project)]
    sync = project.timeline_sync
    bpm = int(round(sync.tempo_map[0].bpm)) if sync.tempo_map else 120
    numerator = sync.time_signature_map[0].numerator if sync.time_signature_map else 4
    denominator = sync.time_signature_map[0].denominator if sync.time_signature_map else 4
    measure_count = _measure_count(project, bpm, numerator, denominator)
    signatures = _signature_by_measure(project, measure_count, numerator, denominator)
    grids = [_measure_grid(project, track, measure_count, signatures) for track in tracks]

    writer = _Writer()
    writer.bytestring(VERSION, 30)
    for value in (
        project.title or "Untitled",
        "",
        project.artist or "",
        "",
        "",
        "",
        "",
        "Tab Studio",
        "",
    ):
        writer.int_byte_string(value)
    writer.int(0)

    writer.int(0)
    for _line in range(5):
        writer.int(1)
        writer.int_string("")

    writer.int(100)
    writer.int(0)
    writer.placeholder(11)

    writer.int(210)
    writer.int(297)
    writer.int(10)
    writer.int(10)
    writer.int(15)
    writer.int(10)
    writer.int(100)
    writer.byte(0xFF)
    writer.byte(0x01)
    for template in (
        "%title%",
        "%subtitle%",
        "%artist%",
        "%album%",
        "Words by %words%",
        "Music by %music%",
        "Words & Music by %WORDSMUSIC%",
        "Copyright %copyright%",
        "All Rights Reserved - International Copyright Secured",
        "Page %N%/%P%",
    ):
        writer.int_byte_string(template)

    writer.int_byte_string("Moderate")
    writer.int(max(1, bpm))
    writer.boolean(False)
    writer.signed(0)
    writer.int(0)

    channels = _channels_for(tracks)
    _write_channels(writer, channels)
    for _direction in range(19):
        writer.short(-1)
    writer.int(0)
    writer.int(measure_count)
    writer.int(len(tracks))

    previous: tuple[int, int] | None = None
    for index in range(measure_count):
        signature = signatures[index]
        if index > 0:
            writer.placeholder(1)
        flags = 0
        if previous is None or signature != previous:
            flags |= 0x01 | 0x02
        if previous is None:
            flags |= 0x40
        writer.byte(flags)
        if flags & 0x01:
            writer.signed(signature[0])
        if flags & 0x02:
            writer.signed(signature[1])
        if flags & 0x40:
            writer.signed(0)
            writer.signed(0)
        if flags & 0x03:
            for beam in (2, 2, 2, 2):
                writer.byte(beam)
        # PyGuitarPro writes this pad when bit 0x10 is clear: `(flags & 0x10) == 0`.
        if (flags & 0x10) == 0:
            writer.placeholder(1)
        writer.byte(0)
        previous = signature

    for number, track in enumerate(tracks, start=1):
        _write_track(writer, track, number, channels[number - 1])
    writer.placeholder(1)

    for measure_index in range(measure_count):
        for grid in grids:
            _write_measure(writer, grid[measure_index])
    return bytes(writer.buffer)


def _write_channels(writer: _Writer, channels: list[dict[str, int]]) -> None:
    by_slot: dict[int, dict[str, int]] = {}
    for channel in channels:
        by_slot[channel["channel"]] = channel
        by_slot[channel["effect"]] = channel
    for slot in range(64):
        info = by_slot.get(slot)
        percussion = slot % 16 == 9
        if info is None:
            instrument = 0 if percussion else 25
            volume, balance = 104, 64
        else:
            instrument = info["instrument"]
            volume, balance = info["volume"], info["balance"]
        if percussion and instrument == 0:
            writer.int(-1)
        else:
            writer.int(instrument)
        writer.signed(_channel_short(volume))
        writer.signed(_channel_short(balance))
        writer.signed(_channel_short(0))
        writer.signed(_channel_short(0))
        writer.signed(_channel_short(0))
        writer.signed(_channel_short(0))
        writer.placeholder(2)


def _channel_short(value: int) -> int:
    packed = max(-128, min(127, (int(value) >> 3) - 1))
    return packed + 1


def _write_track(writer: _Writer, track: Track, number: int, channel: dict[str, int]) -> None:
    if number == 1:
        writer.placeholder(1)
    flags = 0x08 | 0x80
    writer.byte(flags)
    writer.bytestring(track.name or f"Track {number}", 40)
    profile = track.instrument_profile
    string_count = min(7, profile.string_count, len(profile.tuning_pitches))
    writer.int(string_count)
    high_to_low = list(reversed(profile.tuning_pitches[:string_count]))
    for index in range(7):
        writer.int(high_to_low[index] if index < len(high_to_low) else 0)
    writer.int(1)
    writer.int(channel["channel"] + 1)
    writer.int(channel["effect"] + 1)
    writer.int(profile.fret_count)
    writer.int(profile.capo_fret)
    if profile.instrument_kind == InstrumentKind.BASS:
        writer.byte(40)
        writer.byte(90)
        writer.byte(160)
    else:
        writer.byte(200)
        writer.byte(60)
        writer.byte(40)
    writer.placeholder(1)
    writer.short(0x0043)
    writer.byte(0)
    writer.byte(0)
    writer.byte(0)
    writer.int(0)
    writer.int(0)
    writer.int(100)
    writer.placeholder(12)
    for _field in range(4):
        writer.int(-1)
    writer.placeholder(4)
    writer.int_byte_string("")
    writer.int_byte_string("")


def _write_measure(writer: _Writer, beats: list[_Beat]) -> None:
    writer.int(len(beats))
    for beat in beats:
        _write_beat(writer, beat)
    writer.int(0)
    writer.byte(0)


def _write_beat(writer: _Writer, beat: _Beat) -> None:
    flags = 0
    if beat.dotted:
        flags |= 0x01
    if beat.rest:
        flags |= 0x40
    writer.byte(flags)
    if flags & 0x40:
        writer.byte(2)
    writer.signed(beat.duration_value.bit_length() - 3)
    notes = [note for note in beat.notes if 1 <= note.string <= 7]
    string_flags = 0
    for note in notes:
        string_flags |= 1 << (7 - note.string)
    writer.byte(string_flags)
    for note in sorted(notes, key=lambda item: item.string):
        note_flags = 0x20 | 0x10
        writer.byte(note_flags)
        if note.tie:
            writer.byte(2)
        elif note.dead:
            writer.byte(3)
        else:
            writer.byte(1)
        writer.signed(_pack_velocity(note.velocity))
        writer.signed(0 if note.tie else note.fret)
        writer.byte(0)
    writer.short(0)


def _pack_velocity(velocity: int) -> int:
    return int(max(1, min(8, (int(velocity) + 1) / 16)))


def _channels_for(tracks: list[Track]) -> list[dict[str, int]]:
    channels: list[dict[str, int]] = []
    slot = 0
    for track in tracks:
        if slot % 16 == 9:
            slot += 1
        effect = slot + 1
        if effect % 16 == 9:
            effect += 1
        instrument = 33 if track.instrument_profile.instrument_kind == InstrumentKind.BASS else 25
        channels.append({"channel": slot, "effect": effect, "instrument": instrument, "volume": 104, "balance": 64})
        slot = effect + 1
    return channels


def _measure_count(project: Project, bpm: int, numerator: int, denominator: int) -> int:
    """Cover the audio after the beat origin and every note, including a partial last bar."""
    ppq = project.timeline_sync.ppq or 480
    beat_ms = 60000.0 / max(bpm, 1)
    origin = project.timeline_sync.tempo_map[0].real_time_ms if project.timeline_sync.tempo_map else 0.0
    audio_span = max(0.0, float(project.media_asset.duration_ms) - float(origin))
    audio_ticks = audio_span / beat_ms * ppq
    last_tick = audio_ticks
    for track in project.tracks:
        for event in track.events:
            last_tick = max(last_tick, float(event.onset_tick) + max(float(event.duration_tick), 0.0))
    ticks_per_measure = ppq * max(numerator, 1) * 4 / max(denominator, 1)
    if last_tick <= 1e-6 or ticks_per_measure <= 0:
        return 1
    return max(1, math.ceil((last_tick - 1e-6) / ticks_per_measure))


def _signature_by_measure(
    project: Project,
    measure_count: int,
    numerator: int,
    denominator: int,
) -> list[tuple[int, int]]:
    signatures = [(numerator, denominator)] * measure_count
    for point in project.timeline_sync.time_signature_map:
        for index in range(max(0, point.measure_index), measure_count):
            signatures[index] = (point.numerator, point.denominator)
    return signatures


def _measure_grid(project: Project, track: Track, measure_count: int, signatures: list[tuple[int, int]]) -> list[list[_Beat]]:
    sync = project.timeline_sync
    ppq = sync.ppq or 480
    sixteenth = max(1, int(round(ppq / 4)))
    layer = track.fingering_layers.get(track.active_generation_mode) or track.fingering_layers.get(
        TabGenerationMode.OPTIMIZED_FINGERING
    )
    boundaries = [0]
    for numerator, denominator in signatures:
        boundaries.append(boundaries[-1] + int(round(ppq * numerator * 4 / denominator)))
    notes = _quantize_notes(track, layer, sixteenth)
    measures: list[list[_Beat]] = []
    for measure_index in range(measure_count):
        start = boundaries[measure_index]
        end = boundaries[measure_index + 1]
        slots = max(1, (end - start) // sixteenth)
        pending: dict[int, list[tuple[int, _Note]]] = {}
        for note_start, note_end, note in notes:
            if note_end <= start or note_start >= end:
                continue
            fragment_start = max(note_start, start)
            fragment_end = min(note_end, end)
            slot = (fragment_start - start) // sixteenth
            length = max(1, (fragment_end - fragment_start) // sixteenth)
            piece = _Note(note.string, note.fret, note.velocity, note.dead, tie=note_start < start)
            bucket = pending.setdefault(slot, [])
            if any(existing.string == piece.string for _length, existing in bucket):
                continue
            bucket.append((length, piece))
        measures.append(_beats_for_measure(slots, pending))
    return measures


def _quantize_notes(track: Track, layer, sixteenth: int) -> list[tuple[int, int, _Note]]:
    """Snap each note to the sixteenth grid and stop it when the next attack begins."""
    rough: list[tuple[int, int, _Note]] = []
    for event in track.events:
        note = _note_for_event(track, event, layer)
        if note is None:
            continue
        start = int(round(event.onset_tick / sixteenth)) * sixteenth
        end = int(round((event.onset_tick + max(event.duration_tick, 1)) / sixteenth)) * sixteenth
        if end <= start:
            end = start + sixteenth
        if end <= 0:
            continue
        rough.append((max(0, start), end, note))
    rough.sort(key=lambda item: (item[0], item[2].string, item[2].fret))
    clipped: list[tuple[int, int, _Note]] = []
    for index, (start, end, note) in enumerate(rough):
        for later_start, _later_end, _later_note in rough[index + 1 :]:
            if later_start <= start:
                continue
            if later_start < end:
                end = later_start
            break
        if end <= start:
            end = start + sixteenth
        clipped.append((start, end, note))
    return clipped


def _beats_for_measure(slots: int, pending: dict[int, list[tuple[int, _Note]]]) -> list[_Beat]:
    beats: list[_Beat] = []
    cursor = 0
    while cursor < slots:
        if cursor not in pending:
            nxt = min((slot for slot in pending if slot > cursor), default=slots)
            used, value, dotted = _fit_duration(nxt - cursor)
            beats.append(_Beat(duration_value=value, dotted=dotted, rest=True))
            cursor += used
            continue
        chord = pending.pop(cursor)
        unique: list[tuple[int, _Note]] = []
        seen: set[int] = set()
        for length, note in chord:
            if note.string in seen:
                continue
            seen.add(note.string)
            unique.append((length, note))
        nxt = min((slot for slot in pending if slot > cursor), default=slots)
        span = min(nxt - cursor, slots - cursor, min(length for length, _note in unique))
        used, value, dotted = _fit_duration(max(1, span))
        beats.append(_Beat(duration_value=value, dotted=dotted, rest=False, notes=[note for _length, note in unique]))
        for length, note in unique:
            remain = length - used
            if remain <= 0:
                continue
            continuation = _Note(note.string, note.fret, note.velocity, note.dead, tie=True)
            pending.setdefault(cursor + used, []).append((remain, continuation))
        cursor += used
    return beats or [_Beat(duration_value=1, dotted=False, rest=True)]


def _note_for_event(track: Track, event, layer) -> _Note | None:
    if layer is not None and event.event_id in layer.assignments:
        assignment = layer.assignments[event.event_id]
        return _Note(
            string=int(assignment.string_index),
            fret=int(assignment.fret),
            velocity=event.velocity,
            dead=event.pitch_midi is None,
        )
    if event.pitch_midi is None:
        return None
    profile = track.instrument_profile
    best: tuple[int, int] | None = None
    string_count = min(profile.string_count, len(profile.tuning_pitches), 7)
    for string_index in range(1, string_count + 1):
        fret = int(event.pitch_midi) - open_midi_for_string(profile, string_index)
        if 0 <= fret <= profile.fret_count and (best is None or fret < best[1]):
            best = (string_index, fret)
    if best is None:
        return None
    return _Note(string=best[0], fret=best[1], velocity=event.velocity, dead=False)


def _fit_duration(available: int) -> tuple[int, int, bool]:
    table = (
        (16, 1, False),
        (12, 2, True),
        (8, 2, False),
        (6, 4, True),
        (4, 4, False),
        (3, 8, True),
        (2, 8, False),
        (1, 16, False),
    )
    for length, value, dotted in table:
        if length <= available:
            return length, value, dotted
    return 1, 16, False


def _empty_track(project: Project) -> Track:
    del project
    return Track(track_id=new_id(), name="Guitar", instrument_profile=default_profile(InstrumentKind.GUITAR))
