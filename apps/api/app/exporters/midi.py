from __future__ import annotations

import struct

from app.domain.models import InstrumentKind, Project, Track


def export_midi(project: Project) -> bytes:
    """Write a Standard MIDI File, format 1, with a tempo track plus one track per instrument."""
    sync = project.timeline_sync
    ppq = sync.ppq or 480
    bpm = sync.tempo_map[0].bpm if sync.tempo_map else 120.0
    numerator = sync.time_signature_map[0].numerator if sync.time_signature_map else 4
    denominator = sync.time_signature_map[0].denominator if sync.time_signature_map else 4
    tracks = list(project.tracks) or []
    chunks = [_tempo_track(project.title, bpm, numerator, denominator)]
    for index, track in enumerate(tracks):
        program = 33 if track.instrument_profile.instrument_kind == InstrumentKind.BASS else 25
        chunks.append(_note_track(track, index, program))
    if not tracks:
        chunks.append(_note_track(None, 0, 25))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ppq)
    return header + b"".join(chunks)


def _tempo_track(title: str, bpm: float, numerator: int, denominator: int) -> bytes:
    events = bytearray()
    events += _meta(0, 0x03, _ascii(title or "Tab Studio"))
    microseconds = int(round(60_000_000 / bpm)) if bpm else 500_000
    events += _meta(0, 0x51, struct.pack(">I", microseconds)[1:])
    denom_power = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4}.get(denominator, 2)
    events += _meta(0, 0x58, bytes((numerator & 0xFF, denom_power, 24, 8)))
    events += _meta(0, 0x2F, b"")
    return _track_chunk(events)


def _note_track(track: Track | None, channel: int, program: int) -> bytes:
    name = track.name if track is not None else "Guitar"
    channel = channel % 16
    events: list[tuple[int, int, bytes]] = [(0, 0, bytes((0xC0 | channel, program & 0x7F)))]
    if track is not None:
        for note in track.events:
            if note.pitch_midi is None:
                continue
            start = max(0, int(note.onset_tick))
            end = start + max(1, int(note.duration_tick))
            pitch = int(max(0, min(127, note.pitch_midi)))
            velocity = int(max(1, min(127, note.velocity)))
            events.append((start, 1, bytes((0x90 | channel, pitch, velocity))))
            events.append((end, 0, bytes((0x80 | channel, pitch, 0))))
    events.sort(key=lambda item: (item[0], item[1]))
    payload = bytearray(_meta(0, 0x03, _ascii(name)))
    last_tick = 0
    for tick, _order, data in events:
        payload += _vlq(max(0, tick - last_tick))
        payload += data
        last_tick = tick
    payload += _meta(0, 0x2F, b"")
    return _track_chunk(payload)


def _track_chunk(payload: bytes) -> bytes:
    return b"MTrk" + struct.pack(">I", len(payload)) + payload


def _meta(delta: int, kind: int, data: bytes) -> bytes:
    return _vlq(delta) + bytes((0xFF, kind, len(data))) + data


def _vlq(value: int) -> bytes:
    value = max(0, int(value))
    buffer = [value & 0x7F]
    value >>= 7
    while value:
        buffer.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(buffer))


def _ascii(text: str) -> bytes:
    return text.encode("ascii", errors="replace")[:120]
