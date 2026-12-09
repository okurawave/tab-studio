"""Standard MIDI File (SMF Format 1) exporter for `Project` / `GuitarScore`."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.domain.models import Project


def export_midi(project: Project) -> bytes:
    """Serialize `project.score` as a valid Format-1 Standard MIDI File (`MThd` + 2 `MTrk`)."""
    score = project.score
    ppq = int(score.ppq or 960)
    tempo_track = _build_tempo_track(project)
    guitar_track = _build_guitar_track(project)
    header = b"MThd" + struct.pack(">IHHH", 6, 1, 2, ppq)
    return header + tempo_track + guitar_track


def _build_tempo_track(project: Project) -> bytes:
    score = project.score
    default_bpm = float(score.bpm or 120.0)
    default_sig = (
        int(score.time_signature[0]) if score.time_signature else 4,
        int(score.time_signature[1]) if score.time_signature else 4,
    )

    meta_events: list[tuple[int, int, bytes]] = []
    meta_events.append((0, 0, _meta_payload(0x03, _ascii(project.title or "Tab Studio"))))
    meta_events.append((0, 1, _tempo_event(default_bpm)))
    meta_events.append((0, 2, _timesig_event(default_sig[0], default_sig[1])))

    last_bpm = default_bpm
    last_sig = default_sig
    for measure in score.measures:
        tick = max(0, int(measure.start_tick))
        mbpm = float(measure.bpm or default_bpm)
        msig = (
            max(1, int(measure.numerator or default_sig[0])),
            max(1, int(measure.denominator or default_sig[1])),
        )
        if abs(mbpm - last_bpm) > 0.25 and tick > 0:
            meta_events.append((tick, 1, _tempo_event(mbpm)))
            last_bpm = mbpm
        if msig != last_sig and tick > 0:
            meta_events.append((tick, 2, _timesig_event(msig[0], msig[1])))
            last_sig = msig
        for chord in measure.chords:
            if chord.label:
                meta_events.append(
                    (max(0, int(chord.tick)), 3, _meta_payload(0x06, _ascii(chord.label)))
                )

    meta_events.sort(key=lambda item: (item[0], item[1]))
    payload = bytearray()
    last_tick = 0
    for tick, _order, data in meta_events:
        payload += _vlq(max(0, tick - last_tick))
        payload += data
        last_tick = tick
    payload += _vlq(0) + _meta_payload(0x2F, b"")
    return _track_chunk(payload)


def _build_guitar_track(project: Project) -> bytes:
    score = project.score
    setup = score.setup
    channel = 0
    program = 25 if setup.is_acoustic else 27
    track_name = f"Guitar ({setup.tuning_name})" if setup.tuning_name else "Guitar"

    # Merge tied notes on the same (string_number, pitch_midi) into continuous spans
    spans: list[tuple[int, int, int, int]] = []  # (start_tick, end_tick, pitch_midi, velocity)
    active_by_string: dict[tuple[int, int], int] = {}

    for measure in score.measures:
        for beat in measure.beats:
            if beat.is_rest or not beat.notes:
                active_by_string.clear()
                continue
            start = max(0, int(beat.start_tick))
            dur = max(1, int(beat.duration_tick))
            end = start + dur
            current_keys: dict[tuple[int, int], int] = {}
            for note in beat.notes:
                pitch = max(0, min(127, int(note.pitch_midi)))
                arts = {str(a.value if hasattr(a, "value") else a) for a in note.articulations}
                velocity = 30 if "dead_note" in arts else max(1, min(127, int(note.velocity)))
                key = (int(note.string_number), pitch)
                if note.tied_from_prev and key in active_by_string:
                    idx = active_by_string[key]
                    prev_start, _prev_end, prev_pitch, prev_vel = spans[idx]
                    spans[idx] = (prev_start, max(_prev_end, end), prev_pitch, prev_vel)
                    current_keys[key] = idx
                else:
                    spans.append((start, end, pitch, velocity))
                    current_keys[key] = len(spans) - 1
            active_by_string = current_keys

    events: list[tuple[int, int, bytes]] = [
        (0, 0, bytes((0xC0 | channel, program & 0x7F))),
    ]
    for start, end, pitch, velocity in spans:
        events.append((start, 2, bytes((0x90 | channel, pitch, velocity))))
        events.append((end, 1, bytes((0x80 | channel, pitch, 0))))

    events.sort(key=lambda item: (item[0], item[1]))

    payload = bytearray()
    payload += _vlq(0) + _meta_payload(0x03, _ascii(track_name))
    last_tick = 0
    for tick, _order, data in events:
        payload += _vlq(max(0, tick - last_tick))
        payload += data
        last_tick = tick
    payload += _vlq(0) + _meta_payload(0x2F, b"")
    return _track_chunk(payload)


def _tempo_event(bpm: float) -> bytes:
    safe_bpm = max(20.0, min(320.0, float(bpm)))
    microseconds = int(round(60_000_000.0 / safe_bpm))
    return _meta_payload(0x51, struct.pack(">I", microseconds)[1:])


def _timesig_event(numerator: int, denominator: int) -> bytes:
    denom_power = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5}.get(denominator, 2)
    return _meta_payload(0x58, bytes((numerator & 0xFF, denom_power, 24, 8)))


def _track_chunk(payload: bytearray | bytes) -> bytes:
    return b"MTrk" + struct.pack(">I", len(payload)) + bytes(payload)


def _meta_payload(kind: int, data: bytes) -> bytes:
    return bytes((0xFF, kind)) + _vlq(len(data)) + data


def _vlq(value: int) -> bytes:
    value = max(0, int(value))
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _ascii(text: str) -> bytes:
    return text.encode("ascii", errors="replace")[:120]
