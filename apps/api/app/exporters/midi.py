"""Standard MIDI File (SMF Format 1) exporter for `Project` / `GuitarScore`."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.domain.models import GuitarScore, Project


def export_midi(project: Project) -> bytes:
    """Serialize `project` as a valid Format-1 Standard MIDI File (`MThd` + Tempo + track `MTrk`s)."""
    export_tracks = _collect_export_tracks(project)
    ref_score = project.score if project.score.measures or not export_tracks else export_tracks[0][1]
    ppq = int(ref_score.ppq or 960)
    tempo_track = _build_tempo_track(project, ref_score)

    track_chunks: list[bytes] = []
    next_ch = 0
    for track_name, t_score in export_tracks:
        if next_ch == 9:  # Skip GM percussion channel 10 (0-based 9)
            next_ch += 1
        channel = next_ch % 16
        track_chunks.append(_build_guitar_track(track_name, t_score, channel=channel))
        next_ch += 1

    header = b"MThd" + struct.pack(">IHHH", 6, 1, 1 + len(track_chunks), ppq)
    return header + tempo_track + b"".join(track_chunks)


def _collect_export_tracks(project: Project) -> list[tuple[str, GuitarScore]]:
    if project.tracks:
        return [
            (track.name or f"Guitar {idx + 1}", track.score)
            for idx, track in enumerate(project.tracks)
        ]
    setup = project.score.setup
    track_name = f"Guitar ({setup.tuning_name})" if setup.tuning_name else "Guitar"
    return [(track_name, project.score)]


def _build_tempo_track(project: Project, score: GuitarScore) -> bytes:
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


def _pitch_wheel_bytes(channel: int, value_14bit: int) -> bytes:
    clamped = max(0, min(16383, int(value_14bit)))
    lsb = clamped & 0x7F
    msb = (clamped >> 7) & 0x7F
    return bytes((0xE0 | (channel & 0x0F), lsb, msb))


def _build_guitar_track(track_name: str, score: GuitarScore, *, channel: int = 0) -> bytes:
    setup = score.setup
    program = 25 if setup.is_acoustic else 27

    # Merge tied notes on the same (string_number, pitch_midi) into continuous spans
    # Tuple: (start_tick, end_tick, pitch_midi, velocity, bend_semitones, bend_release)
    spans: list[tuple[int, int, int, int, float | None, bool]] = []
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
                has_bend = ("bend" in arts) or (note.bend_semitones is not None)
                bend_semi = (
                    float(note.bend_semitones)
                    if note.bend_semitones is not None
                    else (1.0 if has_bend else None)
                )
                bend_rel = bool(note.bend_release)
                key = (int(note.string_number), pitch)
                if note.tied_from_prev and key in active_by_string:
                    idx = active_by_string[key]
                    prev_start, _prev_end, prev_pitch, prev_vel, prev_bend, prev_rel = spans[idx]
                    spans[idx] = (
                        prev_start,
                        max(_prev_end, end),
                        prev_pitch,
                        prev_vel,
                        prev_bend if prev_bend is not None else bend_semi,
                        prev_rel or bend_rel,
                    )
                    current_keys[key] = idx
                else:
                    spans.append((start, end, pitch, velocity, bend_semi, bend_rel))
                    current_keys[key] = len(spans) - 1
            active_by_string = current_keys

    ch = channel & 0x0F
    events: list[tuple[int, int, bytes]] = [
        (0, 0, bytes((0xC0 | ch, program & 0x7F))),
    ]
    for start, end, pitch, velocity, bend_semi, bend_rel in spans:
        events.append((start, 3, bytes((0x90 | ch, pitch, velocity))))
        if bend_semi is not None and bend_semi > 0.0:
            # Standard +/-2 semitone pitch bend range around center 8192
            bend_val = min(16383, 8192 + int(round((bend_semi / 2.0) * 8191)))
            span_dur = max(1, end - start)
            bend_tick = start + span_dur // 3 if span_dur >= 4 else start
            events.append((bend_tick, 4, _pitch_wheel_bytes(ch, bend_val)))
            if bend_rel and span_dur >= 6:
                rel_tick = start + (2 * span_dur) // 3
                events.append((rel_tick, 4, _pitch_wheel_bytes(ch, 8192)))
            events.append((end, 2, _pitch_wheel_bytes(ch, 8192)))
        events.append((end, 1, bytes((0x80 | ch, pitch, 0))))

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
