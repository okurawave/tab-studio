"""Guitar Pro 5.10 binary exporter.

Writes a standards-compliant GP5.10 (`FICHIER GUITAR PRO v5.10`) binary file
from a `Project` / `GuitarScore` (single-track or multi-track), supporting:
- Multi-track export from `project.tracks` with distinct names, MIDI channels, and colors
- High-to-low 6-string tuning MIDI values
- Capo fret offset (`track.offset`)
- Acoustic / electric GM instrument selection
- Measure time signatures & beat rhythm durations (whole through 64th)
- Dotted notes and tuplets (e.g. 3:2 triplets)
- Chord symbols written as beat text above beats
- Note types: normal (1), tie (2), dead/muted note (3)
- Note & beat effect flags: hammer-on/pull-off, slide (shift/in_up/out_down),
  bend (half/full/1.5 + bend-and-release), palm mute, vibrato, tap, natural harmonic
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.domain.models import GuitarScore, Project, ScoreBeat, ScoreMeasure, TabNote

GP5_VERSION = "FICHIER GUITAR PRO v5.10"

_STANDARD_DURATION_VALUES = (1, 2, 4, 8, 16, 32, 64)

_TRACK_COLORS: tuple[tuple[int, int, int], ...] = (
    (200, 60, 40),   # Track 0 electric (or acoustic amber)
    (56, 189, 248),  # Track 1 (Lead)
    (168, 85, 247),  # Track 2 (Rhythm)
    (34, 197, 94),   # Track 3 fallback
)


@dataclass
class _GP5Note:
    string: int
    fret: int
    velocity: int = 90
    tie: bool = False
    dead: bool = False
    hammer: bool = False
    slide: bool = False
    slide_type: str | None = None
    bend: bool = False
    bend_semitones: float | None = None
    bend_release: bool = False
    harmonic: bool = False
    palm_mute: bool = False
    vibrato: bool = False


@dataclass
class _GP5Beat:
    duration_value: int
    dotted: bool = False
    tuplet_enters: int | None = None
    rest: bool = False
    tap: bool = False
    text: str | None = None
    notes: list[_GP5Note] = field(default_factory=list)


class _Writer:
    def __init__(self) -> None:
        self.buffer = bytearray()

    def byte(self, value: int) -> None:
        self.buffer += struct.pack("B", int(value) & 0xFF)

    def signed(self, value: int) -> None:
        self.buffer += struct.pack("b", max(-128, min(127, int(value))))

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
        if size is not None:
            encoded = encoded[:size]
        self.byte(len(encoded))
        self.buffer += encoded
        if size is not None:
            self.placeholder(max(0, size - len(encoded)))

    def int_byte_string(self, text: str) -> None:
        encoded = text.encode("latin-1", errors="replace")[:255]
        self.int(len(encoded) + 1)
        self.byte(len(encoded))
        self.buffer += encoded

    def int_string(self, text: str) -> None:
        encoded = text.encode("latin-1", errors="replace")
        self.int(len(encoded))
        self.buffer += encoded


def _whole_rest_measure() -> list[_GP5Beat]:
    return [_GP5Beat(duration_value=1, rest=True)]


def _collect_export_tracks(project: Project) -> list[tuple[str, GuitarScore]]:
    if project.tracks:
        return [
            (track.name or f"Guitar {idx + 1}", track.score)
            for idx, track in enumerate(project.tracks)
        ]
    setup = project.score.setup
    track_name = f"Guitar ({setup.tuning_name})" if setup.tuning_name else "Guitar"
    return [(track_name, project.score)]


def export_gp5(project: Project) -> bytes:
    """Serialize a `Project`'s track(s) into a valid GP5.10 binary document."""
    export_tracks = _collect_export_tracks(project)
    ref_score = project.score if project.score.measures or not export_tracks else export_tracks[0][1]
    ppq = int(ref_score.ppq or 960)
    bpm = max(20, min(320, int(round(ref_score.bpm or 120.0))))
    default_sig = (
        int(ref_score.time_signature[0]) if ref_score.time_signature else 4,
        int(ref_score.time_signature[1]) if ref_score.time_signature else 4,
    )

    per_track_measures: list[list[list[_GP5Beat]]] = []
    max_measures = 1
    for _name, t_score in export_tracks:
        t_ppq = int(t_score.ppq or ppq)
        raw_measures = list(t_score.measures)
        if not raw_measures:
            converted = [_whole_rest_measure()]
        else:
            converted = [_convert_measure(m, t_ppq) for m in raw_measures]
        max_measures = max(max_measures, len(converted))
        per_track_measures.append(converted)

    # Pad shorter tracks with whole-rest measures so all tracks have matching measure_count
    for converted in per_track_measures:
        while len(converted) < max_measures:
            converted.append(_whole_rest_measure())

    ref_measures = list(ref_score.measures)
    signatures: list[tuple[int, int]] = []
    for m_idx in range(max_measures):
        if m_idx < len(ref_measures):
            m = ref_measures[m_idx]
            signatures.append(
                (
                    max(1, int(m.numerator or default_sig[0])),
                    max(1, int(m.denominator or default_sig[1])),
                )
            )
        else:
            signatures.append(signatures[-1] if signatures else default_sig)

    measure_count = max_measures
    track_count = len(export_tracks)

    # Assign distinct MIDI channel pairs: (1,2), (3,4), (5,6), skipping GM percussion channel 10 (slot 9)
    channel_assignments: list[tuple[int, int]] = []
    next_slot = 0
    for _ in export_tracks:
        if next_slot % 16 in (8, 9):
            next_slot += 2
        primary_1based = next_slot + 1
        effect_1based = next_slot + 2
        channel_assignments.append((primary_1based, effect_1based))
        next_slot += 2

    track_programs = [
        25 if t_score.setup.is_acoustic else 27
        for _name, t_score in export_tracks
    ]

    writer = _Writer()

    # 1. Version header (31 bytes total: 1 length byte + 30 chars padded)
    writer.bytestring(GP5_VERSION, 30)

    # 2. Score metadata (9 int-byte-strings + notice lines count)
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
    writer.int(0)  # notice line count

    # 3. Lyrics block (track index + 5 lyric lines)
    writer.int(0)
    for _ in range(5):
        writer.int(1)
        writer.int_string("")

    # 4. RSE master effect (GP5.10)
    writer.int(100)  # master volume
    writer.int(0)  # master reverb
    writer.placeholder(11)  # 10-band EQ + gain

    # 5. Page setup (GP5.10)
    writer.int(210)  # page width mm
    writer.int(297)  # page height mm
    writer.int(10)  # left margin
    writer.int(10)  # right margin
    writer.int(15)  # top margin
    writer.int(10)  # bottom margin
    writer.int(100)  # score size proportion %
    writer.byte(0xFF)  # header/footer flags low
    writer.byte(0x01)  # header/footer flags high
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

    # 6. Tempo, key, octave
    writer.int_byte_string("Moderate")
    writer.int(bpm)
    writer.boolean(False)  # hide tempo
    writer.signed(0)  # key signature
    writer.int(0)  # octave

    # 7. MIDI channels (64 slots)
    _write_channels(writer, channel_assignments, track_programs)

    # 8. Musical directions (19 shorts) + master reverb int
    for _ in range(19):
        writer.short(-1)
    writer.int(0)

    # 9. Measure count & track count
    writer.int(measure_count)
    writer.int(track_count)

    # 10. Measure headers
    previous_sig: tuple[int, int] | None = None
    for index, signature in enumerate(signatures):
        if index > 0:
            writer.placeholder(1)
        flags = 0
        if previous_sig is None or signature != previous_sig:
            flags |= 0x01 | 0x02
        if previous_sig is None:
            flags |= 0x40
        writer.byte(flags)
        if flags & 0x01:
            writer.signed(signature[0])
        if flags & 0x02:
            writer.signed(signature[1])
        if flags & 0x40:
            writer.signed(0)  # key
            writer.signed(0)  # mode (major)
        if flags & 0x03:
            for beam in (2, 2, 2, 2):
                writer.byte(beam)
        if (flags & 0x10) == 0:
            writer.placeholder(1)
        writer.byte(0)  # triplet feel = none
        previous_sig = signature

    # 11. Track definitions (track 0 has 1 leading byte; subsequent tracks have none)
    for t_idx, (track_name, t_score) in enumerate(export_tracks):
        t_setup = t_score.setup
        primary_ch, effect_ch = channel_assignments[t_idx]
        if t_idx == 0 and t_setup.is_acoustic:
            color = (217, 119, 6)
        else:
            color = _TRACK_COLORS[t_idx % len(_TRACK_COLORS)]
        _write_guitar_track(
            writer,
            name=track_name,
            open_strings_midi=list(t_setup.open_strings_midi),
            capo_fret=int(t_setup.capo_fret),
            channel=primary_ch,
            effect_channel=effect_ch,
            color=color,
            leading_byte=(t_idx == 0),
        )
    writer.placeholder(1)

    # 12. Measure beat streams (measure-major, then track-minor)
    for measure_idx in range(measure_count):
        for track_idx in range(track_count):
            _write_measure(writer, per_track_measures[track_idx][measure_idx])

    return bytes(writer.buffer)


def _write_channels(
    writer: _Writer,
    channel_assignments: list[tuple[int, int]],
    track_programs: list[int],
) -> None:
    slot_programs: dict[int, int] = {}
    for (primary_1based, effect_1based), program in zip(channel_assignments, track_programs):
        slot_programs[primary_1based - 1] = program
        slot_programs[effect_1based - 1] = program

    for slot in range(64):
        percussion = slot % 16 == 9
        if slot in slot_programs:
            instrument = slot_programs[slot]
            volume, balance = 104, 64
        else:
            instrument = 0 if percussion else 25
            volume, balance = 104, 64
        if percussion and instrument == 0:
            writer.int(-1)
        else:
            writer.int(instrument)
        writer.signed(_channel_short(volume))
        writer.signed(_channel_short(balance))
        writer.signed(_channel_short(0))  # chorus
        writer.signed(_channel_short(0))  # reverb
        writer.signed(_channel_short(0))  # phaser
        writer.signed(_channel_short(0))  # tremolo
        writer.placeholder(2)


def _channel_short(value: int) -> int:
    packed = max(-128, min(127, (int(value) >> 3) - 1))
    return packed + 1


def _write_guitar_track(
    writer: _Writer,
    *,
    name: str,
    open_strings_midi: list[int],
    capo_fret: int,
    channel: int = 1,
    effect_channel: int = 2,
    color: tuple[int, int, int] = (200, 60, 40),
    leading_byte: bool = True,
) -> None:
    # GP5.10 track 0 has 1 leading byte before flags; subsequent tracks have none
    if leading_byte:
        writer.placeholder(1)
    flags = 0x08 | 0x80  # visible + guitar track
    writer.byte(flags)
    writer.bytestring(name or "Guitar", 40)

    # open_strings_midi is ALREADY high-to-low (index 0 = string 1 high E, index 5 = string 6 low E)
    strings = open_strings_midi[:7] if open_strings_midi else [64, 59, 55, 50, 45, 40]
    string_count = max(1, min(7, len(strings)))
    writer.int(string_count)
    for index in range(7):
        writer.int(int(strings[index]) if index < string_count else 0)

    writer.int(1)  # MIDI port
    writer.int(channel)  # MIDI channel (1-based)
    writer.int(effect_channel)  # MIDI effect channel (1-based)
    writer.int(24)  # fret count
    writer.int(max(0, min(24, int(capo_fret))))  # capo offset (`track.offset`)

    # Track RGB color + padding
    writer.byte(color[0])
    writer.byte(color[1])
    writer.byte(color[2])
    writer.placeholder(1)

    # GP5.10 track settings & RSE fields
    writer.short(0x0043)  # tablature + standard notation
    writer.byte(0)  # auto accentuation
    writer.byte(0)  # midi bank
    writer.byte(0)  # humanize
    writer.int(0)
    writer.int(0)
    writer.int(100)
    writer.placeholder(12)
    for _ in range(4):
        writer.int(-1)
    writer.placeholder(4)
    writer.int_byte_string("")
    writer.int_byte_string("")


def _write_measure(writer: _Writer, beats: list[_GP5Beat]) -> None:
    # Voice 1
    writer.int(len(beats))
    for beat in beats:
        _write_beat(writer, beat)
    # Voice 2 (empty)
    writer.int(0)
    # Line break byte
    writer.byte(0)


def _write_beat(writer: _Writer, beat: _GP5Beat) -> None:
    is_rest = beat.rest or not beat.notes
    flags = 0
    if beat.dotted:
        flags |= 0x01
    if beat.text:
        flags |= 0x04
    if beat.tap and not is_rest:
        flags |= 0x08
    if beat.tuplet_enters and beat.tuplet_enters > 1:
        flags |= 0x20
    if is_rest:
        flags |= 0x40

    writer.byte(flags)

    if flags & 0x40:
        writer.byte(2)  # rest status

    # Duration: -2=whole, -1=half, 0=quarter, 1=8th, 2=16th, 3=32nd, 4=64th
    dur_val = beat.duration_value if beat.duration_value in _STANDARD_DURATION_VALUES else 4
    writer.signed(dur_val.bit_length() - 3)

    if flags & 0x20:
        writer.int(int(beat.tuplet_enters or 3))

    if flags & 0x04:
        writer.int_byte_string(beat.text or "")

    if flags & 0x08:
        # GP5 beat effects: flags1 |= 0x20 (tap/slap/pop), flags2 = 0, tap=1
        writer.byte(0x20)
        writer.byte(0x00)
        writer.signed(1)

    notes = [] if (flags & 0x40) else [n for n in beat.notes if 1 <= n.string <= 7]
    # Deduplicate by string (GP5 allows 1 note per string per beat)
    by_string: dict[int, _GP5Note] = {}
    for note in notes:
        if note.string not in by_string:
            by_string[note.string] = note

    string_flags = 0
    for string_num in by_string:
        string_flags |= 1 << (7 - string_num)
    writer.byte(string_flags)

    for string_num in sorted(by_string):
        _write_note(writer, by_string[string_num])

    # GP5 beat flags2
    writer.short(0)


def _write_note(writer: _Writer, note: _GP5Note) -> None:
    has_effects = (
        note.hammer
        or note.slide
        or note.bend
        or note.harmonic
        or note.palm_mute
        or note.vibrato
    )
    note_flags = 0x20 | 0x10
    if has_effects:
        note_flags |= 0x08

    writer.byte(note_flags)

    # Note type: 1=normal, 2=tie, 3=dead
    if note.tie:
        writer.byte(2)
    elif note.dead:
        writer.byte(3)
    else:
        writer.byte(1)

    writer.signed(_pack_velocity(note.velocity))
    writer.signed(0 if note.tie else max(0, min(24, int(note.fret))))

    # GP5 note flags2 (swap accidentals = 0)
    writer.byte(0)

    if has_effects:
        _write_note_effects(writer, note)


def _encode_bend_value(bend_semitones: float | None) -> int:
    if bend_semitones is None:
        return 100
    if bend_semitones <= 0.75:
        return 50
    if bend_semitones <= 1.25:
        return 100
    if bend_semitones <= 1.75:
        return 150
    return min(300, max(50, int(round(bend_semitones * 100))))


def _write_note_effects(writer: _Writer, note: _GP5Note) -> None:
    flags1 = 0
    flags2 = 0
    if note.bend:
        flags1 |= 0x01
    if note.hammer:
        flags1 |= 0x02
    if note.palm_mute:
        flags2 |= 0x02
    if note.slide:
        flags2 |= 0x08
    if note.harmonic:
        flags2 |= 0x10
    if note.vibrato:
        flags2 |= 0x40

    writer.byte(flags1)
    writer.byte(flags2)

    if flags1 & 0x01:
        val = _encode_bend_value(note.bend_semitones)
        if note.bend_release:
            writer.signed(2)  # bend type = Bend and Release
            writer.int(val)
            writer.int(4)
            points = ((0, 0), (20, val), (40, val), (60, 0))
        else:
            writer.signed(1)  # bend type = Bend
            writer.int(val)
            writer.int(3)
            points = ((0, 0), (30, val), (60, val))
        for pos, pval in points:
            writer.int(pos)
            writer.int(pval)
            writer.boolean(False)

    if flags2 & 0x08:
        # GP5.10 slide bitmask: 0x01=shift, 0x04=out downwards, 0x10=in from below
        if note.slide_type == "in_up":
            slide_mask = 0x10
        elif note.slide_type == "out_down":
            slide_mask = 0x04
        else:
            slide_mask = 0x01
        writer.byte(slide_mask)

    if flags2 & 0x10:
        # GP5 harmonic type: 1 = natural harmonic (no trailing bytes)
        writer.byte(1)


def _pack_velocity(velocity: int) -> int:
    return int(max(1, min(8, (int(velocity) + 1) / 16)))


def _convert_measure(measure: ScoreMeasure, ppq: int) -> list[_GP5Beat]:
    beats = list(measure.beats)
    if not beats:
        return [_GP5Beat(duration_value=1, rest=True)]

    # Map each chord symbol in the measure to its nearest beat index
    chord_by_beat: dict[int, str] = {}
    for chord in measure.chords:
        if not chord.label:
            continue
        best_idx = 0
        best_dist = abs(beats[0].start_tick - chord.tick)
        for idx, beat in enumerate(beats):
            dist = abs(beat.start_tick - chord.tick)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx not in chord_by_beat:
            chord_by_beat[best_idx] = chord.label

    result: list[_GP5Beat] = []
    for idx, beat in enumerate(beats):
        duration_value, dotted, tuplet_enters = _resolve_duration(beat, ppq)
        is_rest = bool(beat.is_rest) or len(beat.notes) == 0
        gp_notes = [] if is_rest else [_convert_note(n) for n in beat.notes]
        beat_tap = (not is_rest) and any(
            "tap" in {str(a.value if hasattr(a, "value") else a) for a in n.articulations}
            for n in beat.notes
        )
        result.append(
            _GP5Beat(
                duration_value=duration_value,
                dotted=dotted,
                tuplet_enters=tuplet_enters,
                rest=is_rest,
                tap=beat_tap,
                text=chord_by_beat.get(idx),
                notes=gp_notes,
            )
        )
    return result


def _convert_note(note: TabNote) -> _GP5Note:
    arts = {str(a.value if hasattr(a, "value") else a) for a in note.articulations}
    return _GP5Note(
        string=int(note.string_number),
        fret=int(note.fret),
        velocity=int(note.velocity),
        tie=bool(note.tied_from_prev),
        dead="dead_note" in arts,
        hammer=("hammer_on" in arts or "pull_off" in arts),
        slide=("slide" in arts or note.slide_type is not None),
        slide_type=note.slide_type,
        bend=("bend" in arts or note.bend_semitones is not None),
        bend_semitones=note.bend_semitones,
        bend_release=bool(note.bend_release),
        harmonic="harmonic" in arts,
        palm_mute="palm_mute" in arts,
        vibrato="vibrato" in arts,
    )


def _resolve_duration(beat: ScoreBeat, ppq: int) -> tuple[int, bool, int | None]:
    """Map `(duration_tick, dotted, tuplet)` to `(gp_duration_value, dotted, tuplet_enters)`."""
    ticks = max(1.0, float(beat.duration_tick or ppq))
    dotted = bool(beat.dotted)
    tuplet_enters: int | None = None

    if beat.tuplet and len(beat.tuplet) == 2 and beat.tuplet[0] > 1 and beat.tuplet[1] > 0:
        enters, times = int(beat.tuplet[0]), int(beat.tuplet[1])
        tuplet_enters = enters
        nominal_ticks = ticks * enters / times
        dotted = False
        best_val = min(
            _STANDARD_DURATION_VALUES,
            key=lambda v: abs((4.0 * ppq / v) - nominal_ticks),
        )
        return best_val, dotted, tuplet_enters

    if dotted:
        nominal_ticks = ticks / 1.5
        best_val = min(
            _STANDARD_DURATION_VALUES,
            key=lambda v: abs((4.0 * ppq / v) - nominal_ticks),
        )
        return best_val, True, None

    # Check both plain and dotted candidates to fit duration_tick accurately
    best_choice: tuple[float, int, bool] | None = None
    for val in _STANDARD_DURATION_VALUES:
        plain_ticks = 4.0 * ppq / val
        err_plain = abs(plain_ticks - ticks)
        if best_choice is None or err_plain < best_choice[0]:
            best_choice = (err_plain, val, False)
        if val <= 32:
            dotted_ticks = plain_ticks * 1.5
            err_dotted = abs(dotted_ticks - ticks)
            if err_dotted < best_choice[0] * 0.9:
                best_choice = (err_dotted, val, True)

    assert best_choice is not None
    return best_choice[1], best_choice[2], None
