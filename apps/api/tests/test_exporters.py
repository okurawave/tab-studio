"""Unit & binary structural verification tests for GP5.10, MIDI, and Colab corpus exporters."""

from __future__ import annotations

import io
import json
import struct
import zipfile
from pathlib import Path

from app.domain.models import (
    ArticulationKind,
    BeatAnchor,
    ChordSymbol,
    GuitarScore,
    InstrumentSetup,
    Project,
    ProjectStatus,
    ScoreBeat,
    ScoreMeasure,
    TabNote,
)
from app.exporters.dataset import build_corpus_zip, save_project_to_corpus
from app.exporters.gp5 import GP5_VERSION, export_gp5
from app.exporters.midi import export_midi
from app.storage.repository import ProjectRepository


class _GP5Reader:
    """Minimal strict GP5.10 binary reader to verify byte-for-byte structural integrity."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def remaining(self) -> int:
        return len(self.data) - self.pos

    def read(self, n: int) -> bytes:
        assert self.pos + n <= len(self.data), f"Unexpected EOF at {self.pos} needing {n} bytes"
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def byte(self) -> int:
        return struct.unpack("B", self.read(1))[0]

    def signed(self) -> int:
        return struct.unpack("b", self.read(1))[0]

    def short(self) -> int:
        return struct.unpack("<h", self.read(2))[0]

    def int(self) -> int:
        return struct.unpack("<i", self.read(4))[0]

    def bytestring(self, size: int) -> str:
        length = self.byte()
        raw = self.read(size)
        return raw[:length].decode("latin-1")

    def int_byte_string(self) -> str:
        total = self.int()
        length = self.byte()
        assert total == length + 1
        return self.read(length).decode("latin-1")

    def int_string(self) -> str:
        length = self.int()
        return self.read(length).decode("latin-1")


def _parse_gp5(data: bytes) -> dict[str, object]:
    r = _GP5Reader(data)
    version = r.bytestring(30)
    info = [r.int_byte_string() for _ in range(9)]
    notice_count = r.int()
    for _ in range(notice_count):
        r.int_byte_string()

    # Lyrics
    r.int()
    for _ in range(5):
        r.int()
        r.int_string()

    # RSE master effect
    r.int()
    r.int()
    r.read(11)

    # Page setup
    for _ in range(7):
        r.int()
    r.read(2)
    for _ in range(10):
        r.int_byte_string()

    tempo_name = r.int_byte_string()
    bpm = r.int()
    _hide_tempo = r.byte()
    _key = r.signed()
    _octave = r.int()

    # 64 MIDI channels (12 bytes each)
    channels = []
    for _ in range(64):
        instr = r.int()
        r.read(8)
        channels.append(instr)

    # 19 directions + master reverb
    for _ in range(19):
        r.short()
    r.int()

    measure_count = r.int()
    track_count = r.int()

    measure_headers = []
    for idx in range(measure_count):
        if idx > 0:
            r.read(1)
        flags = r.byte()
        num = r.signed() if (flags & 0x01) else None
        den = r.signed() if (flags & 0x02) else None
        if flags & 0x40:
            r.signed()
            r.signed()
        if flags & 0x03:
            r.read(4)
        if (flags & 0x10) == 0:
            r.read(1)
        r.byte()
        measure_headers.append({"flags": flags, "numerator": num, "denominator": den})

    tracks = []
    for t_idx in range(track_count):
        if t_idx == 0:
            r.read(1)
        _t_flags = r.byte()
        track_name = r.bytestring(40)
        string_count = r.int()
        tuning = [r.int() for _ in range(7)][:string_count]
        _port = r.int()
        _chan = r.int()
        _eff_chan = r.int()
        fret_count = r.int()
        capo_offset = r.int()
        r.read(4)  # color + pad
        r.short()
        r.read(3)
        r.int()
        r.int()
        r.int()
        r.read(12)
        for _ in range(4):
            r.int()
        r.read(4)
        r.int_byte_string()
        r.int_byte_string()
        tracks.append(
            {
                "name": track_name,
                "string_count": string_count,
                "tuning": tuning,
                "fret_count": fret_count,
                "capo_offset": capo_offset,
            }
        )
    r.read(1)

    parsed_measures = []
    for _m in range(measure_count):
        beat_count = r.int()
        beats = []
        for _b in range(beat_count):
            b_flags = r.byte()
            status = r.byte() if (b_flags & 0x40) else 1
            dur_code = r.signed()
            tuplet = r.int() if (b_flags & 0x20) else None
            text = r.int_byte_string() if (b_flags & 0x04) else None
            string_flags = r.byte()
            notes = []
            for s in range(1, 8):
                if not (string_flags & (1 << (7 - s))):
                    continue
                n_flags = r.byte()
                n_type = r.byte() if (n_flags & 0x20) else 1
                vel = r.signed() if (n_flags & 0x10) else 5
                fret = r.signed() if (n_flags & 0x20) else 0
                _flags2 = r.byte()
                effects: dict[str, object] = {}
                if n_flags & 0x08:
                    ef1 = r.byte()
                    ef2 = r.byte()
                    effects["hammer"] = bool(ef1 & 0x02)
                    effects["bend"] = bool(ef1 & 0x01)
                    effects["slide"] = bool(ef2 & 0x08)
                    effects["harmonic"] = bool(ef2 & 0x10)
                    if ef1 & 0x01:
                        r.signed()
                        r.int()
                        pt_count = r.int()
                        for _ in range(pt_count):
                            r.int()
                            r.int()
                            r.byte()
                    if ef2 & 0x08:
                        effects["slide_mask"] = r.byte()
                    if ef2 & 0x10:
                        effects["harmonic_type"] = r.byte()
                notes.append(
                    {
                        "string": s,
                        "type": n_type,
                        "velocity": vel,
                        "fret": fret,
                        "effects": effects,
                    }
                )
            _beat_flags2 = r.short()
            beats.append(
                {
                    "flags": b_flags,
                    "dotted": bool(b_flags & 0x01),
                    "rest": status == 2,
                    "dur_code": dur_code,
                    "tuplet": tuplet,
                    "text": text,
                    "notes": notes,
                }
            )
        voice2_count = r.int()
        assert voice2_count == 0
        r.byte()
        parsed_measures.append(beats)

    assert r.remaining() == 0, f"Unconsumed trailing bytes: {r.remaining()}"
    return {
        "version": version,
        "title": info[0],
        "artist": info[2],
        "tempo_name": tempo_name,
        "bpm": bpm,
        "channels": channels,
        "measure_count": measure_count,
        "track_count": track_count,
        "measure_headers": measure_headers,
        "tracks": tracks,
        "measures": parsed_measures,
    }


def _sample_project() -> Project:
    setup = InstrumentSetup(
        tuning_name="Drop D",
        open_strings_midi=[64, 59, 55, 50, 45, 38],
        capo_fret=2,
        is_acoustic=True,
    )
    m0 = ScoreMeasure(
        index=0,
        start_tick=0,
        numerator=4,
        denominator=4,
        bpm=116.0,
        chords=[
            ChordSymbol(tick=0, label="Em", root_pc=4, quality="m"),
            ChordSymbol(tick=1920, label="C", root_pc=0, quality="Maj"),
        ],
        beats=[
            # Dotted quarter (1440 ticks) with hammer-on + locked note
            ScoreBeat(
                start_tick=0,
                duration_tick=1440,
                dotted=True,
                notes=[
                    TabNote(
                        note_id="n1",
                        pitch_midi=40,
                        string_number=6,
                        fret=0,
                        velocity=100,
                        articulations=[ArticulationKind.HAMMER_ON],
                        user_locked=True,
                    ),
                    TabNote(
                        note_id="n2",
                        pitch_midi=52,
                        string_number=4,
                        fret=0,
                        velocity=92,
                        articulations=[ArticulationKind.SLIDE],
                    ),
                ],
            ),
            # 8th note tie on string 6 + dead note on string 3
            ScoreBeat(
                start_tick=1440,
                duration_tick=480,
                notes=[
                    TabNote(
                        note_id="n3",
                        pitch_midi=40,
                        string_number=6,
                        fret=0,
                        tied_from_prev=True,
                    ),
                    TabNote(
                        note_id="n4",
                        pitch_midi=57,
                        string_number=3,
                        fret=0,
                        articulations=[ArticulationKind.DEAD_NOTE],
                        user_locked=True,
                    ),
                ],
            ),
            # 8th triplet group (3:2, 320 ticks each) with chord label "C" on first beat
            ScoreBeat(
                start_tick=1920,
                duration_tick=320,
                tuplet=(3, 2),
                notes=[
                    TabNote(
                        note_id="n5",
                        pitch_midi=62,
                        string_number=2,
                        fret=1,
                        articulations=[ArticulationKind.BEND],
                    )
                ],
            ),
            ScoreBeat(
                start_tick=2240,
                duration_tick=320,
                tuplet=(3, 2),
                notes=[
                    TabNote(
                        note_id="n6",
                        pitch_midi=66,
                        string_number=1,
                        fret=0,
                        articulations=[ArticulationKind.HARMONIC],
                    )
                ],
            ),
            ScoreBeat(
                start_tick=2560,
                duration_tick=320,
                tuplet=(3, 2),
                is_rest=True,
                notes=[],
            ),
            # Final quarter rest
            ScoreBeat(
                start_tick=2880,
                duration_tick=960,
                is_rest=True,
                notes=[],
            ),
        ],
    )
    return Project(
        project_id="proj_export_test",
        title="Capo Acoustic Study",
        artist="Tab Studio",
        status=ProjectStatus.READY,
        score=GuitarScore(
            ppq=960,
            bpm=116.0,
            time_signature=(4, 4),
            setup=setup,
            beat_anchors=[
                BeatAnchor(tick=0, time_ms=0.0),
                BeatAnchor(tick=960, time_ms=517.24),
                BeatAnchor(tick=1920, time_ms=1034.48),
            ],
            measures=[m0],
        ),
    )


def test_gp5_binary_structure_capo_tuning_chords_tuplets_and_effects() -> None:
    project = _sample_project()
    blob = export_gp5(project)
    assert blob.startswith(bytes([len(GP5_VERSION)]) + GP5_VERSION.encode("latin-1"))

    parsed = _parse_gp5(blob)
    assert parsed["version"] == GP5_VERSION
    assert parsed["title"] == "Capo Acoustic Study"
    assert parsed["artist"] == "Tab Studio"
    assert parsed["bpm"] == 116
    assert parsed["measure_count"] == 1
    assert parsed["track_count"] == 1
    assert parsed["channels"][0] == 25  # Acoustic guitar GM program

    track = parsed["tracks"][0]
    assert track["string_count"] == 6
    assert track["tuning"] == [64, 59, 55, 50, 45, 38]  # High-to-low Drop D
    assert track["capo_offset"] == 2

    beats = parsed["measures"][0]
    assert len(beats) == 6

    # Beat 0: dotted quarter, chord "Em", hammer-on + slide
    assert beats[0]["dotted"] is True
    assert beats[0]["dur_code"] == 0  # quarter
    assert beats[0]["text"] == "Em"
    notes0 = {n["string"]: n for n in beats[0]["notes"]}
    assert notes0[6]["type"] == 1
    assert notes0[6]["effects"]["hammer"] is True
    assert notes0[4]["effects"]["slide"] is True
    assert notes0[4]["effects"]["slide_mask"] == 0x01

    # Beat 1: 8th note with tie (type=2) + dead note (type=3)
    assert beats[1]["dur_code"] == 1  # 8th
    notes1 = {n["string"]: n for n in beats[1]["notes"]}
    assert notes1[6]["type"] == 2
    assert notes1[6]["fret"] == 0
    assert notes1[3]["type"] == 3

    # Beat 2: 8th triplet (tuplet=3), chord "C", bend effect
    assert beats[2]["tuplet"] == 3
    assert beats[2]["dur_code"] == 1
    assert beats[2]["text"] == "C"
    assert beats[2]["notes"][0]["effects"]["bend"] is True

    # Beat 3: harmonic effect
    assert beats[3]["tuplet"] == 3
    assert beats[3]["notes"][0]["effects"]["harmonic"] is True
    assert beats[3]["notes"][0]["effects"]["harmonic_type"] == 1

    # Beat 4 & 5: rests
    assert beats[4]["rest"] is True
    assert beats[5]["rest"] is True


def test_gp5_and_midi_handle_empty_score() -> None:
    empty = Project(project_id="proj_empty", title="Empty Song")
    gp5_bytes = export_gp5(empty)
    parsed = _parse_gp5(gp5_bytes)
    assert parsed["measure_count"] == 1
    assert parsed["measures"][0][0]["rest"] is True

    midi_bytes = export_midi(empty)
    assert midi_bytes[:4] == b"MThd"
    assert b"MTrk" in midi_bytes


def test_export_midi_structure_and_tied_notes() -> None:
    project = _sample_project()
    midi_bytes = export_midi(project)

    assert midi_bytes[:4] == b"MThd"
    hdr_len, fmt, n_tracks, division = struct.unpack(">IHHH", midi_bytes[4:14])
    assert hdr_len == 6
    assert fmt == 1
    assert n_tracks == 2
    assert division == 960

    # Walk MTrk chunks
    pos = 14
    chunks: list[bytes] = []
    for _ in range(n_tracks):
        assert midi_bytes[pos : pos + 4] == b"MTrk"
        chunk_len = struct.unpack(">I", midi_bytes[pos + 4 : pos + 8])[0]
        chunks.append(midi_bytes[pos + 8 : pos + 8 + chunk_len])
        pos += 8 + chunk_len
    assert pos == len(midi_bytes)

    tempo_track, guitar_track = chunks
    assert b"\xff\x51\x03" in tempo_track  # Set Tempo
    assert b"\xff\x58\x04" in tempo_track  # Time Signature
    assert b"Em" in tempo_track  # Chord marker
    assert b"C" in tempo_track
    assert bytes((0xC0, 25)) in guitar_track  # Acoustic guitar program change
    # Pitch 40 on string 6 was tied across beats 0 and 1 -> should only trigger Note On ONCE
    note_on_40 = bytes((0x90, 40))
    assert guitar_track.count(note_on_40) == 1


def test_save_to_corpus_and_zip(tmp_path: Path) -> None:
    projects_dir = tmp_path / "projects"
    corpus_dir = tmp_path / "training_corpus"
    repo = ProjectRepository(projects_dir)
    project = _sample_project()
    repo.save(project)

    # Place dummy audio stems
    media_dir = repo.media_dir(project.project_id, create=True)
    (media_dir / "guitar.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    (media_dir / "full_mix.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    result = save_project_to_corpus(project, repo, corpus_dir)
    out_dir = Path(str(result["corpus_path"]))
    assert out_dir.is_dir()
    assert result["locked_note_count"] == 2

    expected_files = {
        "guitar.wav",
        "full_mix.wav",
        "beat_map.json",
        "verified_score.json",
        "verified_score.gp5",
        "metadata.json",
    }
    assert expected_files.issubset({p.name for p in out_dir.iterdir()})

    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["capo_fret"] == 2
    assert meta["tuning_name"] == "Drop D"
    assert meta["locked_note_count"] == 2
    assert meta["total_note_count"] == 6

    gp5_parsed = _parse_gp5((out_dir / "verified_score.gp5").read_bytes())
    assert gp5_parsed["tracks"][0]["capo_offset"] == 2

    zip_bytes = build_corpus_zip(project, repo)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        for fname in expected_files:
            assert f"{project.project_id}/{fname}" in names
