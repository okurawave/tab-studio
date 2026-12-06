"""Canonical data structures for ground truth, predictions, and benchmark cases."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

STANDARD_GUITAR_TUNING: tuple[int, ...] = (40, 45, 50, 55, 59, 64)
STANDARD_BASS_TUNING: tuple[int, ...] = (28, 33, 38, 43)


def open_midi_for_string(tuning_pitches: list[int] | tuple[int, ...], string_index: int) -> int:
    """Return open-string MIDI pitch where string_index=1 is the highest string."""
    string_count = len(tuning_pitches)
    if not 1 <= string_index <= string_count:
        raise ValueError(f"string_index {string_index} out of range 1..{string_count}")
    return int(tuning_pitches[string_count - string_index])


@dataclass(frozen=True)
class GroundTruthNote:
    """One ground-truth musical note with tablature assignment."""

    onset_ms: float
    offset_ms: float
    midi: int
    string: int | None = None
    fret: int | None = None
    voice: int = 0

    @property
    def duration_ms(self) -> float:
        return max(0.0, float(self.offset_ms) - float(self.onset_ms))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroundTruthNote:
        return cls(
            onset_ms=float(data["onset_ms"]),
            offset_ms=float(data["offset_ms"]),
            midi=int(data["midi"]),
            string=int(data["string"]) if data.get("string") is not None else None,
            fret=int(data["fret"]) if data.get("fret") is not None else None,
            voice=int(data.get("voice", 0)),
        )


@dataclass(frozen=True)
class ChordAnnotation:
    """One labeled chord span on the timeline."""

    symbol: str
    start_ms: float
    end_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChordAnnotation:
        return cls(
            symbol=str(data["symbol"]),
            start_ms=float(data["start_ms"]),
            end_ms=float(data["end_ms"]),
        )


@dataclass(frozen=True)
class VoicingGroup:
    """Group of simultaneous chord tones sharing an attack window."""

    group_id: str
    onset_ms: float
    midi_notes: tuple[int, ...]
    symbol: str | None = None
    end_onset_ms: float | None = None

    @property
    def window_start_ms(self) -> float:
        return float(self.onset_ms)

    @property
    def window_end_ms(self) -> float:
        return float(self.end_onset_ms if self.end_onset_ms is not None else self.onset_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "onset_ms": self.onset_ms,
            "end_onset_ms": self.end_onset_ms,
            "midi_notes": list(self.midi_notes),
            "symbol": self.symbol,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VoicingGroup:
        return cls(
            group_id=str(data["group_id"]),
            onset_ms=float(data["onset_ms"]),
            midi_notes=tuple(sorted(int(m) for m in data["midi_notes"])),
            symbol=str(data["symbol"]) if data.get("symbol") is not None else None,
            end_onset_ms=float(data["end_onset_ms"]) if data.get("end_onset_ms") is not None else None,
        )


def derive_voicing_groups(
    notes: list[GroundTruthNote],
    chords: list[ChordAnnotation] | None = None,
    strum_window_ms: float = 35.0,
) -> list[VoicingGroup]:
    """Cluster simultaneous notes (size >= 2) into chord voicing groups."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.onset_ms, n.midi))
    clusters: list[list[GroundTruthNote]] = []
    current: list[GroundTruthNote] = [ordered[0]]
    for note in ordered[1:]:
        if note.onset_ms - current[0].onset_ms <= strum_window_ms:
            current.append(note)
        else:
            clusters.append(current)
            current = [note]
    clusters.append(current)

    chord_spans = chords or []
    groups: list[VoicingGroup] = []
    for cluster in clusters:
        unique_pitches = tuple(sorted({note.midi for note in cluster}))
        if len(unique_pitches) < 2:
            continue
        start_onset = min(note.onset_ms for note in cluster)
        end_onset = max(note.onset_ms for note in cluster)
        symbol: str | None = None
        for span in chord_spans:
            if span.start_ms - 25.0 <= start_onset < span.end_ms + 25.0:
                symbol = span.symbol
                break
        groups.append(
            VoicingGroup(
                group_id=f"vg-{len(groups) + 1:03d}",
                onset_ms=start_onset,
                end_onset_ms=end_onset,
                midi_notes=unique_pitches,
                symbol=symbol,
            )
        )
    return groups


@dataclass
class GroundTruthAnnotation:
    """Complete structured ground-truth annotation for a benchmark case."""

    case_id: str
    description: str
    bpm: float
    beats_ms: list[float]
    duration_ms: float
    sample_rate: int = 44100
    instrument_kind: str = "Guitar"
    tuning_pitches: list[int] = field(default_factory=lambda: list(STANDARD_GUITAR_TUNING))
    time_signature: tuple[int, int] = (4, 4)
    notes: list[GroundTruthNote] = field(default_factory=list)
    chords: list[ChordAnnotation] = field(default_factory=list)
    voicing_groups: list[VoicingGroup] = field(default_factory=list)
    seed: int | None = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "description": self.description,
            "bpm": self.bpm,
            "beats_ms": list(self.beats_ms),
            "duration_ms": self.duration_ms,
            "sample_rate": self.sample_rate,
            "instrument_kind": self.instrument_kind,
            "tuning_pitches": list(self.tuning_pitches),
            "time_signature": list(self.time_signature),
            "notes": [note.to_dict() for note in self.notes],
            "chords": [chord.to_dict() for chord in self.chords],
            "voicing_groups": [group.to_dict() for group in self.voicing_groups],
            "seed": self.seed,
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GroundTruthAnnotation:
        notes = [GroundTruthNote.from_dict(item) for item in data.get("notes", [])]
        chords = [ChordAnnotation.from_dict(item) for item in data.get("chords", [])]
        raw_groups = data.get("voicing_groups")
        if raw_groups is not None:
            voicing_groups = [VoicingGroup.from_dict(item) for item in raw_groups]
        else:
            voicing_groups = derive_voicing_groups(notes, chords)
        ts_raw = data.get("time_signature", [4, 4])
        time_signature = (int(ts_raw[0]), int(ts_raw[1]))
        return cls(
            case_id=str(data["case_id"]),
            description=str(data.get("description", "")),
            bpm=float(data["bpm"]),
            beats_ms=[float(b) for b in data.get("beats_ms", [])],
            duration_ms=float(data["duration_ms"]),
            sample_rate=int(data.get("sample_rate", 44100)),
            instrument_kind=str(data.get("instrument_kind", "Guitar")),
            tuning_pitches=[int(p) for p in data.get("tuning_pitches", list(STANDARD_GUITAR_TUNING))],
            time_signature=time_signature,
            notes=notes,
            chords=chords,
            voicing_groups=voicing_groups,
            seed=int(data["seed"]) if data.get("seed") is not None else None,
            tags=[str(t) for t in data.get("tags", [])],
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class PredictedNote:
    """One predicted note parsed from raw API JSON, MIDI, or GP5."""

    onset_ms: float
    offset_ms: float
    midi: int
    string: int | None = None
    fret: int | None = None
    velocity: int = 100
    confidence: float = 1.0
    voice: int = 0

    @property
    def duration_ms(self) -> float:
        return max(0.0, float(self.offset_ms) - float(self.onset_ms))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PredictedTrack:
    """Normalized prediction representation shared by raw, MIDI, and GP5 layers."""

    layer: str
    track_name: str
    instrument_kind: str
    bpm: float | None
    beats_ms: list[float]
    notes: list[PredictedNote]
    chords: list[ChordAnnotation] = field(default_factory=list)
    has_fingering: bool = True
    fingering_unavailable_reason: str | None = None
    time_origin_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkCase:
    """One runnable (or skipped) benchmark case pairing audio with ground truth."""

    case_id: str
    ground_truth: GroundTruthAnnotation
    audio_path: Path | None
    audio_mime_type: str = "audio/wav"
    status: str = "ready"
    skip_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
