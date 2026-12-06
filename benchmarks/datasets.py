"""Extensible dataset loader interfaces for synthetic, JSON, and GuitarSet/JAMS datasets."""

from __future__ import annotations

import json
import mimetypes
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from benchmarks.cases import STANDARD_CASE_IDS, generate_standard_case
from benchmarks.schema import (
    STANDARD_GUITAR_TUNING,
    BenchmarkCase,
    ChordAnnotation,
    GroundTruthAnnotation,
    GroundTruthNote,
    derive_voicing_groups,
    open_midi_for_string,
)

AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".m4a", ".mp3", ".aac", ".aiff")


class DatasetLoader(ABC):
    """Abstract dataset loader interface for synthetic and real-performance benchmarks."""

    @abstractmethod
    def load(self, work_dir: Path) -> list[BenchmarkCase]:
        """Return ordered benchmark cases ready for evaluation."""


class SyntheticSuiteLoader(DatasetLoader):
    """Deterministic generator for the standard 6-case Tab Studio benchmark suite."""

    def __init__(
        self,
        case_ids: list[str] | None = None,
        *,
        seed_offset: int = 0,
        youtube_codec: str = "opus",
        youtube_bitrate: str = "96k",
    ) -> None:
        self.case_ids = list(case_ids) if case_ids else list(STANDARD_CASE_IDS)
        self.seed_offset = seed_offset
        self.youtube_codec = youtube_codec
        self.youtube_bitrate = youtube_bitrate

    def load(self, work_dir: Path) -> list[BenchmarkCase]:
        audio_dir = work_dir / "audio"
        cases: list[BenchmarkCase] = []
        for case_id in self.case_ids:
            cases.append(
                generate_standard_case(
                    case_id,
                    audio_dir,
                    seed_offset=self.seed_offset,
                    youtube_codec=self.youtube_codec,
                    youtube_bitrate=self.youtube_bitrate,
                )
            )
        return cases


class JsonDatasetLoader(DatasetLoader):
    """Load WAV/audio + canonical ground-truth JSON pairs from a directory.

    Supports either:
    - A ``manifest.json`` listing ``[{"audio": "...", "annotation": "...", "case_id": "..."}]``
    - Direct pairing of ``<stem>.json`` with ``<stem>.<audio_ext>`` in ``dataset_dir``.
    """

    def __init__(self, dataset_dir: Path, case_ids: list[str] | None = None) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.case_ids = set(case_ids) if case_ids else None

    def load(self, work_dir: Path) -> list[BenchmarkCase]:
        del work_dir
        manifest_path = self.dataset_dir / "manifest.json"
        pairs: list[tuple[Path, Path]] = []
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = manifest.get("cases", manifest) if isinstance(manifest, dict) else manifest
            for entry in entries:
                ann_path = (self.dataset_dir / entry["annotation"]).resolve()
                audio_path = (self.dataset_dir / entry["audio"]).resolve()
                pairs.append((audio_path, ann_path))
        else:
            for ann_path in sorted(self.dataset_dir.glob("*.json")):
                if ann_path.name == "manifest.json":
                    continue
                audio_path = _find_matching_audio(ann_path)
                if audio_path is not None:
                    pairs.append((audio_path, ann_path))

        cases: list[BenchmarkCase] = []
        for audio_path, ann_path in pairs:
            payload = json.loads(ann_path.read_text(encoding="utf-8"))
            gt = GroundTruthAnnotation.from_dict(payload)
            if self.case_ids is not None and gt.case_id not in self.case_ids:
                continue
            mime = mimetypes.guess_type(str(audio_path))[0] or "audio/wav"
            if not audio_path.is_file():
                cases.append(
                    BenchmarkCase(
                        case_id=gt.case_id,
                        ground_truth=gt,
                        audio_path=None,
                        audio_mime_type=mime,
                        status="skipped",
                        skip_reason=f"Audio file not found: {audio_path}",
                    )
                )
                continue
            cases.append(
                BenchmarkCase(
                    case_id=gt.case_id,
                    ground_truth=gt,
                    audio_path=audio_path,
                    audio_mime_type=mime,
                    status="ready",
                    metadata={"annotation_path": str(ann_path)},
                )
            )
        return cases


class JamsDatasetLoader(DatasetLoader):
    """Load GuitarSet-style WAV + JAMS annotation datasets without external dependencies.

    GuitarSet stores up to 6 ``note_midi`` annotation blocks (one per string, indexed
    ``data_source`` ``"0"`` = low E string 6 through ``"5"`` = high E string 1), plus
    ``beat``, ``tempo``, and ``chord`` annotations.
    """

    def __init__(
        self,
        dataset_dir: Path,
        case_ids: list[str] | None = None,
        *,
        tuning_pitches: list[int] | tuple[int, ...] = STANDARD_GUITAR_TUNING,
        audio_dir: Path | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.audio_dir = Path(audio_dir) if audio_dir is not None else self.dataset_dir
        self.case_ids = set(case_ids) if case_ids else None
        self.tuning_pitches = list(tuning_pitches)

    def load(self, work_dir: Path) -> list[BenchmarkCase]:
        del work_dir
        cases: list[BenchmarkCase] = []
        for jams_path in sorted(self.dataset_dir.glob("*.jams")):
            case_id = jams_path.stem
            if self.case_ids is not None and case_id not in self.case_ids:
                continue
            jams_data = json.loads(jams_path.read_text(encoding="utf-8"))
            audio_path = _find_matching_audio(jams_path, search_dir=self.audio_dir)
            gt = parse_jams_annotation(
                jams_data,
                case_id=case_id,
                tuning_pitches=self.tuning_pitches,
                audio_path=audio_path,
            )
            if audio_path is None or not audio_path.is_file():
                cases.append(
                    BenchmarkCase(
                        case_id=case_id,
                        ground_truth=gt,
                        audio_path=None,
                        audio_mime_type="audio/wav",
                        status="skipped",
                        skip_reason=f"Matching audio file for '{jams_path.name}' was not found in {self.audio_dir}.",
                    )
                )
                continue
            mime = mimetypes.guess_type(str(audio_path))[0] or "audio/wav"
            cases.append(
                BenchmarkCase(
                    case_id=case_id,
                    ground_truth=gt,
                    audio_path=audio_path,
                    audio_mime_type=mime,
                    status="ready",
                    metadata={"jams_path": str(jams_path)},
                )
            )
        return cases


def parse_jams_annotation(
    jams_data: dict[str, Any],
    *,
    case_id: str,
    tuning_pitches: list[int] | tuple[int, ...] = STANDARD_GUITAR_TUNING,
    audio_path: Path | None = None,
) -> GroundTruthAnnotation:
    """Convert a JAMS (e.g. GuitarSet) dictionary into ``GroundTruthAnnotation``."""
    file_meta = jams_data.get("file_metadata") or {}
    duration_s = float(file_meta.get("duration") or 0.0)
    sample_rate = 44100
    if audio_path is not None and audio_path.is_file() and audio_path.suffix.lower() == ".wav":
        with wave.open(str(audio_path), "rb") as handle:
            sample_rate = int(handle.getframerate())
            if duration_s <= 0.0:
                duration_s = handle.getnframes() / float(sample_rate)

    annotations = jams_data.get("annotations") or []
    tuning = list(tuning_pitches)
    string_count = len(tuning)

    notes: list[GroundTruthNote] = []
    beats_ms: list[float] = []
    chords: list[ChordAnnotation] = []
    bpm: float | None = None

    note_blocks = [ann for ann in annotations if ann.get("namespace") == "note_midi"]
    for block_idx, ann in enumerate(note_blocks):
        meta = ann.get("annotation_metadata") or {}
        data_source = str(meta.get("data_source", "")).strip()
        string_idx: int | None = None
        if data_source.isdigit():
            # GuitarSet data_source: "0" is low E (string 6), "5" is high E (string 1).
            ds = int(data_source)
            if 0 <= ds < string_count:
                string_idx = string_count - ds
        elif len(note_blocks) == string_count:
            string_idx = string_count - block_idx

        for obs in ann.get("data") or []:
            onset_ms = float(obs["time"]) * 1000.0
            dur_ms = max(0.0, float(obs.get("duration", 0.0)) * 1000.0)
            midi_val = int(round(float(obs["value"])))
            fret: int | None = None
            if string_idx is not None:
                open_midi = open_midi_for_string(tuning, string_idx)
                candidate_fret = midi_val - open_midi
                if 0 <= candidate_fret <= 24:
                    fret = candidate_fret
            notes.append(
                GroundTruthNote(
                    onset_ms=round(onset_ms, 4),
                    offset_ms=round(onset_ms + dur_ms, 4),
                    midi=midi_val,
                    string=string_idx,
                    fret=fret,
                    voice=0,
                )
            )

    for ann in annotations:
        namespace = ann.get("namespace")
        if namespace in {"beat", "beat_position"} and not beats_ms:
            beats_ms = sorted(round(float(obs["time"]) * 1000.0, 4) for obs in (ann.get("data") or []))
        elif namespace == "tempo" and bpm is None:
            data = ann.get("data") or []
            if data:
                bpm = float(data[0]["value"])
        elif namespace in {"chord", "chord_harte"} and not chords:
            for obs in ann.get("data") or []:
                start_ms = float(obs["time"]) * 1000.0
                end_ms = start_ms + max(0.0, float(obs.get("duration", 0.0)) * 1000.0)
                symbol = str(obs["value"])
                if symbol and symbol.upper() != "N":
                    chords.append(ChordAnnotation(symbol=symbol, start_ms=round(start_ms, 4), end_ms=round(end_ms, 4)))

    notes.sort(key=lambda n: (n.onset_ms, n.midi))
    if bpm is None:
        if len(beats_ms) >= 2:
            intervals = [beats_ms[i + 1] - beats_ms[i] for i in range(len(beats_ms) - 1) if beats_ms[i + 1] > beats_ms[i]]
            if intervals:
                median_interval = sorted(intervals)[len(intervals) // 2]
                bpm = 60_000.0 / median_interval if median_interval > 0 else 120.0
        if bpm is None:
            bpm = 120.0

    if duration_s <= 0.0:
        max_ms = max((n.offset_ms for n in notes), default=1000.0)
        duration_s = max_ms / 1000.0

    voicing_groups = derive_voicing_groups(notes, chords, strum_window_ms=35.0)
    title = str(file_meta.get("title") or case_id)
    return GroundTruthAnnotation(
        case_id=case_id,
        description=f"JAMS dataset track: {title}",
        bpm=round(float(bpm), 4),
        beats_ms=beats_ms,
        duration_ms=round(duration_s * 1000.0, 4),
        sample_rate=sample_rate,
        instrument_kind="Guitar",
        tuning_pitches=tuning,
        notes=notes,
        chords=chords,
        voicing_groups=voicing_groups,
        tags=["jams", "real-audio"],
        metadata={"jams_title": title, "artist": file_meta.get("artist", "")},
    )


def load_dataset(
    source: str = "synthetic",
    *,
    dataset_format: str = "auto",
    case_ids: list[str] | None = None,
    seed_offset: int = 0,
    youtube_codec: str = "opus",
    youtube_bitrate: str = "96k",
) -> DatasetLoader:
    """Resolve a CLI ``--dataset`` specification into a concrete ``DatasetLoader``."""
    fmt = dataset_format.lower().strip()
    if fmt == "synthetic" or (fmt == "auto" and source.lower().strip() == "synthetic"):
        return SyntheticSuiteLoader(
            case_ids=case_ids,
            seed_offset=seed_offset,
            youtube_codec=youtube_codec,
            youtube_bitrate=youtube_bitrate,
        )

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")

    if fmt == "jams":
        return JamsDatasetLoader(path, case_ids=case_ids)
    if fmt == "json":
        return JsonDatasetLoader(path, case_ids=case_ids)
    if fmt == "auto":
        if list(path.glob("*.jams")):
            return JamsDatasetLoader(path, case_ids=case_ids)
        return JsonDatasetLoader(path, case_ids=case_ids)

    raise ValueError(f"Unsupported dataset format '{dataset_format}'. Expected auto, synthetic, json, or jams.")


def _find_matching_audio(annotation_path: Path, search_dir: Path | None = None) -> Path | None:
    folder = search_dir or annotation_path.parent
    stem = annotation_path.stem
    for suffix in AUDIO_SUFFIXES:
        candidate = folder / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    # GuitarSet naming: <track>.jams often pairs with <track>_mix.wav or <track>_mic.wav.
    for extra in ("_mix", "_mic", "_hex_cln"):
        for suffix in AUDIO_SUFFIXES:
            candidate = folder / f"{stem}{extra}{suffix}"
            if candidate.is_file():
                return candidate
    return None
