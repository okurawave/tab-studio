from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from app.domain.ids import new_id
from app.domain.models import (
    BeatMarker,
    ChordSpan,
    HypothesisCandidate,
    HypothesisSource,
    HypothesisTargetType,
    Project,
    ReviewStatus,
    Section,
    SectionKind,
    TempoPoint,
    TimeSignaturePoint,
    TimelineSync,
    Track,
    TranscriptionHypothesis,
)
from app.engines.dsp import NOTE_NAMES, ensure_stereo
from app.engines.optional_imports import optional_module

MIN_BPM = 70.0
MAX_BPM = 180.0


@dataclass
class ChordDraft:
    symbol: str
    start_ms: float
    end_ms: float
    confidence: float


@dataclass
class SectionDraft:
    kind: SectionKind
    label: str
    start_ms: float
    end_ms: float


@dataclass
class RhythmDraft:
    bpm: float
    beat_times_s: list[float]
    numerator: int
    denominator: int
    chords: list[ChordDraft] = field(default_factory=list)
    sections: list[SectionDraft] = field(default_factory=list)
    tempo_confidence: float = 0.5
    engine_name: str = "autocorrelation-chroma"


def analyze_rhythm(audio: np.ndarray, sample_rate: int) -> RhythmDraft:
    stereo = ensure_stereo(audio)
    mono = stereo.mean(axis=1).astype(np.float32)
    duration_s = len(mono) / sample_rate
    if duration_s < 0.4 or float(np.max(np.abs(mono))) < 1e-6:
        return _fallback(duration_s)
    librosa = optional_module("librosa")
    engine_name = "autocorrelation-chroma"
    if librosa is not None:
        tracked = _track_beats_librosa(librosa, mono, sample_rate, duration_s)
        if tracked is not None:
            bpm, beat_times, confidence = tracked
            engine_name = "librosa-beat-chroma"
        else:
            envelope, frame_rate = _onset_envelope(mono, sample_rate)
            if len(envelope) < 8:
                return _fallback(duration_s)
            bpm, beat_times, confidence = _track_beats(envelope, frame_rate, duration_s)
    else:
        envelope, frame_rate = _onset_envelope(mono, sample_rate)
        if len(envelope) < 8:
            return _fallback(duration_s)
        bpm, beat_times, confidence = _track_beats(envelope, frame_rate, duration_s)
    numerator, denominator = _time_signature(mono, sample_rate, beat_times)
    chords = _estimate_chords(mono, sample_rate, beat_times, numerator, duration_s)
    sections = _estimate_sections(mono, sample_rate, beat_times, numerator, duration_s)
    return RhythmDraft(
        bpm=bpm,
        beat_times_s=beat_times,
        numerator=numerator,
        denominator=denominator,
        chords=chords,
        sections=sections,
        tempo_confidence=confidence,
        engine_name=engine_name,
    )


def apply_rhythm(project: Project, audio: np.ndarray, sample_rate: int) -> str:
    draft = analyze_rhythm(audio, sample_rate)
    _write_timeline(project, draft)
    _replace_beat_hypotheses(project, draft)
    return draft.engine_name


def adjust_beat_grid(
    project: Project,
    tempo_multiplier: float | None = None,
    first_beat_offset_ms: float | None = None,
    numerator: int | None = None,
    denominator: int | None = None,
) -> None:
    """Rebuild tick positions and the beat grid. onset_ms and duration_ms stay untouched."""
    sync = project.timeline_sync
    current_bpm = sync.tempo_map[0].bpm if sync.tempo_map else 120.0
    multiplier = tempo_multiplier if tempo_multiplier and tempo_multiplier > 0 else 1.0
    new_bpm = float(current_bpm) * float(multiplier)
    if first_beat_offset_ms is None:
        origin = float(sync.beat_markers[0].real_time_ms) if sync.beat_markers else 0.0
        if sync.tempo_map:
            origin = float(sync.tempo_map[0].real_time_ms)
    else:
        origin = float(first_beat_offset_ms)
    current_num = sync.time_signature_map[0].numerator if sync.time_signature_map else 4
    current_den = sync.time_signature_map[0].denominator if sync.time_signature_map else 4
    new_num = numerator or current_num
    new_den = denominator or current_den
    duration_ms = float(project.media_asset.duration_ms)
    beat_ms = 60000.0 / new_bpm
    markers: list[BeatMarker] = []
    beat_time = origin
    beat_index = 0
    if beat_time > 0:
        beat_time = origin
    while beat_time < -beat_ms:
        beat_time += beat_ms
        beat_index += 1
    guard = 0
    while beat_time <= duration_ms + 1e-6 and guard < 10000:
        if beat_time >= -1e-3:
            markers.append(
                BeatMarker(
                    real_time_ms=0.0 if abs(beat_time) < 1e-3 else beat_time,
                    beat_index=beat_index,
                    is_user_locked=False,
                )
            )
        beat_time += beat_ms
        beat_index += 1
        guard += 1
    if not markers:
        markers.append(BeatMarker(real_time_ms=0.0, beat_index=0, is_user_locked=False))
    sync.ppq = sync.ppq or 480
    sync.tempo_map = [TempoPoint(real_time_ms=origin, musical_tick=0, bpm=new_bpm)]
    sync.time_signature_map = [
        TimeSignaturePoint(measure_index=0, numerator=new_num, denominator=new_den)
    ]
    sync.beat_markers = markers
    _retime_events(project, origin, new_bpm, new_num, new_den)


def ms_to_tick(ms: float, sync: TimelineSync) -> int:
    points = sync.tempo_map
    if not points:
        beat_ms = 60000.0 / 120.0
        return int(round(ms / beat_ms * sync.ppq))
    point = points[0]
    for candidate in points:
        if candidate.real_time_ms <= ms + 1e-6:
            point = candidate
        else:
            break
    beat_ms = 60000.0 / point.bpm if point.bpm else 500.0
    delta = (ms - point.real_time_ms) / beat_ms * sync.ppq
    return int(round(point.musical_tick + delta))


def duration_to_ticks(duration_ms: float, sync: TimelineSync, onset_ms: float) -> int:
    points = sync.tempo_map or [TempoPoint(real_time_ms=0, musical_tick=0, bpm=120)]
    point = points[0]
    for candidate in points:
        if candidate.real_time_ms <= onset_ms + 1e-6:
            point = candidate
        else:
            break
    beat_ms = 60000.0 / point.bpm if point.bpm else 500.0
    return max(1, int(round(duration_ms / beat_ms * sync.ppq)))


def _write_timeline(project: Project, draft: RhythmDraft) -> None:
    duration_ms = float(project.media_asset.duration_ms) or (
        (draft.beat_times_s[-1] * 1000.0) if draft.beat_times_s else 1000.0
    )
    origin_ms = draft.beat_times_s[0] * 1000.0 if draft.beat_times_s else 0.0
    sync = project.timeline_sync
    sync.ppq = sync.ppq or 480
    sync.tempo_map = [TempoPoint(real_time_ms=origin_ms, musical_tick=0, bpm=draft.bpm)]
    sync.time_signature_map = [
        TimeSignaturePoint(measure_index=0, numerator=draft.numerator, denominator=draft.denominator)
    ]
    sync.beat_markers = [
        BeatMarker(real_time_ms=time_s * 1000.0, beat_index=index, is_user_locked=False)
        for index, time_s in enumerate(draft.beat_times_s)
    ]
    sync.chords = []
    for chord in draft.chords:
        sync.chords.append(
            ChordSpan(
                chord_id=new_id(),
                symbol=chord.symbol,
                start_ms=chord.start_ms,
                end_ms=chord.end_ms,
                start_tick=ms_to_tick(chord.start_ms, sync),
                end_tick=ms_to_tick(chord.end_ms, sync),
                confidence=max(0.0, min(1.0, chord.confidence)),
                review_status=ReviewStatus.AUTO_ESTIMATED
                if chord.confidence >= 0.55
                else ReviewStatus.NEEDS_REVIEW,
            )
        )
    sync.sections = []
    ticks_per_measure = int(round(sync.ppq * draft.numerator * 4 / draft.denominator))
    for section in draft.sections:
        start_tick = ms_to_tick(section.start_ms, sync)
        end_tick = ms_to_tick(section.end_ms, sync)
        start_measure = max(0, start_tick // ticks_per_measure) if ticks_per_measure else 0
        end_measure = max(start_measure, (max(end_tick, start_tick + 1) - 1) // ticks_per_measure) if ticks_per_measure else 0
        sync.sections.append(
            Section(
                section_id=new_id(),
                kind=section.kind,
                label=section.label,
                start_ms=section.start_ms,
                end_ms=min(section.end_ms, duration_ms),
                start_measure=start_measure,
                end_measure=end_measure,
            )
        )
    if not sync.sections:
        sync.sections.append(
            Section(
                section_id=new_id(),
                kind=SectionKind.VERSE,
                label="Section 1",
                start_ms=0.0,
                end_ms=duration_ms,
                start_measure=0,
                end_measure=0,
            )
        )


def _retime_events(project: Project, origin_ms: float, bpm: float, numerator: int, denominator: int) -> None:
    sync = project.timeline_sync
    beat_ms = 60000.0 / bpm
    ticks_per_measure = int(round(sync.ppq * numerator * 4 / denominator))

    def to_tick(ms: float) -> int:
        return int(round((ms - origin_ms) / beat_ms * sync.ppq))

    for track in project.tracks:
        for event in track.events:
            event.onset_tick = to_tick(event.onset_ms)
            event.duration_tick = max(1, int(round(event.duration_ms / beat_ms * sync.ppq)))
    for chord in sync.chords:
        chord.start_tick = to_tick(chord.start_ms)
        chord.end_tick = to_tick(chord.end_ms)
    for section in sync.sections:
        start_tick = to_tick(section.start_ms)
        end_tick = to_tick(section.end_ms)
        section.start_measure = max(0, start_tick // ticks_per_measure) if ticks_per_measure else 0
        section.end_measure = (
            max(section.start_measure, (max(end_tick, start_tick + 1) - 1) // ticks_per_measure)
            if ticks_per_measure
            else section.start_measure
        )


def _replace_beat_hypotheses(project: Project, draft: RhythmDraft) -> None:
    project.hypotheses = [
        item for item in project.hypotheses if item.target_type != HypothesisTargetType.BEAT_GRID
    ]
    candidates = []
    options = [
        (draft.bpm, 1.0, draft.tempo_confidence),
        (draft.bpm / 2, 0.5, draft.tempo_confidence * 0.55),
        (draft.bpm * 2, 2.0, draft.tempo_confidence * 0.45),
    ]
    selected = None
    for bpm, multiplier, confidence in options:
        if bpm < 40 or bpm > 280:
            continue
        candidate_id = new_id()
        if multiplier == 1.0:
            selected = candidate_id
        candidates.append(
            HypothesisCandidate(
                candidate_id=candidate_id,
                label=f"{bpm:.1f} BPM",
                payload={"bpm": round(bpm, 3), "tempoMultiplier": multiplier},
                confidence=max(0.05, min(1.0, confidence)),
                source=HypothesisSource.AUDIO,
            )
        )
    if candidates:
        project.hypotheses.append(
            TranscriptionHypothesis(
                hypothesis_id=new_id(),
                target_type=HypothesisTargetType.BEAT_GRID,
                target_id=project.project_id,
                selected_candidate_id=selected or candidates[0].candidate_id,
                candidates=candidates,
            )
        )


def _fallback(duration_s: float) -> RhythmDraft:
    bpm = 120.0
    beat_s = 60.0 / bpm
    times = []
    cursor = 0.0
    while cursor < max(duration_s, beat_s) - 0.01:
        times.append(cursor)
        cursor += beat_s
    if not times:
        times = [0.0]
    return RhythmDraft(
        bpm=bpm,
        beat_times_s=times,
        numerator=4,
        denominator=4,
        sections=[SectionDraft(SectionKind.VERSE, "Section 1", 0.0, max(duration_s, 0.1) * 1000.0)],
        tempo_confidence=0.3,
    )


def _onset_envelope(mono: np.ndarray, sample_rate: int, hop: int = 512) -> tuple[np.ndarray, float]:
    low = signal.sosfilt(signal.butter(2, 180.0, btype="lowpass", fs=sample_rate, output="sos"), mono)
    nperseg = 1024
    _, _, low_spectrum = signal.stft(low, fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop, boundary="zeros")
    _, _, full_spectrum = signal.stft(mono, fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop, boundary="zeros")
    low_flux = _spectral_flux(np.abs(low_spectrum))
    full_flux = _spectral_flux(np.abs(full_spectrum))
    count = min(len(low_flux), len(full_flux))
    envelope = low_flux[:count] * 0.8 + full_flux[:count] * 0.2
    peak = float(np.max(envelope)) if envelope.size else 0.0
    if peak > 0:
        envelope = envelope / peak
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    envelope = np.convolve(envelope, kernel, mode="same")
    return envelope.astype(np.float32), sample_rate / hop


def _spectral_flux(magnitude: np.ndarray) -> np.ndarray:
    if magnitude.shape[1] < 2:
        return np.zeros(magnitude.shape[1], dtype=np.float32)
    delta = np.diff(magnitude, axis=1, prepend=magnitude[:, :1])
    delta = np.maximum(delta, 0.0)
    return delta.mean(axis=0).astype(np.float32)


def _track_beats_librosa(
    librosa,
    mono: np.ndarray,
    sample_rate: int,
    duration_s: float,
) -> tuple[float, list[float], float] | None:
    hop = 512
    try:
        onset_env = librosa.onset.onset_strength(y=mono, sr=sample_rate, hop_length=hop)
        if onset_env.size < 8 or float(np.max(onset_env)) <= 1e-8:
            return None
        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sample_rate,
            hop_length=hop,
            start_bpm=120.0,
        )
        raw_bpm = float(np.atleast_1d(tempo)[0])
        if not np.isfinite(raw_bpm) or raw_bpm <= 0:
            return None
        while raw_bpm < MIN_BPM and raw_bpm * 2 <= MAX_BPM:
            raw_bpm *= 2.0
        while raw_bpm > MAX_BPM and raw_bpm / 2 >= MIN_BPM:
            raw_bpm /= 2.0
        bpm = float(np.clip(raw_bpm, MIN_BPM, MAX_BPM))
        frame_rate = sample_rate / hop
        norm_env = onset_env / (float(np.max(onset_env)) + 1e-8)
        alignment = _alignment_score(norm_env.astype(np.float32), frame_rate, bpm)
        beat_s = 60.0 / bpm
        beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate, hop_length=hop).tolist()
        if beat_times:
            first = float(beat_times[0])
            while first > beat_s * 0.55:
                first -= beat_s
            while first < -1e-6:
                first += beat_s
        else:
            phase = _best_phase(norm_env.astype(np.float32), frame_rate * beat_s)
            first = phase / frame_rate
            while first > beat_s * 0.55:
                first -= beat_s
        times: list[float] = []
        cursor = first
        while cursor < duration_s - 0.02:
            times.append(0.0 if cursor < 1e-3 else float(cursor))
            cursor += beat_s
        if not times:
            times = [0.0]
        confidence = max(0.25, min(0.98, alignment))
        return bpm, times, confidence
    except Exception:
        return None


def _track_beats(envelope: np.ndarray, frame_rate: float, duration_s: float) -> tuple[float, list[float], float]:
    centered = envelope - float(np.mean(envelope))
    correlation = np.correlate(centered, centered, mode="full")
    correlation = correlation[len(correlation) // 2 :]
    min_lag = max(2, int(np.floor(frame_rate * 60.0 / MAX_BPM)))
    max_lag = min(len(correlation) - 2, int(np.ceil(frame_rate * 60.0 / MIN_BPM)))
    best_bpm = 120.0
    best_score = -1e18
    for lag in range(min_lag, max_lag + 1):
        val = float(correlation[lag])
        if val < correlation[lag - 1] or val < correlation[lag + 1]:
            continue
        denom = float(correlation[lag - 1] - 2.0 * val + correlation[lag + 1])
        delta = 0.5 * float(correlation[lag - 1] - correlation[lag + 1]) / denom if abs(denom) > 1e-12 else 0.0
        refined_lag = lag + float(np.clip(delta, -0.5, 0.5))
        bpm = float(frame_rate * 60.0 / refined_lag)
        if bpm < MIN_BPM or bpm > MAX_BPM:
            continue
        score = val * (1.08 if 95.0 <= bpm <= 145.0 else 1.0)
        if score > best_score:
            best_score = score
            best_bpm = bpm
    if best_score == -1e18 and max_lag >= min_lag:
        fallback_lag = min_lag + int(np.argmax(correlation[min_lag : max_lag + 1]))
        best_bpm = float(np.clip(frame_rate * 60.0 / max(fallback_lag, 1), MIN_BPM, MAX_BPM))
    candidates = [best_bpm]
    if best_bpm / 2 >= MIN_BPM:
        candidates.append(best_bpm / 2)
    if best_bpm * 2 <= MAX_BPM:
        candidates.append(best_bpm * 2)
    scored = [(bpm, _alignment_score(envelope, frame_rate, bpm)) for bpm in candidates]
    scored.sort(key=lambda item: item[1] * (1.1 if 95.0 <= item[0] <= 145.0 else 1.0), reverse=True)
    chosen, alignment = scored[0]
    period = frame_rate * 60.0 / chosen
    phase = _best_phase(envelope, period)
    beat_s = 60.0 / chosen
    first = phase / frame_rate
    while first > beat_s * 0.55:
        first -= beat_s
    while first < -1e-6:
        first += beat_s
    times: list[float] = []
    cursor = first
    while cursor < duration_s - 0.02:
        times.append(0.0 if cursor < 1e-3 else cursor)
        cursor += beat_s
    if not times:
        times = [0.0]
    confidence = max(0.2, min(0.98, alignment))
    return chosen, times, confidence


def _alignment_score(envelope: np.ndarray, frame_rate: float, bpm: float) -> float:
    period = frame_rate * 60.0 / bpm
    if period < 2:
        return 0.0
    phase = _best_phase(envelope, period)
    return _phase_energy(envelope, period, phase)


def _best_phase(envelope: np.ndarray, period: float) -> int:
    period_frames = max(2, int(round(period)))
    best_phase = 0
    best_energy = -1.0
    for phase in range(period_frames):
        energy = _phase_energy(envelope, period, phase)
        if energy > best_energy:
            best_energy = energy
            best_phase = phase
    return best_phase


def _phase_energy(envelope: np.ndarray, period: float, phase: int) -> float:
    positions = []
    cursor = float(phase)
    while cursor < len(envelope):
        positions.append(int(cursor))
        cursor += period
    if len(positions) < 2:
        return 0.0
    values = envelope[np.clip(positions, 0, len(envelope) - 1)]
    return float(np.mean(values))


def _time_signature(mono: np.ndarray, sample_rate: int, beat_times: list[float]) -> tuple[int, int]:
    if len(beat_times) < 6:
        return 4, 4
    low = signal.sosfilt(signal.butter(2, 180.0, btype="lowpass", fs=sample_rate, output="sos"), mono)
    window_samples = max(1, int(0.08 * sample_rate))
    energies: list[float] = []
    for beat in beat_times:
        start = max(0, int(round(beat * sample_rate)))
        segment = low[start : start + window_samples]
        energies.append(float(np.sqrt(np.mean(segment * segment))) if segment.size else 0.0)

    def accent(step: int) -> float:
        picked = energies[::step]
        return float(np.mean(picked)) if picked else 0.0

    score_4 = accent(4)
    score_3 = accent(3)
    if score_3 > score_4 * 1.15:
        return 3, 4
    return 4, 4


def _estimate_chords(
    mono: np.ndarray,
    sample_rate: int,
    beat_times: list[float],
    numerator: int,
    duration_s: float,
) -> list[ChordDraft]:
    chroma, times = _chroma(mono, sample_rate)
    if chroma.size == 0 or not beat_times:
        return []
    boundaries = list(beat_times)
    if boundaries[-1] < duration_s:
        boundaries.append(duration_s)
    chords: list[ChordDraft] = []
    measure = 0
    while measure * numerator < len(beat_times):
        start = beat_times[measure * numerator]
        next_index = (measure + 1) * numerator
        end = beat_times[next_index] if next_index < len(beat_times) else duration_s
        symbol, confidence = _match_chord(chroma, times, start, end)
        chords.append(ChordDraft(symbol, start * 1000.0, end * 1000.0, confidence))
        measure += 1
    return chords


def _estimate_sections(
    mono: np.ndarray,
    sample_rate: int,
    beat_times: list[float],
    numerator: int,
    duration_s: float,
) -> list[SectionDraft]:
    chroma, times = _chroma(mono, sample_rate)
    measure_count = max(1, int(np.ceil(len(beat_times) / max(numerator, 1))))
    if measure_count < 4 or chroma.size == 0:
        return [SectionDraft(SectionKind.VERSE, "Verse", 0.0, duration_s * 1000.0)]
    vectors = []
    for measure in range(measure_count):
        start_index = measure * numerator
        if start_index >= len(beat_times):
            break
        start = beat_times[start_index]
        end_index = min(len(beat_times) - 1, start_index + numerator)
        end = beat_times[end_index] if end_index != start_index else duration_s
        vectors.append(_slice_mean(chroma, times, start, end))
    if len(vectors) < 4:
        return [SectionDraft(SectionKind.VERSE, "Verse", 0.0, duration_s * 1000.0)]
    midpoint = len(vectors) // 2
    first = np.mean(vectors[:midpoint], axis=0)
    second = np.mean(vectors[midpoint:], axis=0)
    similarity = float(np.dot(first, second) / ((np.linalg.norm(first) * np.linalg.norm(second)) + 1e-9))
    split_beat = beat_times[min(len(beat_times) - 1, midpoint * numerator)]
    if similarity < 0.82:
        return [
            SectionDraft(SectionKind.VERSE, "Verse", 0.0, split_beat * 1000.0),
            SectionDraft(SectionKind.CHORUS, "Chorus", split_beat * 1000.0, duration_s * 1000.0),
        ]
    return [SectionDraft(SectionKind.VERSE, "Verse", 0.0, duration_s * 1000.0)]


def _chroma(mono: np.ndarray, sample_rate: int, hop: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    librosa = optional_module("librosa")
    if librosa is not None and len(mono) >= 2048:
        try:
            chroma = librosa.feature.chroma_stft(
                y=mono.astype(np.float32),
                sr=sample_rate,
                n_fft=4096,
                hop_length=hop,
            ).astype(np.float32)
            norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9
            times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sample_rate, hop_length=hop)
            return chroma / norms, times
        except Exception:
            pass
    nperseg = 4096
    if len(mono) < nperseg:
        mono = np.pad(mono, (0, nperseg - len(mono)))
    frequencies, times, spectrum = signal.stft(
        mono,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=nperseg - hop,
        boundary="zeros",
    )
    magnitude = np.abs(spectrum)
    chroma = np.zeros((12, magnitude.shape[1]), dtype=np.float32)
    for bin_index, freq in enumerate(frequencies):
        if freq < 65 or freq > 2200:
            continue
        midi = 69.0 + 12.0 * np.log2(freq / 440.0)
        pitch_class = int(np.round(midi)) % 12
        chroma[pitch_class] += magnitude[bin_index] / max(float(freq), 80.0)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-9
    return chroma / norms, times


def _slice_mean(chroma: np.ndarray, times: np.ndarray, start: float, end: float) -> np.ndarray:
    mask = (times >= start) & (times < max(end, start + 0.05))
    if not np.any(mask):
        return np.ones(12, dtype=np.float32) / np.sqrt(12)
    vector = np.mean(chroma[:, mask], axis=1)
    norm = np.linalg.norm(vector) + 1e-9
    return vector / norm


def _match_chord(chroma: np.ndarray, times: np.ndarray, start: float, end: float) -> tuple[str, float]:
    vector = _slice_mean(chroma, times, start, end)
    best_symbol = "N"
    best_score = -1.0
    second = -1.0
    for root in range(12):
        for quality, intervals in (("maj", (0, 4, 7)), ("m", (0, 3, 7))):
            template = np.zeros(12, dtype=np.float32)
            for interval in intervals:
                template[(root + interval) % 12] = 1.0
            template /= np.linalg.norm(template)
            score = float(np.dot(vector, template))
            symbol = NOTE_NAMES[root] if quality == "maj" else f"{NOTE_NAMES[root]}m"
            if score > best_score:
                second = best_score
                best_score = score
                best_symbol = symbol
            elif score > second:
                second = score
    margin = max(0.0, best_score - max(second, 0.0))
    confidence = max(0.2, min(0.95, 0.45 + best_score * 0.4 + margin))
    return best_symbol, confidence


def retick_track(track: Track, sync: TimelineSync) -> None:
    for event in track.events:
        event.onset_tick = ms_to_tick(event.onset_ms, sync)
        event.duration_tick = duration_to_ticks(event.duration_ms, sync, event.onset_ms)
