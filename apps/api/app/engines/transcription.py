from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import signal

from app.domain.ids import new_id
from app.domain.models import (
    Articulation,
    AudioStem,
    HypothesisCandidate,
    HypothesisSource,
    HypothesisTargetType,
    InstrumentKind,
    InstrumentProfile,
    MusicalEvent,
    Project,
    ReviewStatus,
    StemRole,
    Track,
    TranscriptionBackend,
    TranscriptionHypothesis,
)
from app.domain.profiles import BASS_TUNINGS, GUITAR_TUNINGS, default_profile
from app.engines.basic_pitch_onnx import BasicPitchOnnxError, transcribe_audio_onnx
from app.engines.dsp import ensure_stereo, hz_to_midi, midi_to_hz, note_label, sos_filter
from app.engines.rhythm import duration_to_ticks, ms_to_tick

logger = logging.getLogger(__name__)

_GUITAR_TUNING_LIBRARY: list[tuple[str, list[int]]] = [
    ("Standard", GUITAR_TUNINGS[6]),
    ("Half-step down", [39, 44, 49, 54, 58, 63]),
    ("Whole-step down", [38, 43, 48, 53, 57, 62]),
    ("Drop D", [38, 45, 50, 55, 59, 64]),
    ("Open G", [38, 43, 50, 55, 59, 62]),
]
_BASS_TUNING_LIBRARY: list[tuple[str, list[int]]] = [
    ("Standard", BASS_TUNINGS[4]),
    ("Drop D", [26, 33, 38, 43]),
    ("Half-step down", [27, 32, 37, 42]),
    ("5-string", BASS_TUNINGS[5]),
]


StemLoader = Callable[[AudioStem], tuple[np.ndarray, int] | None]


@dataclass(frozen=True)
class TranscriptionOutcome:
    engine_name: str
    fallback_used: bool = False
    fallback_reason: str | None = None
    warnings: list[str] = ()  # type: ignore[assignment]


def transcribe_project_detailed(
    project: Project,
    load_stem: StemLoader,
    backend: TranscriptionBackend = TranscriptionBackend.AUTO,
) -> TranscriptionOutcome:
    """Fill musical events and return the active engine plus explicit fallback metadata."""
    primary = project.tracks[0] if project.tracks else None
    if primary is None:
        primary = _blank_track("Guitar", default_profile(InstrumentKind.GUITAR))
        project.tracks.append(primary)
    guitar_stem = _stem_by_role(project, StemRole.GUITAR)
    bass_stem = _stem_by_role(project, StemRole.BASS)
    full_stem = _stem_by_role(project, StemRole.FULL_MIX)

    guitar_events, guitar_engine, guitar_fallback_reason = _events_for_role(
        project,
        guitar_stem or full_stem,
        load_stem,
        polyphonic=True,
        fmin=75.0,
        fmax=1400.0,
        kind=InstrumentKind.GUITAR,
        backend=backend,
    )
    bass_backend = TranscriptionBackend.DSP if guitar_fallback_reason is not None else backend
    bass_events, bass_engine, bass_fallback_reason = _events_for_role(
        project,
        bass_stem,
        load_stem,
        polyphonic=False,
        fmin=35.0,
        fmax=350.0,
        kind=InstrumentKind.BASS,
        backend=bass_backend,
    )

    fallback_reason = guitar_fallback_reason or bass_fallback_reason
    fallback_used = fallback_reason is not None
    if guitar_engine == "basic-pitch-onnx" or bass_engine == "basic-pitch-onnx":
        engine = "basic-pitch-onnx"
    else:
        engine = "dsp-stft-peaks"

    _assign_events(project, primary, guitar_events, bass_events)
    _link_stems(project)
    kept_types = {HypothesisTargetType.BEAT_GRID}
    project.hypotheses = [item for item in project.hypotheses if item.target_type in kept_types]
    for track in project.tracks:
        project.hypotheses.extend(_pitch_hypotheses(track))
        project.hypotheses.extend(_tuning_hypotheses(track))
        project.hypotheses.extend(_capo_hypotheses(track))

    warnings = [fallback_reason] if fallback_reason is not None else []
    return TranscriptionOutcome(
        engine_name=engine,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        warnings=warnings,
    )


def transcribe_project(
    project: Project,
    load_stem: StemLoader,
    backend: TranscriptionBackend = TranscriptionBackend.AUTO,
) -> str:
    """Fill musical events on the primary track and a companion bass or guitar track."""
    return transcribe_project_detailed(project, load_stem, backend=backend).engine_name


def _assign_events(
    project: Project,
    primary: Track,
    guitar_events: list[MusicalEvent],
    bass_events: list[MusicalEvent],
) -> None:
    guitar_track = next((track for track in project.tracks if track.instrument_profile.instrument_kind == InstrumentKind.GUITAR), None)
    bass_track = next((track for track in project.tracks if track.instrument_profile.instrument_kind == InstrumentKind.BASS), None)
    if primary.instrument_profile.instrument_kind == InstrumentKind.BASS:
        bass_track = primary
        if guitar_events:
            if guitar_track is None or guitar_track.track_id == primary.track_id:
                guitar_track = _blank_track("Guitar", default_profile(InstrumentKind.GUITAR))
                project.tracks.append(guitar_track)
    else:
        guitar_track = primary
        if bass_events:
            if bass_track is None or bass_track.track_id == primary.track_id:
                bass_track = _blank_track("Bass", default_profile(InstrumentKind.BASS))
                project.tracks.append(bass_track)
    if guitar_track is not None:
        _store_events(guitar_track, guitar_events, project)
    if bass_track is not None and bass_track is not guitar_track:
        _store_events(bass_track, bass_events, project)


def _store_events(track: Track, detected: list[MusicalEvent], project: Project) -> None:
    locked_pitch = _locked_pitch_ids(project, track.track_id)
    previous = {event.event_id: event for event in track.events if event.review_status == ReviewStatus.USER_CONFIRMED}
    events: list[MusicalEvent] = []
    for event in detected:
        event.track_id = track.track_id
        event.onset_tick = ms_to_tick(event.onset_ms, project.timeline_sync)
        event.duration_tick = duration_to_ticks(event.duration_ms, project.timeline_sync, event.onset_ms)
        events.append(event)
    for event_id, confirmed in previous.items():
        if event_id in locked_pitch or confirmed.review_status == ReviewStatus.USER_CONFIRMED:
            if all(item.event_id != event_id for item in events):
                events.append(confirmed)
    events.sort(key=lambda item: (item.onset_ms, item.pitch_midi or 0))
    _annotate_articulations(events)
    track.events = events


def _locked_pitch_ids(project: Project, track_id: str) -> set[str]:
    locked: set[str] = set()
    for constraint in project.constraints:
        if not constraint.is_active or constraint.constraint_type.value != "LockPitch":
            continue
        if constraint.scope.value == "SingleEvent" and constraint.target_id:
            locked.add(constraint.target_id)
        elif constraint.scope.value == "GlobalTrack" and constraint.target_id in {None, track_id}:
            locked.update(event.event_id for event in _track(project, track_id).events)
    return locked


def _track(project: Project, track_id: str) -> Track:
    for track in project.tracks:
        if track.track_id == track_id:
            return track
    raise KeyError(track_id)


def _profile_for_kind(project: Project, kind: InstrumentKind) -> InstrumentProfile:
    for track in project.tracks:
        if track.instrument_profile.instrument_kind == kind:
            return track.instrument_profile
    return default_profile(kind)


def _profile_frequency_bounds(profile: InstrumentProfile) -> tuple[float, float]:
    """Hz window that keeps this profile's open strings, including lowered tunings.

    Basic Pitch's frequency gate drops bins below ``round(hz_to_midi(fmin) - 21)``.
    The floor sits half a semitone under the lowest kept MIDI so rounding cannot
    exclude it. Two extra semitones cover drop and whole-step-down tunings, which
    are hypothesized only after transcription while the profile is still standard.
    DSP peak-picking keeps its own fixed floors; only the ONNX decoder uses this.
    """
    if profile.tuning_pitches:
        lowest = min(int(pitch) for pitch in profile.tuning_pitches)
        highest_open = max(int(pitch) for pitch in profile.tuning_pitches)
    elif profile.instrument_kind == InstrumentKind.BASS:
        lowest, highest_open = 28, 43
    elif profile.instrument_kind == InstrumentKind.GUITAR:
        lowest, highest_open = 40, 64
    else:
        raise AssertionError(f"Unhandled InstrumentKind: {profile.instrument_kind!r}")
    low_midi = lowest - 2
    high_midi = highest_open + max(int(profile.fret_count), 0)
    if profile.instrument_kind == InstrumentKind.BASS:
        role_fmax = 350.0
    elif profile.instrument_kind == InstrumentKind.GUITAR:
        role_fmax = 1400.0
    else:
        raise AssertionError(f"Unhandled InstrumentKind: {profile.instrument_kind!r}")
    return midi_to_hz(low_midi - 0.5), max(role_fmax, midi_to_hz(high_midi + 0.5))


def _events_for_role(
    project: Project,
    stem: AudioStem | None,
    load_stem: StemLoader,
    polyphonic: bool,
    fmin: float,
    fmax: float,
    kind: InstrumentKind,
    backend: TranscriptionBackend = TranscriptionBackend.AUTO,
) -> tuple[list[MusicalEvent], str, str | None]:
    if stem is None or not stem.ready:
        return [], "dsp-stft-peaks", None
    loaded = load_stem(stem)
    if loaded is None:
        return [], "dsp-stft-peaks", None
    audio, sample_rate = loaded
    mono = ensure_stereo(audio).mean(axis=1)
    if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-4:
        return [], "silence", None

    fallback_reason: str | None = None
    if backend in {TranscriptionBackend.AUTO, TranscriptionBackend.BASIC_PITCH_ONNX}:
        onnx_fmin, onnx_fmax = _profile_frequency_bounds(_profile_for_kind(project, kind))
        basic, error_reason = _basic_pitch_notes(audio, sample_rate, fmin=onnx_fmin, fmax=onnx_fmax)
        if basic is not None:
            return _events_from_notes(basic, project), "basic-pitch-onnx", None
        fallback_reason = (
            f"NoteTranscription: basic-pitch-onnx unavailable ({error_reason}); fell back to dsp-stft-peaks."
            if error_reason
            else "NoteTranscription: basic-pitch-onnx unavailable; fell back to dsp-stft-peaks."
        )

    if polyphonic:
        detected = _transcribe_polyphonic(mono, sample_rate, fmin, fmax)
        if len(detected) < 4:
            monophonic = _transcribe_monophonic(mono, sample_rate, fmin, min(fmax, 900.0))
            if len(monophonic) > len(detected):
                detected = monophonic
    else:
        detected = _transcribe_monophonic(mono, sample_rate, fmin, fmax)
    return _events_from_notes(detected, project), "dsp-stft-peaks", fallback_reason


def _events_from_notes(notes: list[tuple[float, float, int, float]], project: Project) -> list[MusicalEvent]:
    events: list[MusicalEvent] = []
    for start_s, end_s, pitch, amplitude in notes:
        onset_ms = max(0.0, start_s * 1000.0)
        duration_ms = max(60.0, (end_s - start_s) * 1000.0)
        confidence = max(0.05, min(0.98, float(amplitude)))
        velocity = int(np.clip(round(40 + 80 * confidence), 1, 127))
        events.append(
            MusicalEvent(
                event_id=new_id(),
                track_id="",
                onset_ms=onset_ms,
                duration_ms=duration_ms,
                onset_tick=ms_to_tick(onset_ms, project.timeline_sync),
                duration_tick=duration_to_ticks(duration_ms, project.timeline_sync, onset_ms),
                pitch_midi=int(pitch),
                velocity=velocity,
                review_status=ReviewStatus.AUTO_ESTIMATED if confidence >= 0.62 else ReviewStatus.NEEDS_REVIEW,
                confidence=confidence,
            )
        )
    events.sort(key=lambda item: (item.onset_ms, item.pitch_midi or 0))
    return _dedupe_events(events)


def _dedupe_events(events: list[MusicalEvent]) -> list[MusicalEvent]:
    kept: list[MusicalEvent] = []
    for event in events:
        if event.pitch_midi is None:
            kept.append(event)
            continue
        duplicate = False
        for previous in kept:
            if previous.pitch_midi != event.pitch_midi:
                continue
            if abs(previous.onset_ms - event.onset_ms) <= 45:
                duplicate = True
                if event.confidence > previous.confidence:
                    previous.duration_ms = max(previous.duration_ms, event.duration_ms)
                    previous.confidence = event.confidence
                break
        if not duplicate:
            kept.append(event)
    return kept


def _transcribe_polyphonic(mono: np.ndarray, sample_rate: int, fmin: float, fmax: float) -> list[tuple[float, float, int, float]]:
    focused = sos_filter(mono, sample_rate, (90.0, min(5000.0, sample_rate * 0.45)), "bandpass")
    onsets = _onset_times(focused, sample_rate, min_interval=0.12, threshold=0.22)
    notes: list[tuple[float, float, int, float]] = []
    window = int(0.12 * sample_rate)
    for index, onset in enumerate(onsets):
        start = int(onset * sample_rate) + int(0.008 * sample_rate)
        frame = focused[start : start + window]
        if len(frame) < 256:
            continue
        peaks = _spectral_fundamentals(frame, sample_rate, fmin, fmax, max_notes=4)
        if not peaks:
            continue
        next_onset = onsets[index + 1] if index + 1 < len(onsets) else onset + 0.35
        end = min(onset + 0.7, max(onset + 0.09, next_onset - 0.03))
        peak_mag = max(item[1] for item in peaks) or 1.0
        for freq, magnitude in peaks:
            midi = int(np.clip(round(hz_to_midi(freq)), 20, 108))
            confidence = max(0.2, min(0.95, magnitude / peak_mag))
            notes.append((onset, end, midi, confidence))
    return notes


def _transcribe_monophonic(mono: np.ndarray, sample_rate: int, fmin: float, fmax: float) -> list[tuple[float, float, int, float]]:
    focused = sos_filter(mono, sample_rate, min(fmax * 1.4, sample_rate * 0.45), "lowpass")
    onsets = _onset_times(focused, sample_rate, min_interval=0.18, threshold=0.2)
    notes: list[tuple[float, float, int, float]] = []
    for index, onset in enumerate(onsets):
        start = int(onset * sample_rate)
        frame = focused[start : start + int(0.2 * sample_rate)]
        estimated = _autocorr_f0(frame, sample_rate, fmin, fmax)
        if estimated is None:
            continue
        freq, confidence = estimated
        midi = int(np.clip(round(hz_to_midi(freq)), 20, 96))
        next_onset = onsets[index + 1] if index + 1 < len(onsets) else onset + 0.45
        end = min(onset + 0.8, max(onset + 0.1, next_onset - 0.03))
        notes.append((onset, end, midi, confidence))
    return notes


def _onset_times(mono: np.ndarray, sample_rate: int, min_interval: float, threshold: float) -> list[float]:
    hop = 256
    nperseg = 1024
    if len(mono) < nperseg:
        return []
    _, times, spectrum = signal.stft(mono, fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop, boundary="zeros")
    magnitude = np.abs(spectrum)
    delta = np.maximum(np.diff(magnitude, axis=1, prepend=magnitude[:, :1]), 0.0)
    flux = delta.mean(axis=0)
    peak = float(np.max(flux)) if flux.size else 0.0
    if peak <= 0:
        return []
    flux = flux / peak
    refractory = int(min_interval * sample_rate / hop)
    chosen: list[int] = []
    for index in range(1, len(flux) - 1):
        if flux[index] < threshold:
            continue
        if flux[index] < flux[index - 1] or flux[index] < flux[index + 1]:
            continue
        if chosen and index - chosen[-1] < refractory:
            if flux[index] > flux[chosen[-1]]:
                chosen[-1] = index
            continue
        chosen.append(index)
    return [float(times[index]) for index in chosen if index < len(times)]


def _spectral_fundamentals(
    frame: np.ndarray,
    sample_rate: int,
    fmin: float,
    fmax: float,
    max_notes: int,
) -> list[tuple[float, float]]:
    windowed = frame * np.hanning(len(frame)).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(windowed))
    frequencies = np.fft.rfftfreq(len(frame), d=1.0 / sample_rate)
    peaks: list[tuple[float, float]] = []
    for index in range(2, len(spectrum) - 2):
        freq = float(frequencies[index])
        if freq < fmin or freq > fmax:
            continue
        magnitude = float(spectrum[index])
        if magnitude >= spectrum[index - 1] and magnitude >= spectrum[index + 1] and magnitude > spectrum[index - 2]:
            peaks.append((freq, magnitude))
    if not peaks:
        return []
    peaks.sort(key=lambda item: item[1], reverse=True)
    floor = peaks[0][1] * 0.16
    peaks = [item for item in peaks if item[1] >= floor]
    peaks.sort(key=lambda item: item[0])
    fundamentals: list[tuple[float, float]] = []
    for freq, magnitude in peaks:
        if any(_is_harmonic(freq, fundamental) for fundamental, _ in fundamentals):
            continue
        fundamentals.append((freq, magnitude))
        if len(fundamentals) >= max_notes:
            break
    return fundamentals


def _is_harmonic(freq: float, fundamental: float) -> bool:
    if fundamental <= 0:
        return False
    ratio = freq / fundamental
    nearest = round(ratio)
    return nearest >= 2 and abs(ratio - nearest) < 0.045


def _autocorr_f0(frame: np.ndarray, sample_rate: int, fmin: float, fmax: float) -> tuple[float, float] | None:
    if len(frame) < 64:
        return None
    centered = frame - float(np.mean(frame))
    if float(np.max(np.abs(centered))) < 1e-4:
        return None
    correlation = signal.correlate(centered, centered, mode="full", method="fft")
    correlation = correlation[len(correlation) // 2 :]
    min_lag = max(1, int(sample_rate / fmax))
    max_lag = min(len(correlation) - 1, int(sample_rate / fmin))
    if max_lag <= min_lag:
        return None
    segment = correlation[min_lag:max_lag]
    lag = min_lag + int(np.argmax(segment))
    if correlation[0] <= 0 or correlation[lag] <= 0:
        return None
    confidence = float(correlation[lag] / correlation[0])
    if confidence < 0.28:
        return None
    return sample_rate / lag, max(0.25, min(0.95, confidence))


def _basic_pitch_notes(
    audio: np.ndarray,
    sample_rate: int,
    *,
    fmin: float,
    fmax: float,
) -> tuple[list[tuple[float, float, int, float]] | None, str | None]:
    try:
        notes = transcribe_audio_onnx(
            audio,
            sample_rate,
            min_freq=fmin,
            max_freq=fmax,
        )
        return notes, None
    except BasicPitchOnnxError as exc:
        logger.warning("Basic Pitch ONNX unavailable: %s", exc)
        return None, str(exc)
    except Exception as exc:
        logger.exception("Basic Pitch ONNX inference failed; falling back to DSP")
        return None, f"Basic Pitch ONNX inference failed: {exc}"


def _annotate_articulations(events: list[MusicalEvent]) -> None:
    for index, event in enumerate(events[:-1]):
        nxt = events[index + 1]
        if event.pitch_midi is None or nxt.pitch_midi is None:
            continue
        gap = nxt.onset_ms - (event.onset_ms + event.duration_ms)
        interval = nxt.pitch_midi - event.pitch_midi
        if gap > 25:
            continue
        if interval in {1, 2} and Articulation.SLIDE not in event.articulations:
            event.articulations.append(Articulation.SLIDE)
        elif 2 < interval <= 4 and Articulation.HAMMER_ON not in event.articulations:
            event.articulations.append(Articulation.HAMMER_ON)
        elif -4 <= interval < -1 and Articulation.PULL_OFF not in event.articulations:
            event.articulations.append(Articulation.PULL_OFF)


def _pitch_hypotheses(track: Track) -> list[TranscriptionHypothesis]:
    hypotheses: list[TranscriptionHypothesis] = []
    for event in track.events:
        if event.pitch_midi is None:
            continue
        pitches = [event.pitch_midi, event.pitch_midi + 1, event.pitch_midi - 1, event.pitch_midi + 12, event.pitch_midi - 12]
        seen: set[int] = set()
        candidates: list[HypothesisCandidate] = []
        selected = None
        for offset, pitch in enumerate(pitches):
            if pitch in seen or not 20 <= pitch <= 108:
                continue
            seen.add(pitch)
            confidence = event.confidence if offset == 0 else max(0.05, event.confidence * (0.55 - offset * 0.08))
            candidate_id = new_id()
            if offset == 0:
                selected = candidate_id
            candidates.append(
                HypothesisCandidate(
                    candidate_id=candidate_id,
                    label=note_label(pitch),
                    payload={"pitchMidi": pitch},
                    confidence=max(0.05, min(1.0, confidence)),
                    source=HypothesisSource.AUDIO,
                )
            )
        hypotheses.append(
            TranscriptionHypothesis(
                hypothesis_id=new_id(),
                target_type=HypothesisTargetType.MUSICAL_EVENT,
                target_id=event.event_id,
                selected_candidate_id=selected,
                candidates=candidates,
            )
        )
    return hypotheses


def _tuning_hypotheses(track: Track) -> list[TranscriptionHypothesis]:
    pitches = [event.pitch_midi for event in track.events if event.pitch_midi is not None]
    library = _GUITAR_TUNING_LIBRARY if track.instrument_profile.instrument_kind == InstrumentKind.GUITAR else _BASS_TUNING_LIBRARY
    scored: list[tuple[str, list[int], float]] = []
    for label, tuning in library:
        if len(tuning) != track.instrument_profile.string_count and len(tuning) not in {4, 5, 6, 7}:
            continue
        scored.append((label, tuning, _score_tuning(pitches, tuning, track.instrument_profile.fret_count)))
    if not scored:
        return []
    scored.sort(key=lambda item: item[2], reverse=True)
    best = scored[0][2]
    candidates = []
    selected = None
    for label, tuning, score in scored[:5]:
        confidence = max(0.05, min(0.98, score / max(best, 1e-6) * 0.9))
        candidate_id = new_id()
        if selected is None:
            selected = candidate_id
        candidates.append(
            HypothesisCandidate(
                candidate_id=candidate_id,
                label=label,
                payload={"tuningPitches": tuning, "stringCount": len(tuning)},
                confidence=confidence,
                source=HypothesisSource.AUDIO,
            )
        )
    return [
        TranscriptionHypothesis(
            hypothesis_id=new_id(),
            target_type=HypothesisTargetType.TUNING,
            target_id=track.track_id,
            selected_candidate_id=selected,
            candidates=candidates,
        )
    ]


def _capo_hypotheses(track: Track) -> list[TranscriptionHypothesis]:
    pitches = [event.pitch_midi for event in track.events if event.pitch_midi is not None]
    tuning = list(track.instrument_profile.tuning_pitches)
    candidates = []
    best_score = -1.0
    selected = None
    raw: list[tuple[int, float, str]] = []
    for capo in range(0, 8):
        score = _score_capo(pitches, tuning, capo, track.instrument_profile.fret_count)
        raw.append((capo, score, "No capo" if capo == 0 else f"Capo {capo}"))
        best_score = max(best_score, score)
    raw.sort(key=lambda item: item[1], reverse=True)
    for capo, score, label in raw[:5]:
        confidence = max(0.05, min(0.98, score / max(best_score, 1e-6) * 0.9))
        candidate_id = new_id()
        if selected is None:
            selected = candidate_id
        candidates.append(
            HypothesisCandidate(
                candidate_id=candidate_id,
                label=label,
                payload={"capoFret": capo},
                confidence=confidence,
                source=HypothesisSource.AUDIO,
            )
        )
    return [
        TranscriptionHypothesis(
            hypothesis_id=new_id(),
            target_type=HypothesisTargetType.CAPO,
            target_id=track.track_id,
            selected_candidate_id=selected,
            candidates=candidates,
        )
    ]


def _score_tuning(pitches: list[int], tuning: list[int], fret_count: int) -> float:
    if not pitches:
        return 0.25
    playable = 0
    fret_sum = 0.0
    for pitch in pitches:
        frets = [pitch - open_midi for open_midi in tuning if 0 <= pitch - open_midi <= fret_count]
        if frets:
            playable += 1
            fret_sum += min(frets)
    coverage = playable / len(pitches)
    average = (fret_sum / playable) if playable else fret_count
    return coverage * 0.75 + max(0.0, 1.0 - average / 18.0) * 0.25


def _score_capo(pitches: list[int], tuning: list[int], capo: int, fret_count: int) -> float:
    if not pitches:
        return 0.4 if capo == 0 else 0.1
    compact = 0
    reach = 0.0
    for pitch in pitches:
        relatives = []
        for open_midi in tuning:
            fret = pitch - open_midi
            if capo <= fret <= fret_count:
                relatives.append(fret - capo)
        if relatives:
            compact += 1
            reach += min(relatives)
    coverage = compact / len(pitches)
    average = (reach / compact) if compact else 12
    return coverage * 0.7 + max(0.0, 1.0 - average / 8.0) * 0.3


def _blank_track(name: str, profile: InstrumentProfile) -> Track:
    return Track(
        track_id=new_id(),
        name=name,
        instrument_profile=profile,
        events=[],
    )


def _stem_by_role(project: Project, role: StemRole) -> AudioStem | None:
    for stem in project.stems:
        if stem.role == role:
            return stem
    return None


def _link_stems(project: Project) -> None:
    by_role = {stem.role: stem for stem in project.stems}
    for track in project.tracks:
        role = StemRole.BASS if track.instrument_profile.instrument_kind == InstrumentKind.BASS else StemRole.GUITAR
        stem = by_role.get(role) or by_role.get(StemRole.FULL_MIX)
        if stem is not None:
            track.linked_stem_id = stem.stem_id
