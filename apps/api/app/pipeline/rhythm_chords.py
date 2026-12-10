from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

from app.domain.models import PPQ, BeatAnchor, ChordSymbol
from app.domain.tunings import NOTE_NAMES_SHARP
from app.pipeline.dsp import (
    TARGET_SAMPLE_RATE,
    get_torch_device,
    hpss_separate,
    load_audio,
    onset_strength_envelope,
    stft_complex,
)


@dataclass
class RhythmChordsResult:
    bpm: float
    time_signature: tuple[int, int]
    beat_anchors: list[BeatAnchor]
    chords: list[ChordSymbol]
    beat_engine: str
    device_used: str
    warnings: list[str] = field(default_factory=list)


# Guitar-centric chord templates (semitone offsets from root pitch class)
CHORD_TEMPLATES: dict[str, tuple[tuple[int, float], ...]] = {
    "Maj": ((0, 1.00), (4, 0.85), (7, 0.90)),
    "m": ((0, 1.00), (3, 0.85), (7, 0.90)),
    "5": ((0, 1.00), (7, 0.95)),
    "7": ((0, 1.00), (4, 0.80), (7, 0.80), (10, 0.72)),
    "m7": ((0, 1.00), (3, 0.80), (7, 0.80), (10, 0.72)),
    "maj7": ((0, 1.00), (4, 0.80), (7, 0.80), (11, 0.72)),
    "sus2": ((0, 1.00), (2, 0.85), (7, 0.85)),
    "sus4": ((0, 1.00), (5, 0.85), (7, 0.85)),
    "add9": ((0, 1.00), (2, 0.68), (4, 0.82), (7, 0.85)),
    "dim": ((0, 1.00), (3, 0.85), (6, 0.85)),
}

# Parsimony priors so basic triads win unless extensions are strongly present
_QUALITY_PRIOR: dict[str, float] = {
    "Maj": 0.045,
    "m": 0.045,
    "5": 0.012,
    "7": -0.010,
    "m7": -0.010,
    "maj7": -0.015,
    "sus2": -0.015,
    "sus4": -0.015,
    "add9": -0.020,
    "dim": -0.025,
}


def _format_chord_label(root_pc: int, quality: str) -> str:
    root = NOTE_NAMES_SHARP[root_pc % 12]
    if quality == "Maj":
        return root
    return f"{root}{quality}"


def list_available_beat_trackers() -> list[dict[str, object]]:
    """Report available beat/downbeat trackers for `/api/models`."""
    device, _ = get_torch_device()
    has_beat_this = importlib.util.find_spec("beat_this") is not None and importlib.util.find_spec("torch") is not None
    has_librosa = importlib.util.find_spec("librosa") is not None
    return [
        {
            "id": "beat_this",
            "name": "beat_this Neural Beat & Downbeat Tracker",
            "available": has_beat_this,
            "device": device if has_beat_this else "cpu",
        },
        {
            "id": "librosa_beat",
            "name": "librosa Dynamic Programming Beat Tracker",
            "available": has_librosa,
            "device": "cpu",
        },
        {
            "id": "dsp_onset_autocorr",
            "name": "DSP Onset Autocorrelation Beat Tracker",
            "available": True,
            "device": "cpu",
        },
    ]


def ms_to_tick(
    time_ms: float,
    beat_anchors: Sequence[BeatAnchor],
    bpm: float = 120.0,
    ppq: int = PPQ,
) -> int:
    """Piecewise-linear conversion from audio time_ms to musical tick using BeatAnchors."""
    if not beat_anchors:
        ms_per_beat = 60000.0 / max(1e-3, bpm)
        return max(0, int(round((time_ms / ms_per_beat) * ppq)))

    if len(beat_anchors) == 1:
        a0 = beat_anchors[0]
        ms_per_beat = 60000.0 / max(1e-3, bpm)
        return max(0, int(round(a0.tick + ((time_ms - a0.time_ms) / ms_per_beat) * ppq)))

    times = np.array([a.time_ms for a in beat_anchors], dtype=np.float64)
    ticks = np.array([a.tick for a in beat_anchors], dtype=np.float64)

    if time_ms <= times[0]:
        dt = max(1e-3, times[1] - times[0])
        slope = (ticks[1] - ticks[0]) / dt
        return max(0, int(round(ticks[0] + (time_ms - times[0]) * slope)))

    if time_ms >= times[-1]:
        dt = max(1e-3, times[-1] - times[-2])
        slope = (ticks[-1] - ticks[-2]) / dt
        return max(0, int(round(ticks[-1] + (time_ms - times[-1]) * slope)))

    val = float(np.interp(time_ms, times, ticks))
    return max(0, int(round(val)))


def tick_to_ms(
    tick: int,
    beat_anchors: Sequence[BeatAnchor],
    bpm: float = 120.0,
    ppq: int = PPQ,
) -> float:
    """Piecewise-linear conversion from musical tick to audio time_ms using BeatAnchors."""
    if not beat_anchors:
        ms_per_beat = 60000.0 / max(1e-3, bpm)
        return max(0.0, float((tick / ppq) * ms_per_beat))

    if len(beat_anchors) == 1:
        a0 = beat_anchors[0]
        ms_per_beat = 60000.0 / max(1e-3, bpm)
        return max(0.0, float(a0.time_ms + ((tick - a0.tick) / ppq) * ms_per_beat))

    times = np.array([a.time_ms for a in beat_anchors], dtype=np.float64)
    ticks = np.array([a.tick for a in beat_anchors], dtype=np.float64)

    if tick <= ticks[0]:
        dtick = max(1e-3, ticks[1] - ticks[0])
        slope = (times[1] - times[0]) / dtick
        return max(0.0, float(times[0] + (tick - ticks[0]) * slope))

    if tick >= ticks[-1]:
        dtick = max(1e-3, ticks[-1] - ticks[-2])
        slope = (times[-1] - times[-2]) / dtick
        return max(0.0, float(times[-1] + (tick - ticks[-1]) * slope))

    return max(0.0, float(np.interp(float(tick), ticks, times)))


def build_adjusted_beat_anchors(
    base_anchors: Sequence[BeatAnchor],
    base_bpm: float,
    tempo_multiplier: float = 1.0,
    beat_offset: int = 0,
    ppq: int = PPQ,
) -> tuple[list[BeatAnchor], float]:
    """Scale and offset a BeatAnchor grid cleanly for fast half-time/double-time/downbeat edits."""
    mult = float(np.clip(tempo_multiplier, 0.25, 4.0))
    eff_bpm = float(round(base_bpm * mult, 2))
    if not base_anchors:
        return [], eff_bpm

    offset_ticks = int(beat_offset) * ppq
    shifted: list[BeatAnchor] = []
    for anchor in base_anchors:
        new_tick = int(round(anchor.tick * mult)) + offset_ticks
        if new_tick >= 0:
            shifted.append(BeatAnchor(tick=new_tick, time_ms=round(anchor.time_ms, 3)))

    if not shifted:
        # All anchors shifted negative; rebuild uniform grid from first positive anchor
        ms_per_beat = 60000.0 / max(1e-3, eff_bpm)
        end_ms = base_anchors[-1].time_ms
        n_beats = max(2, int(np.ceil(end_ms / ms_per_beat)) + 1)
        return [BeatAnchor(tick=i * ppq, time_ms=round(i * ms_per_beat, 3)) for i in range(n_beats)], eff_bpm

    # Ensure strictly increasing ticks & times
    deduped: list[BeatAnchor] = [shifted[0]]
    for a in shifted[1:]:
        if a.tick > deduped[-1].tick and a.time_ms >= deduped[-1].time_ms:
            deduped.append(a)

    # If the first anchor starts after tick 0, only prepend tick 0 when its
    # tempo-extrapolated timestamp is non-negative (preserves exact slope for
    # both beat_offset shifts and pickup anacrusis anchors).
    if deduped[0].tick > 0 and deduped[0].time_ms > 0.0:
        if len(deduped) >= 2 and deduped[1].tick > deduped[0].tick:
            ms_per_tick = (deduped[1].time_ms - deduped[0].time_ms) / (deduped[1].tick - deduped[0].tick)
        else:
            ms_per_tick = (60000.0 / max(1e-3, eff_bpm)) / ppq
        extrap_t0 = deduped[0].time_ms - deduped[0].tick * ms_per_tick
        if extrap_t0 >= -1e-3:
            deduped.insert(0, BeatAnchor(tick=0, time_ms=round(max(0.0, extrap_t0), 3)))

    return deduped, eff_bpm


def _detect_first_musical_activity_sec(
    mono: np.ndarray,
    sr: int,
    hop_length: int = 512,
    frame_length: int = 2048,
) -> float | None:
    """Return the start timestamp (sec) of sustained musical energy, ignoring leading silence/noise."""
    if mono.size == 0 or sr <= 0:
        return None

    arr = np.asarray(mono, dtype=np.float64)
    n = arr.size
    if n < frame_length:
        rms = float(np.sqrt(np.mean(arr * arr)))
        return 0.0 if rms > 5e-4 else None

    # Fast O(N) sliding-window RMS via cumulative squared energy
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(arr * arr, out=csum[1:])
    starts = np.arange(0, n - frame_length + 1, hop_length)
    if starts.size == 0:
        return None
    ends = starts + frame_length
    frame_rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / float(frame_length)))

    global_peak = float(np.max(frame_rms))
    if global_peak <= 5e-4:
        return None

    # Adaptive reference: use early-section level if present so quiet clean intros
    # before loud choruses are still detected accurately, without letting pure
    # leading silence distort the threshold.
    global_ref = float(np.percentile(frame_rms, 85))
    early_frames = min(frame_rms.size, max(1, int(round(15.0 * sr / hop_length))))
    early_ref = float(np.percentile(frame_rms[:early_frames], 90))
    if early_ref > 0.05 * max(global_ref, global_peak * 0.25):
        ref = min(global_ref, early_ref) if global_ref > 0.0 else early_ref
    else:
        ref = global_ref if global_ref > 0.0 else global_peak

    thresh = max(5e-4, 0.06 * ref)
    above = frame_rms >= thresh
    if not np.any(above):
        return None

    # Require 2 consecutive active frames (~23ms at 44.1kHz/512) to ignore single pops/clicks
    if above.size >= 2:
        sustained = above[:-1] & above[1:]
        if np.any(sustained):
            idx = int(np.argmax(sustained))
            # Report the center/onset of the first active frame (clamped >= 0)
            return float(starts[idx] / float(sr))

    idx = int(np.argmax(above))
    return float(starts[idx] / float(sr))


def _has_music_before(
    mono: np.ndarray | None,
    sr: int,
    first_downbeat_sec: float,
    beat_sec: float,
) -> tuple[bool, float | None]:
    """Determine whether real musical pickup energy exists before `first_downbeat_sec`."""
    if mono is None or mono.size == 0 or sr <= 0:
        return False, None

    first_active = _detect_first_musical_activity_sec(mono, sr)
    if first_active is None or first_downbeat_sec <= 0.0:
        return False, first_active

    # Allow natural pick/transient pre-attack margin just before Measure 1 Beat 1
    pre_attack_margin = min(0.085, 0.20 * beat_sec)
    cutoff_sec = first_downbeat_sec - pre_attack_margin
    if cutoff_sec <= 0.05:
        return False, first_active

    return (first_active < cutoff_sec), first_active


def _beats_to_anchors(
    beat_times_sec: np.ndarray,
    duration_sec: float,
    bpm: float,
    ppq: int = PPQ,
    *,
    mono: np.ndarray | None = None,
    sr: int = TARGET_SAMPLE_RATE,
    first_downbeat_sec: float | None = None,
    time_signature: tuple[int, int] = (4, 4),
) -> list[BeatAnchor]:
    """Convert beat timestamps (seconds) into monotonically increasing BeatAnchors.

    When `mono` and/or `first_downbeat_sec` are provided, this preserves Measure 1
    Beat 1 (`tick % measure_ticks == 0`) across both leading silence (never
    backfilling bogus beats into silence) and real pickup anacrusis bars.
    """
    beat_sec = 60.0 / max(40.0, min(240.0, bpm))
    numerator = max(1, int(time_signature[0]))
    denominator = max(1, int(time_signature[1]))
    measure_ticks = max(ppq, int(round(numerator * (ppq * 4 / denominator))))
    beats_per_bar = max(1, measure_ticks // ppq)
    pre_attack_margin = min(0.085, 0.20 * beat_sec)

    clean = sorted({float(t) for t in beat_times_sec if 0.0 <= t <= duration_sec + 0.05})
    if len(clean) < 2:
        n_beats = max(2, int(np.ceil(duration_sec / beat_sec)) + 1)
        return [BeatAnchor(tick=i * ppq, time_ms=round(i * beat_sec * 1000.0, 3)) for i in range(n_beats)]

    start_tick = 0

    if first_downbeat_sec is not None:
        arr = np.asarray(clean, dtype=np.float64)
        db_idx = int(np.argmin(np.abs(arr - first_downbeat_sec)))
        db_time = clean[db_idx]
        has_pickup, first_active = _has_music_before(mono, sr, db_time, beat_sec)

        if not has_pickup:
            # Leading audio before the first downbeat is silent (or brief pre-attack):
            # anchor Measure 1 Beat 1 directly at the first downbeat without backfilling silence.
            clean = clean[db_idx:]
            if clean[0] < 0.12 * beat_sec:
                clean[0] = 0.0
            start_tick = 0
        else:
            # Real pickup music exists before the first downbeat.
            # Drop any bogus beats inside leading silence prior to first_active.
            assert first_active is not None
            silence_floor = max(0.0, first_active - pre_attack_margin)
            trimmed = [t for t in clean if t >= silence_floor or abs(t - db_time) < 1e-6]
            if trimmed:
                clean = trimmed
            # Ensure we have beats covering back to first_active without crossing 0.0
            while clean[0] > first_active + 0.35 * beat_sec:
                prev = clean[0] - beat_sec
                if prev < 0.0:
                    break
                clean.insert(0, prev)

            arr = np.asarray(clean, dtype=np.float64)
            db_idx = int(np.argmin(np.abs(arr - db_time)))
            n_before = db_idx
            bars_before = max(1, (n_before + beats_per_bar - 1) // beats_per_bar)
            target_before = bars_before * beats_per_bar

            # Backfill remaining beats of the pickup bar only if they stay >= 0.0
            while n_before < target_before:
                prev = clean[0] - beat_sec
                if prev < -0.02:
                    break
                clean.insert(0, max(0.0, prev))
                n_before += 1

            # Place the first downbeat on exact tick = target_before * ppq (bar boundary!)
            start_tick = (target_before - n_before) * ppq
            if start_tick == 0 and clean[0] < 0.12 * beat_sec:
                clean[0] = 0.0
    elif mono is not None and mono.size > 0:
        first_active = _detect_first_musical_activity_sec(mono, sr)
        if first_active is not None:
            silence_floor = max(0.0, first_active - pre_attack_margin)
            active_beats = [t for t in clean if t >= silence_floor]
            if len(active_beats) >= 2:
                clean = active_beats
            # Only backfill if real musical energy precedes clean[0]
            while clean[0] - beat_sec >= silence_floor and clean[0] > first_active + 0.35 * beat_sec:
                clean.insert(0, clean[0] - beat_sec)
        if clean[0] < 0.12 * beat_sec:
            clean[0] = 0.0
    else:
        # Legacy fallback when neither audio nor downbeat is supplied
        while clean[0] > 0.85 * beat_sec:
            prev = clean[0] - beat_sec
            if prev < 0.0:
                break
            clean.insert(0, prev)
        if clean[0] < 0.12 * beat_sec:
            clean[0] = 0.0

    # Extend trailing beats past end of audio
    while clean[-1] < duration_sec:
        clean.append(clean[-1] + beat_sec)

    anchors: list[BeatAnchor] = []
    for idx, t in enumerate(clean):
        ms = round(max(0.0, t * 1000.0), 3)
        if anchors and ms <= anchors[-1].time_ms:
            ms = round(anchors[-1].time_ms + 1.0, 3)
        anchors.append(BeatAnchor(tick=start_tick + idx * ppq, time_ms=ms))
    return anchors


def _is_compound_subdivision(
    beats: np.ndarray,
    mono: np.ndarray | None,
    sr: int,
    *,
    min_ratio: float = 1.25,
) -> bool:
    """Compare triplet (compound) vs duple (straight 8th) onset energy inside beats."""
    if mono is None or mono.size < 2048 or sr <= 0 or beats.size < 4:
        return False

    times, flux = onset_strength_envelope(mono, sr, n_fft=2048, hop_length=512)
    if times.size < 8 or float(np.max(flux)) <= 1e-6:
        return False

    duple_vals: list[float] = []
    triplet_vals: list[float] = []
    for i in range(len(beats) - 1):
        b0 = float(beats[i])
        b1 = float(beats[i + 1])
        dt = b1 - b0
        if not (0.20 <= dt <= 1.50):
            continue
        win = max(0.025, 0.065 * dt)

        d_mask = (times >= b0 + 0.5 * dt - win) & (times <= b0 + 0.5 * dt + win)
        t1_mask = (times >= b0 + (dt / 3.0) - win) & (times <= b0 + (dt / 3.0) + win)
        t2_mask = (times >= b0 + (2.0 * dt / 3.0) - win) & (times <= b0 + (2.0 * dt / 3.0) + win)

        d_e = float(np.max(flux[d_mask])) if np.any(d_mask) else 0.0
        t1_e = float(np.max(flux[t1_mask])) if np.any(t1_mask) else 0.0
        t2_e = float(np.max(flux[t2_mask])) if np.any(t2_mask) else 0.0
        duple_vals.append(d_e)
        triplet_vals.append(0.5 * (t1_e + t2_e))

    if len(duple_vals) < 3:
        return False

    mean_duple = float(np.mean(duple_vals))
    mean_triplet = float(np.mean(triplet_vals))
    return mean_triplet > 0.08 and mean_triplet > min_ratio * max(mean_duple, 1e-4)


def _beat_accent_strengths(
    beats: np.ndarray,
    mono: np.ndarray,
    sr: int,
) -> np.ndarray:
    """Compute per-beat accent strength combining onset flux and beat-window RMS."""
    times, flux = onset_strength_envelope(mono, sr, n_fft=2048, hop_length=512)
    n_beats = beats.size
    if n_beats == 0:
        return np.zeros(0, dtype=np.float64)

    median_ibi = float(np.median(np.diff(beats))) if n_beats >= 2 else 0.5
    rms_win = max(0.04, min(0.18, 0.45 * median_ibi))
    flux_scores = np.zeros(n_beats, dtype=np.float64)
    rms_scores = np.zeros(n_beats, dtype=np.float64)
    n_samples = mono.size

    for i, bt in enumerate(beats):
        t = float(bt)
        mask = (times >= t - 0.045) & (times <= t + 0.045)
        if np.any(mask):
            flux_scores[i] = float(np.max(flux[mask]))
        s0 = max(0, int(round(t * sr)))
        s1 = min(n_samples, int(round((t + rms_win) * sr)))
        if s1 > s0:
            seg = mono[s0:s1]
            rms_scores[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))

    f_max = float(np.max(flux_scores))
    r_max = float(np.max(rms_scores))
    if f_max > 1e-8:
        flux_scores /= f_max
    if r_max > 1e-8:
        rms_scores /= r_max
    return 0.55 * flux_scores + 0.45 * rms_scores


def _detect_time_signature(
    beats: Sequence[float] | np.ndarray,
    downbeats: Sequence[float] | np.ndarray | None,
    mono: np.ndarray | None,
    sr: int,
) -> tuple[int, int]:
    """Universal conservative meter detector returning (4, 4), (3, 4), or (6, 8)."""
    beats_arr = np.asarray(beats, dtype=np.float64)
    if beats_arr.size < 4:
        return (4, 4)

    median_ibi = float(np.median(np.diff(beats_arr)))
    pulse_bpm = 60.0 / max(1e-3, median_ibi)

    # Precompute acoustic beat-level accent autocorrelation (lag 3 vs lag 4) when audio is available
    r3 = 0.0
    r4 = 0.0
    accents: np.ndarray | None = None
    if beats_arr.size >= 8 and mono is not None and mono.size >= 2048 and sr > 0:
        accents = _beat_accent_strengths(beats_arr, mono, sr)
        if accents.size >= 8 and float(np.std(accents)) > 1e-5:
            centered = accents - float(np.mean(accents))

            def _norm_ac(lag: int) -> float:
                if centered.size <= lag + 1:
                    return 0.0
                x0 = centered[:-lag]
                x1 = centered[lag:]
                denom = float(np.linalg.norm(x0) * np.linalg.norm(x1))
                if denom <= 1e-12:
                    return 0.0
                return float(np.dot(x0, x1) / denom)

            r3 = _norm_ac(3)
            r4 = _norm_ac(4)

    def _classify_triple() -> tuple[int, int]:
        if _is_compound_subdivision(beats_arr, mono, sr) or pulse_bpm >= 145.0:
            return (6, 8)
        return (3, 4)

    db_arr = np.asarray(downbeats, dtype=np.float64) if downbeats is not None else np.zeros(0, dtype=np.float64)

    # Path 1: Neural downbeats available (>= 3 downbeats -> >= 2 complete bars)
    if db_arr.size >= 3:
        db_indices = [int(np.argmin(np.abs(beats_arr - db))) for db in db_arr]
        bar_counts = [int(d) for d in np.diff(db_indices) if d > 0]
        if bar_counts:
            vals, freqs = np.unique(np.asarray(bar_counts, dtype=np.int32), return_counts=True)
            best_i = int(np.argmax(freqs))
            mode_bpb = int(vals[best_i])
            mode_ratio = float(freqs[best_i]) / float(len(bar_counts))

            if mode_bpb == 3 and mode_ratio >= 0.60:
                return _classify_triple()

            if mode_bpb == 6 and mode_ratio >= 0.60:
                if _is_compound_subdivision(beats_arr, mono, sr):
                    return (6, 8)
                # Check classic 6/8 compound accent pattern (beat 1 & beat 4 stronger than 2,3,5,6)
                if accents is not None and accents.size >= 6:
                    strong_vals: list[float] = []
                    weak_vals: list[float] = []
                    for idx0, idx1 in zip(db_indices[:-1], db_indices[1:]):
                        if idx1 - idx0 == 6 and idx0 + 5 < accents.size:
                            strong_vals.append(float(accents[idx0 + 3]))
                            weak_vals.extend(float(accents[idx0 + k]) for k in (1, 2, 4, 5))
                    if strong_vals and weak_vals and float(np.mean(strong_vals)) > 1.12 * float(np.mean(weak_vals)):
                        return (6, 8)
                return (6, 8)

            if mode_bpb == 2 and mode_ratio >= 0.60:
                if _is_compound_subdivision(beats_arr, mono, sr, min_ratio=1.35):
                    return (6, 8)

            # Trust consistent 4-beat neural downbeats unless acoustic lag-3 overwhelmingly contradicts lag-4
            if mode_bpb == 4 and mode_ratio >= 0.60:
                if not (r3 > 0.45 and r4 < 0.05):
                    return (4, 4)
            # If downbeats are inconsistent (mode_ratio < 0.60), fall through to acoustic autocorrelation!

    # Path 2: Acoustic beat-level accent autocorrelation (fallback when downbeats are missing/sparse/inconsistent)
    if r3 > 0.20 and r3 > 1.22 * max(r4, 0.05):
        return _classify_triple()

    return (4, 4)


def _track_beats_beat_this(
    audio_path: Path,
    duration_sec: float,
    prefer_gpu: bool,
    *,
    mono: np.ndarray | None = None,
    sr: int = TARGET_SAMPLE_RATE,
    time_signature: tuple[int, int] | None = None,
) -> tuple[float, list[BeatAnchor], tuple[int, int], str]:
    import torch
    from beat_this.inference import File2Beats

    device_str = "cuda:0" if (prefer_gpu and torch.cuda.is_available()) else "cpu"
    tracker = File2Beats(checkpoint_path="final0", device=device_str, dbn=False)
    beats, downbeats = tracker(str(audio_path))
    beats_arr = np.asarray(beats, dtype=np.float64)
    if beats_arr.size < 2:
        raise RuntimeError("beat_this returned fewer than 2 beats")

    ibi = np.diff(beats_arr)
    median_ibi = float(np.median(ibi))
    bpm = float(np.clip(60.0 / max(1e-3, median_ibi), 45.0, 220.0))
    beat_sec = 60.0 / bpm

    db_arr = np.asarray(downbeats, dtype=np.float64)
    eff_ts = time_signature if time_signature is not None else _detect_time_signature(beats_arr, db_arr, mono, sr)

    first_db: float | None = None
    if db_arr.size > 0:
        if mono is not None and mono.size > 0:
            first_active = _detect_first_musical_activity_sec(mono, sr)
            if first_active is not None:
                pre_margin = min(0.085, 0.20 * beat_sec)
                active_dbs = db_arr[db_arr >= max(0.0, first_active - pre_margin)]
                if active_dbs.size > 0:
                    first_db = float(active_dbs[0])
        if first_db is None:
            first_db = float(db_arr[0])

    anchors = _beats_to_anchors(
        beats_arr,
        duration_sec,
        bpm,
        mono=mono,
        sr=sr,
        first_downbeat_sec=first_db,
        time_signature=eff_ts,
    )
    return round(bpm, 2), anchors, eff_ts, device_str


def _track_beats_librosa(
    mono: np.ndarray,
    sr: int,
    duration_sec: float,
    *,
    time_signature: tuple[int, int] | None = None,
) -> tuple[float, list[BeatAnchor], tuple[int, int]]:
    import librosa

    tempo, beat_frames = librosa.beat.beat_track(y=mono, sr=sr, trim=False)
    bpm_val = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 120.0
    if not (45.0 <= bpm_val <= 220.0):
        bpm_val = 120.0
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    if beat_times.size >= 2:
        median_ibi = float(np.median(np.diff(beat_times)))
        if 0.25 <= median_ibi <= 1.35:
            bpm_val = 60.0 / median_ibi
    eff_ts = time_signature if time_signature is not None else _detect_time_signature(beat_times, None, mono, sr)
    anchors = _beats_to_anchors(
        beat_times,
        duration_sec,
        bpm_val,
        mono=mono,
        sr=sr,
        time_signature=eff_ts,
    )
    return round(bpm_val, 2), anchors, eff_ts


def _track_beats_dsp(
    mono: np.ndarray,
    sr: int,
    duration_sec: float,
    *,
    time_signature: tuple[int, int] | None = None,
) -> tuple[float, list[BeatAnchor], tuple[int, int]]:
    """Deterministic onset-autocorrelation beat tracker with phase alignment."""
    hop_length = 512
    times, flux = onset_strength_envelope(mono, sr, n_fft=2048, hop_length=hop_length)
    frame_rate = sr / float(hop_length)
    default_ts = time_signature if time_signature is not None else (4, 4)

    if flux.size < 16 or float(np.max(flux)) <= 1e-6:
        bpm = 120.0
        return bpm, _beats_to_anchors(np.array([]), duration_sec, bpm, time_signature=default_ts), default_ts

    # Centered autocorrelation over BPM range [65, 185]
    centered = flux - float(np.mean(flux))
    ac = signal.correlate(centered, centered, mode="full")[len(centered) - 1 :]
    min_lag = max(1, int(round(frame_rate * 60.0 / 185.0)))
    max_lag = min(len(ac) - 1, int(round(frame_rate * 60.0 / 65.0)))

    if max_lag <= min_lag:
        bpm = 120.0
        return bpm, _beats_to_anchors(np.array([]), duration_sec, bpm, time_signature=default_ts), default_ts

    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60.0 * frame_rate / lags
    # Mild Gaussian tempo preference centered at 118 BPM (avoids half/double octave ambiguity)
    prior = np.exp(-0.5 * ((np.log2(bpms / 118.0)) / 0.55) ** 2)
    scores = np.maximum(0.0, ac[lags]) * prior
    best_idx = int(np.argmax(scores))
    best_lag = int(lags[best_idx])

    # Parabolic interpolation around best_lag for sub-frame BPM accuracy
    if 1 <= best_lag < len(ac) - 1:
        y0, y1, y2 = float(ac[best_lag - 1]), float(ac[best_lag]), float(ac[best_lag + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
            refined_lag = best_lag + float(delta)
        else:
            refined_lag = float(best_lag)
    else:
        refined_lag = float(best_lag)

    bpm = float(np.clip(60.0 * frame_rate / max(1.0, refined_lag), 60.0, 190.0))
    beat_sec = 60.0 / bpm

    # Find optimal phase offset in [0, beat_sec) maximizing onset flux alignment
    phase_steps = 40
    best_phase = 0.0
    best_phase_score = -1.0
    for step in range(phase_steps):
        phase = (step / phase_steps) * beat_sec
        grid = np.arange(phase, duration_sec, beat_sec)
        idx = np.clip(np.round(grid * frame_rate).astype(int), 0, len(flux) - 1)
        score = float(np.sum(flux[idx]))
        if score > best_phase_score:
            best_phase_score = score
            best_phase = phase

    # Snap near-zero phase cleanly to 0.0
    if best_phase < 0.04 or abs(best_phase - beat_sec) < 0.04:
        best_phase = 0.0

    beat_times = np.arange(best_phase, duration_sec + beat_sec, beat_sec)
    eff_ts = time_signature if time_signature is not None else _detect_time_signature(beat_times, None, mono, sr)
    anchors = _beats_to_anchors(
        beat_times,
        duration_sec,
        bpm,
        mono=mono,
        sr=sr,
        time_signature=eff_ts,
    )
    return round(bpm, 2), anchors, eff_ts


def _compute_harmonic_chroma(mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 12-bin harmonic chroma and bass-register chroma over time frames."""
    harm, _ = hpss_separate(mono, sr, n_fft=2048, hop_length=512, kernel_size=15)
    # Zero-pad 4096-sample Hann window to nfft=16384 (~2.69 Hz/bin at 44.1 kHz) so low
    # guitar/bass fundamentals (65-240 Hz) resolve cleanly to their exact semitone bin.
    nperseg = min(4096, max(64, len(harm)))
    noverlap = max(0, nperseg - min(1024, nperseg - 1))
    freqs, times, zxx = signal.stft(
        harm.astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=max(16384, nperseg),
        padded=True,
        boundary="zeros",
    )
    mag = np.abs(zxx)  # (F, T)
    n_frames = mag.shape[1]
    chroma = np.zeros((12, n_frames), dtype=np.float64)
    bass_chroma = np.zeros((12, n_frames), dtype=np.float64)

    # Bass & guitar harmonic frequency band: 65 Hz (C2) to 2400 Hz
    # Mild frequency bin-density compensation balances fundamentals vs upper harmonics.
    valid = (freqs >= 65.0) & (freqs <= 2400.0)
    valid_freqs = freqs[valid]
    valid_mag = mag[valid, :] ** 1.5
    midi_bins = 69.0 + 12.0 * np.log2(valid_freqs / 440.0)
    nearest_pc = np.round(midi_bins).astype(int) % 12
    # Weight down frequencies that are far from a semitone center
    tuning_weight = np.exp(-0.5 * ((midi_bins - np.round(midi_bins)) / 0.25) ** 2)
    density_weight = (220.0 / np.maximum(65.0, valid_freqs)) ** 0.30

    for bin_idx in range(len(valid_freqs)):
        pc = int(nearest_pc[bin_idx])
        freq = float(valid_freqs[bin_idx])
        w = float(tuning_weight[bin_idx] * density_weight[bin_idx])
        if freq >= 73.0:
            chroma[pc] += w * valid_mag[bin_idx]
        if freq <= 240.0:
            bass_chroma[pc] += w * valid_mag[bin_idx]

    return times.astype(np.float64), chroma, bass_chroma


def _compute_bass_f0_chroma(
    bass_mono: np.ndarray,
    sr: int,
    beat_anchors: Sequence[BeatAnchor],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute beat-synchronous low-register F0 pitch-class histogram (32..175 Hz)."""
    n_beats = max(0, len(beat_anchors) - 1)
    pc_hist = np.zeros((n_beats, 12), dtype=np.float64)
    beat_energy = np.zeros(n_beats, dtype=np.float64)
    if n_beats == 0 or bass_mono.size < 256 or sr <= 0:
        return pc_hist, beat_energy

    # High-res FFT (~1.35 Hz/bin at 22.05kHz with 16384 or 44.1kHz with 32768)
    nfft = 32768 if sr >= 32000 else 16384
    nperseg = min(4096 if sr >= 32000 else 2048, max(256, bass_mono.size))
    hop = max(256, min(nperseg - 1, int(round(0.025 * sr))))
    freqs, times, zxx = signal.stft(
        bass_mono.astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=max(0, nperseg - hop),
        nfft=max(nfft, nperseg),
        padded=True,
        boundary="zeros",
    )
    mag = np.abs(zxx).astype(np.float64)  # (F, T)
    if mag.size == 0 or freqs.size < 4:
        return pc_hist, beat_energy

    # Precompute bin slices for MIDI 24 (C1=32.7Hz) .. 53 (F3=174.6Hz) + 2nd/3rd harmonics
    midi_bins: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for midi in range(24, 54):
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        if f0 < 32.0 or f0 > 175.0:
            continue
        b0 = np.where((freqs >= f0 * 0.972) & (freqs <= f0 * 1.028))[0]
        if b0.size == 0:
            continue
        b1 = np.where((freqs >= 2.0 * f0 * 0.975) & (freqs <= 2.0 * f0 * 1.025))[0]
        b2 = np.where((freqs >= 3.0 * f0 * 0.975) & (freqs <= 3.0 * f0 * 1.025))[0]
        midi_bins.append((midi % 12, b0, b1, b2))

    for b in range(n_beats):
        t0 = beat_anchors[b].time_ms / 1000.0
        t1 = beat_anchors[b + 1].time_ms / 1000.0
        mask = (times >= t0) & (times < max(t1, t0 + 0.05))
        if np.any(mask):
            spec = np.mean(mag[:, mask], axis=1)
        else:
            nearest = int(np.argmin(np.abs(times - t0)))
            spec = mag[:, nearest]

        pc_scores = np.zeros(12, dtype=np.float64)
        for pc, b0, b1, b2 in midi_bins:
            m0 = float(np.max(spec[b0]))
            m1 = float(np.max(spec[b1])) if b1.size else 0.0
            m2 = float(np.max(spec[b2])) if b2.size else 0.0
            # Fundamental prominence reinforced by coherent 2nd/3rd harmonics
            score = m0 * (1.0 + 0.40 * m1 + 0.15 * m2)
            if score > pc_scores[pc]:
                pc_scores[pc] = score

        beat_energy[b] = float(np.sum(pc_scores))
        norm = float(np.linalg.norm(pc_scores))
        if norm > 1e-8:
            pc_hist[b] = pc_scores / norm

    return pc_hist, beat_energy


def _aggregate_chroma_by_beat(
    times: np.ndarray,
    chroma: np.ndarray,
    beat_anchors: Sequence[BeatAnchor],
) -> tuple[np.ndarray, np.ndarray]:
    n_beats = max(0, len(beat_anchors) - 1)
    beat_chroma = np.zeros((n_beats, 12), dtype=np.float64)
    beat_energy = np.zeros(n_beats, dtype=np.float64)
    for b in range(n_beats):
        t0 = beat_anchors[b].time_ms / 1000.0
        t1 = beat_anchors[b + 1].time_ms / 1000.0
        mask = (times >= t0) & (times < max(t1, t0 + 0.05))
        if np.any(mask):
            c = np.mean(chroma[:, mask], axis=1)
        else:
            nearest = int(np.argmin(np.abs(times - t0)))
            c = chroma[:, nearest]
        beat_energy[b] = float(np.sum(c))
        c_norm = float(np.linalg.norm(c))
        if c_norm > 1e-8:
            beat_chroma[b] = c / c_norm
    return beat_chroma, beat_energy


def recognize_chords(
    mono: np.ndarray,
    sr: int,
    beat_anchors: Sequence[BeatAnchor],
    time_signature: tuple[int, int] = (4, 4),
    *,
    guitar_mono: np.ndarray | None = None,
    bass_mono: np.ndarray | None = None,
    bass_sr: int | None = None,
) -> list[ChordSymbol]:
    """Beat-synchronous joint Bass-F0 + Guitar/Mix Chroma chord recognition with Viterbi smoothing."""
    if len(beat_anchors) < 2 or mono.size < 1024:
        return []

    times, chroma, bass_chroma = _compute_harmonic_chroma(mono, sr)
    n_beats = len(beat_anchors) - 1

    beat_chroma, beat_energy = _aggregate_chroma_by_beat(times, chroma, beat_anchors)
    beat_bass, _ = _aggregate_chroma_by_beat(times, bass_chroma, beat_anchors)

    # Blend isolated guitar harmonic chroma (0.55) with full_mix chroma (0.45) when available
    if guitar_mono is not None and guitar_mono.size >= 1024:
        g_times, g_chroma, _ = _compute_harmonic_chroma(guitar_mono, sr)
        g_beat_chroma, g_beat_energy = _aggregate_chroma_by_beat(g_times, g_chroma, beat_anchors)
        g_max = float(np.max(g_beat_energy)) if g_beat_energy.size else 0.0
        g_thresh = max(1e-7, 0.05 * g_max)
        for b in range(n_beats):
            if g_beat_energy[b] >= g_thresh:
                blended = 0.55 * g_beat_chroma[b] + 0.45 * beat_chroma[b]
                b_norm = float(np.linalg.norm(blended))
                if b_norm > 1e-8:
                    beat_chroma[b] = blended / b_norm
            beat_energy[b] = max(beat_energy[b], g_beat_energy[b])

    # Optional dedicated bass-stem F0 pitch-class prior (32..175 Hz)
    bass_f0_chroma: np.ndarray | None = None
    bass_f0_active = np.zeros(n_beats, dtype=bool)
    if bass_mono is not None and bass_mono.size >= 1024:
        bass_f0_chroma, bass_f0_energy = _compute_bass_f0_chroma(
            bass_mono,
            bass_sr if bass_sr is not None else sr,
            beat_anchors,
        )
        bf_max = float(np.max(bass_f0_energy)) if bass_f0_energy.size else 0.0
        if bf_max > 1e-7:
            bass_f0_active = bass_f0_energy >= max(1e-7, 0.06 * bf_max)

    # Build 12 * len(CHORD_TEMPLATES) templates
    states: list[tuple[int, str]] = []
    template_vecs: list[np.ndarray] = []
    priors: list[float] = []
    for root_pc in range(12):
        for quality, intervals in CHORD_TEMPLATES.items():
            vec = np.zeros(12, dtype=np.float64)
            for iv, weight in intervals:
                vec[(root_pc + iv) % 12] = weight
            vec /= np.linalg.norm(vec)
            states.append((root_pc, quality))
            template_vecs.append(vec)
            priors.append(_QUALITY_PRIOR.get(quality, 0.0))

    mat = np.stack(template_vecs, axis=0)  # (S, 12)
    prior_arr = np.array(priors, dtype=np.float64)
    state_roots = np.array([r for r, _ in states], dtype=np.int32)
    n_states = len(states)

    max_energy = float(np.max(beat_energy)) if beat_energy.size else 0.0
    energy_thresh = max(1e-7, 0.05 * max_energy)
    active_beats = beat_energy >= energy_thresh
    if not np.any(active_beats):
        return []

    # Emission score per beat: cosine similarity + bass root emphasis + quality prior + power-chord refinement.
    # Silent/low-energy beats receive neutral zero emissions so silence never biases Viterbi.
    emissions = np.zeros((n_beats, n_states), dtype=np.float64)
    for b in range(n_beats):
        if not active_beats[b]:
            continue
        c = beat_chroma[b]
        sim = mat @ c
        if bass_f0_chroma is not None and bass_f0_active[b]:
            bass_bonus = 0.24 * bass_f0_chroma[b, state_roots] + 0.06 * beat_bass[b, state_roots]
        else:
            bass_bonus = 0.14 * beat_bass[b, state_roots]

        # Power-chord ("5") refinement: favor "5" when root+5th are strong and 3rds are weak (<0.35 * root)
        quality_adj = np.zeros(n_states, dtype=np.float64)
        for s_idx, (root, quality) in enumerate(states):
            root_e = float(c[root])
            if root_e <= 0.22:
                continue
            fifth_e = float(c[(root + 7) % 12])
            maj3_e = float(c[(root + 4) % 12])
            min3_e = float(c[(root + 3) % 12])
            third_e = max(maj3_e, min3_e)
            if quality == "5":
                if fifth_e >= 0.40 * root_e and third_e < 0.35 * root_e:
                    quality_adj[s_idx] = 0.095
            elif quality == "Maj":
                if maj3_e < 0.25 * root_e and fifth_e >= 0.40 * root_e:
                    quality_adj[s_idx] = -0.045
            elif quality == "m":
                if min3_e < 0.25 * root_e and fifth_e >= 0.40 * root_e:
                    quality_adj[s_idx] = -0.045

        emissions[b] = sim + bass_bonus + prior_arr + quality_adj

    # Viterbi smoothing across beats; chord changes are cheaper on bar downbeats
    # (computed from actual musical tick, not array index, so pickup bars align cleanly).
    numerator = max(1, int(time_signature[0]))
    denominator = max(1, int(time_signature[1]))
    measure_ticks = max(PPQ, int(round(numerator * (PPQ * 4 / denominator))))
    half_bar_ticks = measure_ticks // 2 if (numerator >= 4 and numerator % 2 == 0) else 0

    dp = np.zeros((n_beats, n_states), dtype=np.float64)
    back = np.zeros((n_beats, n_states), dtype=np.int32)
    dp[0] = emissions[0]

    for b in range(1, n_beats):
        tick_b = int(beat_anchors[b].tick)
        is_downbeat = (tick_b % measure_ticks) == 0
        is_half_bar = half_bar_ticks > 0 and (tick_b % half_bar_ticks) == 0
        if not active_beats[b - 1] and active_beats[b]:
            # Entering music from silence: allow instant lock-on without prior silence inertia
            change_penalty = 0.0
        elif not active_beats[b]:
            change_penalty = 0.0
        else:
            change_penalty = 0.14 if is_downbeat else (0.24 if is_half_bar else 0.36)

        best_prev_idx = int(np.argmax(dp[b - 1]))
        best_prev_val = float(dp[b - 1, best_prev_idx])

        for s in range(n_states):
            stay_val = dp[b - 1, s]
            switch_val = best_prev_val - change_penalty
            if stay_val >= switch_val:
                dp[b, s] = stay_val + emissions[b, s]
                back[b, s] = s
            else:
                dp[b, s] = switch_val + emissions[b, s]
                back[b, s] = best_prev_idx

    path = np.zeros(n_beats, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for b in range(n_beats - 2, -1, -1):
        path[b] = back[b + 1, path[b + 1]]

    chords: list[ChordSymbol] = []
    last_label: str | None = None
    for b in range(n_beats):
        if not active_beats[b]:
            continue
        state_idx = int(path[b])
        root_pc, quality = states[state_idx]
        label = _format_chord_label(root_pc, quality)
        tick_b = int(beat_anchors[b].tick)
        is_downbeat = (tick_b % measure_ticks) == 0
        if label != last_label or (is_downbeat and not chords):
            conf = float(np.clip(emissions[b, state_idx], 0.15, 0.98))
            chords.append(
                ChordSymbol(
                    tick=tick_b,
                    label=label,
                    root_pc=root_pc,
                    quality=quality,
                    confidence=round(conf, 3),
                )
            )
            last_label = label

    return chords


def analyze_rhythm_and_chords(
    audio_path: Path | str,
    prefer_gpu: bool = True,
    allow_beat_this: bool = True,
    time_signature: tuple[int, int] | None = None,
    guitar_wav_path: Path | str | None = None,
    bass_wav_path: Path | str | None = None,
) -> RhythmChordsResult:
    """Stage 3: Beat/downbeat/meter tracking + BeatAnchor generation + joint harmony recognition."""
    path = Path(audio_path)
    mono, sr = load_audio(path, target_sr=TARGET_SAMPLE_RATE, mono=True)
    duration_sec = float(len(mono) / sr) if len(mono) else 0.0
    warnings: list[str] = []

    bpm: float | None = None
    beat_anchors: list[BeatAnchor] = []
    detected_ts: tuple[int, int] = time_signature if time_signature is not None else (4, 4)
    engine = "dsp_onset_autocorr"
    device_used = "cpu"

    if allow_beat_this and importlib.util.find_spec("beat_this") is not None and importlib.util.find_spec("torch") is not None:
        try:
            bpm, beat_anchors, detected_ts, device_used = _track_beats_beat_this(
                path,
                duration_sec,
                prefer_gpu=prefer_gpu,
                mono=mono,
                sr=sr,
                time_signature=time_signature,
            )
            engine = "beat_this"
        except Exception as exc:
            warnings.append(f"beat_this unavailable ({exc}); falling back to librosa/DSP beat tracker.")

    if bpm is None and importlib.util.find_spec("librosa") is not None:
        try:
            bpm, beat_anchors, detected_ts = _track_beats_librosa(
                mono,
                sr,
                duration_sec,
                time_signature=time_signature,
            )
            engine = "librosa_beat"
            device_used = "cpu"
        except Exception as exc:
            warnings.append(f"librosa beat tracker failed ({exc}); falling back to DSP beat tracker.")

    if bpm is None:
        bpm, beat_anchors, detected_ts = _track_beats_dsp(
            mono,
            sr,
            duration_sec,
            time_signature=time_signature,
        )
        engine = "dsp_onset_autocorr"
        device_used = "cpu"

    guitar_mono: np.ndarray | None = None
    if guitar_wav_path is not None:
        g_path = Path(guitar_wav_path)
        if g_path.is_file():
            try:
                guitar_mono, _ = load_audio(g_path, target_sr=sr, mono=True)
            except Exception as exc:
                warnings.append(f"Could not load guitar stem for chord recognition ({exc}).")

    bass_mono: np.ndarray | None = None
    bass_sr: int | None = None
    if bass_wav_path is not None:
        b_path = Path(bass_wav_path)
        if b_path.is_file():
            try:
                bass_mono, bass_sr = load_audio(b_path, target_sr=None, mono=True)
            except Exception as exc:
                warnings.append(f"Could not load bass stem for chord recognition ({exc}).")

    chords = recognize_chords(
        mono,
        sr,
        beat_anchors,
        time_signature=detected_ts,
        guitar_mono=guitar_mono,
        bass_mono=bass_mono,
        bass_sr=bass_sr,
    )
    return RhythmChordsResult(
        bpm=bpm,
        time_signature=detected_ts,
        beat_anchors=beat_anchors,
        chords=chords,
        beat_engine=engine,
        device_used=device_used,
        warnings=warnings,
    )
