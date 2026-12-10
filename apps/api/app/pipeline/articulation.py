"""Conservative, high-precision acoustic guitar articulation detector.

Operates on isolated guitar audio (`guitar.wav`) plus optional Basic Pitch
33-cent pitch contour posteriors (`contour_probs [T, 264]`) using universal
guitar acoustics (zero song-specific heuristics):
  - Bend (0.5 / 1.0 / 1.5 semitones, bend & release, plus bend-split deduplication)
  - Vibrato (4.0..8.5 Hz periodic detrended F0 oscillation, strictly separated from bend)
  - Slide (shift, in_up, out_down)
  - Hammer-on & Pull-off (low re-pick transient flux + continuous RMS bridge)
  - Tapping (rapid legato upward leap >= +5st followed by pull-off <= -4st)
  - Palm Mute (low/mid fundamental thump + rapid >1.8kHz harmonic & sustain damping)
  - Natural Harmonic (high-Q bell-like narrowband tone matching open-string nodes)
  - Dead Note (sharp broadband high-ZCR percussive transient with low periodicity)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import ndimage, signal

from app.domain.models import ArticulationKind, RawNoteEvent
from app.pipeline.dsp import load_audio

_SR = 22050
_HOP = 128
_DT = _HOP / float(_SR)  # ~5.805 ms

_PITCH_NPERSEG = 1024
_PITCH_NFFT = 4096
_PITCH_DF = _SR / float(_PITCH_NFFT)  # ~5.383 Hz

_SHORT_NPERSEG = 512
_SHORT_NFFT = 1024
_SHORT_DF = _SR / float(_SHORT_NFFT)  # ~21.533 Hz

# Basic Pitch contour grid constants (bin 0 = A0 = MIDI 21, 3 bins per semitone)
_BP_MIDI_OFFSET = 21
_BP_BINS_PER_SEMITONE = 3.0

# Default open-string tunings for natural harmonic node checks (Standard + Half-Step Down)
_DEFAULT_HARMONIC_OPEN_SETS = (
    (64, 59, 55, 50, 45, 40),  # Standard E
    (63, 58, 54, 49, 44, 39),  # Half-Step Down Eb
)

# Priority ordering for legacy single `articulation_hint`
_HINT_PRIORITY: tuple[ArticulationKind, ...] = (
    ArticulationKind.DEAD_NOTE,
    ArticulationKind.BEND,
    ArticulationKind.TAP,
    ArticulationKind.SLIDE,
    ArticulationKind.HAMMER_ON,
    ArticulationKind.PULL_OFF,
    ArticulationKind.HARMONIC,
    ArticulationKind.PALM_MUTE,
    ArticulationKind.VIBRATO,
)


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


@dataclass
class _AudioFeatures:
    mono: np.ndarray
    sr: int
    dt: float
    times: np.ndarray
    mag_pitch: np.ndarray  # (F_p, T)
    mag_short: np.ndarray  # (F_s, T)
    frame_rms: np.ndarray  # (T,)
    pick_flux: np.ndarray  # (T,) high-frequency weighted positive spectral flux
    broad_flux: np.ndarray  # (T,) broadband positive spectral flux


def _compute_audio_features(mono: np.ndarray, sr: int = _SR) -> _AudioFeatures:
    n = mono.size
    nperseg_p = min(_PITCH_NPERSEG, max(64, n))
    noverlap_p = max(0, nperseg_p - min(_HOP, nperseg_p - 1))
    _, times_p, z_p = signal.stft(
        mono.astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg_p,
        noverlap=noverlap_p,
        nfft=_PITCH_NFFT,
        padded=True,
        boundary="zeros",
    )
    mag_pitch = np.abs(z_p).astype(np.float32)

    nperseg_s = min(_SHORT_NPERSEG, max(64, n))
    noverlap_s = max(0, nperseg_s - min(_HOP, nperseg_s - 1))
    _, _, z_s = signal.stft(
        mono.astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg_s,
        noverlap=noverlap_s,
        nfft=_SHORT_NFFT,
        padded=True,
        boundary="zeros",
    )
    mag_short = np.abs(z_s).astype(np.float32)

    n_frames = min(mag_pitch.shape[1], mag_short.shape[1])
    mag_pitch = mag_pitch[:, :n_frames]
    mag_short = mag_short[:, :n_frames]
    times = times_p[:n_frames].astype(np.float64)
    dt = float(times[1] - times[0]) if n_frames >= 2 else _DT

    # Frame RMS centered on each STFT hop
    win_len = min(512, max(32, n))
    sq = mono.astype(np.float64) ** 2
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    centers = np.clip(np.round(times * sr).astype(np.int64), 0, n)
    half_w = win_len // 2
    starts = np.clip(centers - half_w, 0, n)
    ends = np.clip(centers + half_w, 0, n)
    counts = np.maximum(1, ends - starts)
    frame_rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / counts)).astype(np.float32)

    # Pick-attack flux: positive spectral flux emphasizing the broadband pick-transient band
    # (1600..8500 Hz) so tonal harmonic transitions in hammer-ons/pull-offs stay cleanly below
    # picked re-attacks while consecutive picked notes remain strongly above threshold.
    freqs_s = np.arange(mag_short.shape[0], dtype=np.float32) * _SHORT_DF
    log_s = np.log1p(25.0 * mag_short)
    diff_s = np.maximum(0.0, np.diff(log_s, axis=1, prepend=log_s[:, :1]))

    pick_weights = np.where(
        (freqs_s >= 1600.0) & (freqs_s <= 8500.0),
        1.0,
        np.where((freqs_s >= 700.0) & (freqs_s < 1600.0), 0.12, 0.0),
    ).astype(np.float32)
    pick_w_sum = float(np.sum(pick_weights)) + 1e-9
    pick_flux = (np.sum(diff_s * pick_weights[:, None], axis=0) / pick_w_sum).astype(np.float32)

    broad_mask = (freqs_s >= 100.0) & (freqs_s <= 9000.0)
    broad_flux = np.mean(diff_s[broad_mask, :], axis=0).astype(np.float32)

    return _AudioFeatures(
        mono=mono.astype(np.float32),
        sr=sr,
        dt=dt,
        times=times,
        mag_pitch=mag_pitch,
        mag_short=mag_short,
        frame_rms=frame_rms,
        pick_flux=pick_flux,
        broad_flux=broad_flux,
    )


def _sec_to_frame(t_sec: float, n_frames: int, dt: float) -> int:
    if n_frames <= 0:
        return 0
    return max(0, min(n_frames - 1, int(round(t_sec / max(dt, 1e-6)))))


def _measure_transient_characteristics(
    mono: np.ndarray,
    sr: int,
    center_sec: float,
    window_sec: float = 0.040,
) -> tuple[float, float, float]:
    """Compute (periodicity, spectral_flatness, zcr) around `center_sec`.

    - periodicity: max normalized autocorrelation across guitar pitch lags (70..1000 Hz)
    - spectral_flatness: Wiener entropy in 300..7000 Hz (0=pure tone, 1=white noise)
    - zcr: zero-crossing rate in [0, 1]
    """
    n = mono.size
    start = max(0, int(round((center_sec - 0.006) * sr)))
    end = min(n, int(round((center_sec + window_sec) * sr)))
    seg = mono[start:end].astype(np.float64)
    if seg.size < 64:
        return 1.0, 0.0, 0.0
    seg = seg - float(np.mean(seg))
    energy = float(np.dot(seg, seg))
    if energy <= 1e-10:
        return 1.0, 0.0, 0.0

    # Zero-crossing rate
    signs = np.signbit(seg)
    zcr = float(np.mean(signs[1:] != signs[:-1]))

    # Spectral flatness over 300..7000 Hz
    n_fft = 1024
    win = np.hanning(seg.size)
    spec = np.abs(np.fft.rfft(seg * win, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    band = spec[(freqs >= 300.0) & (freqs <= 7000.0)]
    if band.size > 4 and float(np.mean(band)) > 1e-12:
        gmean = float(np.exp(np.mean(np.log(band + 1e-14))))
        amean = float(np.mean(band) + 1e-14)
        sfm = float(np.clip(gmean / amean, 0.0, 1.0))
    else:
        sfm = 0.0

    # Normalized autocorrelation peak across guitar fundamental lags (70..1000 Hz)
    # Using biased autocorrelation ac[lag] / ac[0] avoids decaying-tail variance blowup.
    min_lag = max(1, int(sr // 1000))
    max_lag = min(seg.size - 16, int(sr // 70))
    if max_lag <= min_lag:
        periodicity = 0.0
    else:
        ac_full = np.correlate(seg, seg, mode="full")[seg.size - 1 :]
        r_slice = ac_full[min_lag : max_lag + 1] / (float(ac_full[0]) + 1e-12)
        periodicity = float(np.clip(np.max(r_slice), 0.0, 1.0)) if r_slice.size > 0 else 0.0

    return periodicity, sfm, zcr


def detect_dead_note_events(
    guitar_wav_path_or_mono: Path | str | np.ndarray,
    existing_notes: list[RawNoteEvent],
    *,
    sr: int = _SR,
    stem_envelopes: dict[str, np.ndarray] | None = None,
    stereo: np.ndarray | None = None,
) -> list[RawNoteEvent]:
    """Conservatively detect un-transcribed broadband percussive muted-strum (`X`) spikes.

    Only fires on sharp broadband high-ZCR percussive attacks not overlapping any existing
    pitched note onset within +-45ms, where harmonic periodicity < 0.22 and spectral flatness > 0.45.
    """
    if isinstance(guitar_wav_path_or_mono, np.ndarray):
        mono = guitar_wav_path_or_mono.astype(np.float32)
    else:
        mono, sr = load_audio(guitar_wav_path_or_mono, target_sr=_SR, mono=True)

    if mono.size < 512 or float(np.max(np.abs(mono))) < 1e-4:
        return []

    feats = _compute_audio_features(mono, sr=sr)
    n_frames = feats.times.size
    if n_frames < 8:
        return []

    pos_rms = feats.frame_rms[feats.frame_rms > 1e-5]
    if pos_rms.size == 0:
        return []
    rms_p95 = float(np.percentile(pos_rms, 95))
    rms_floor = max(0.030, 0.16 * rms_p95)

    flux = feats.broad_flux
    flux_peak = float(np.max(flux))
    if flux_peak <= 1e-6:
        return []
    flux_norm = flux / flux_peak

    min_dist_frames = max(3, int(round(0.085 / feats.dt)))
    peaks, _ = signal.find_peaks(
        flux_norm,
        height=0.22,
        prominence=0.14,
        distance=min_dist_frames,
    )
    if peaks.size == 0:
        return []

    existing_onsets = np.array([n.onset_sec for n in existing_notes], dtype=np.float64)
    # Also avoid firing inside the immediate attack of any existing note
    detected: list[RawNoteEvent] = []

    for pk in peaks:
        t_sec = float(feats.times[pk])
        if existing_onsets.size > 0 and float(np.min(np.abs(existing_onsets - t_sec))) <= 0.045:
            continue

        # Check sharp transient RMS rise and quick percussive decay
        pre_lo = max(0, pk - int(round(0.045 / feats.dt)))
        pre_hi = max(pre_lo + 1, pk - int(round(0.012 / feats.dt)))
        att_hi = min(n_frames, pk + int(round(0.025 / feats.dt)) + 1)
        post_lo = min(n_frames - 1, pk + int(round(0.065 / feats.dt)))
        post_hi = min(n_frames, pk + int(round(0.110 / feats.dt)) + 1)

        peak_rms = float(np.max(feats.frame_rms[max(0, pk - 1) : att_hi]))
        if peak_rms < rms_floor:
            continue
        pre_rms = float(np.mean(feats.frame_rms[pre_lo:pre_hi])) if pre_hi > pre_lo else 0.0
        if peak_rms < 2.0 * pre_rms + 0.010:
            continue
        post_rms = float(np.mean(feats.frame_rms[post_lo:post_hi])) if post_hi > post_lo else 0.0
        # Must decay quickly (percussive scratch, not sustained ringing chord)
        if post_rms > 0.50 * peak_rms:
            continue

        # Optional stem_envelopes check: require guitar stem activity (reject drum-only bleed)
        if stem_envelopes is not None and "times" in stem_envelopes and "guitar" in stem_envelopes:
            env_t = stem_envelopes["times"]
            g_arr = stem_envelopes["guitar"]
            if env_t.size > 0 and g_arr.size > 0:
                ei = int(np.clip(np.searchsorted(env_t, t_sec), 0, g_arr.size - 1))
                if float(g_arr[ei]) < 0.015:
                    continue

        periodicity, sfm, zcr = _measure_transient_characteristics(mono, sr, t_sec, window_sec=0.042)
        if periodicity >= 0.22:
            continue
        if sfm <= 0.45:
            continue
        if zcr < 0.08:
            continue

        # Estimate optional stereo pan if stereo waveform is provided
        pan_val: float | None = None
        if stereo is not None and stereo.ndim == 2 and stereo.shape[0] == 2:
            s0 = max(0, int(round(t_sec * sr)))
            s1 = min(stereo.shape[1], int(round((t_sec + 0.055) * sr)))
            if s1 - s0 >= 32:
                l_rms = float(np.sqrt(np.mean(stereo[0, s0:s1] ** 2)))
                r_rms = float(np.sqrt(np.mean(stereo[1, s0:s1] ** 2)))
                pan_val = round(float(np.clip((r_rms - l_rms) / (r_rms + l_rms + 1e-9), -1.0, 1.0)), 3)

        # Confidence scaled smoothly inside [0.70, 0.85]
        score_strength = float(
            np.clip(
                0.45 * (1.0 - periodicity / 0.22)
                + 0.35 * np.clip((sfm - 0.45) / 0.40, 0.0, 1.0)
                + 0.20 * float(flux_norm[pk]),
                0.0,
                1.0,
            )
        )
        conf = round(0.70 + 0.15 * score_strength, 3)

        detected.append(
            RawNoteEvent(
                onset_sec=round(max(0.0, t_sec), 4),
                offset_sec=round(max(0.0, t_sec) + 0.060, 4),
                pitch_midi=55,
                confidence=conf,
                articulation_hint=ArticulationKind.DEAD_NOTE.value,
                articulations=[ArticulationKind.DEAD_NOTE],
                pan=pan_val,
                timbre_brightness=0.85,
                source_program_kind="guitar",
            )
        )

    return detected


def _track_note_pitch_cents(
    feats: _AudioFeatures,
    start_sec: float,
    end_sec: float,
    ref_midi: int,
    *,
    contour_probs: np.ndarray | None = None,
    contour_frame_dt: float | None = None,
    min_cents: float = -300.0,
    max_cents: float = 350.0,
    anchor_start: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track continuous sub-cent F0 trajectory relative to `ref_midi` over [start_sec, end_sec].

    Combines STFT harmonic-comb salience (harmonics 1..3 with fundamental gating) with
    optional Basic Pitch 264-bin contour posteriors, decoded via continuity-constrained DP
    and refined with parabolic peak interpolation.

    Returns `(frame_times_sec, cents_rel_ref, valid_mask)`.
    """
    n_frames_total = feats.times.size
    f0_idx = _sec_to_frame(start_sec, n_frames_total, feats.dt)
    f1_idx = min(n_frames_total, _sec_to_frame(end_sec, n_frames_total, feats.dt) + 1)
    if f1_idx - f0_idx < 3:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, np.zeros(0, dtype=bool)

    seg_times = feats.times[f0_idx:f1_idx]
    seg_mag = feats.mag_pitch[:, f0_idx:f1_idx]  # (F, T_seg)
    seg_rms = feats.frame_rms[f0_idx:f1_idx]
    n_bins, t_seg = seg_mag.shape

    step_c = 10.0
    grid_cents = np.arange(min_cents, max_cents + 0.5 * step_c, step_c, dtype=np.float64)
    n_states = grid_cents.size
    f_ref = _midi_to_hz(ref_midi)
    cand_freqs = f_ref * np.power(2.0, grid_cents / 1200.0)  # (S,)

    # Harmonic-comb salience (harmonics 1, 2, 3) via fast linear interpolation
    harm_weights = ((1, 1.00), (2, 0.50), (3, 0.25))
    comb = np.zeros((n_states, t_seg), dtype=np.float64)
    h1_energy = np.zeros((n_states, t_seg), dtype=np.float64)
    nyq = 0.46 * feats.sr
    w_total = np.zeros(n_states, dtype=np.float64)

    for h_num, w in harm_weights:
        hf = cand_freqs * h_num
        valid_h = hf < nyq
        if not np.any(valid_h):
            continue
        bins = hf / _PITCH_DF
        b0 = np.clip(np.floor(bins).astype(np.int64), 0, n_bins - 2)
        frac = np.clip(bins - b0, 0.0, 1.0)[:, None]
        vals = (1.0 - frac) * seg_mag[b0, :] + frac * seg_mag[b0 + 1, :]
        vals = np.where(valid_h[:, None], vals, 0.0)
        comb += w * vals
        w_total += np.where(valid_h, w, 0.0)
        if h_num == 1:
            h1_energy = vals

    comb /= np.maximum(w_total[:, None], 1e-6)
    # Fundamental gate so upper partials of lower polyphonic voices don't dominate
    fund_gate = np.clip(h1_energy / (0.18 * comb + 1e-9), 0.12, 1.0)
    stft_score = comb * fund_gate  # (S, T_seg)

    col_max = np.max(stft_score, axis=0, keepdims=True)
    stft_norm = np.where(col_max > 1e-9, stft_score / (col_max + 1e-9), 0.0)

    # Fuse Basic Pitch contour posteriors if available
    score = stft_norm
    if (
        contour_probs is not None
        and contour_probs.ndim == 2
        and contour_probs.shape[1] == 264
        and contour_probs.shape[0] > 0
        and contour_frame_dt
        and contour_frame_dt > 0.0
    ):
        bp_t_idx = np.clip(
            np.round(seg_times / float(contour_frame_dt)).astype(np.int64),
            0,
            contour_probs.shape[0] - 1,
        )
        bp_bins = _BP_BINS_PER_SEMITONE * ((ref_midi - _BP_MIDI_OFFSET) + grid_cents / 100.0)
        in_range = (bp_bins >= 0.0) & (bp_bins <= 263.0)
        b0_bp = np.clip(np.floor(bp_bins).astype(np.int64), 0, 262)
        frac_bp = np.clip(bp_bins - b0_bp, 0.0, 1.0)[:, None]
        # contour_probs[bp_t_idx] has shape (T_seg, 264) -> transpose to (264, T_seg)
        bp_sub = contour_probs[bp_t_idx].T.astype(np.float64)
        bp_vals = (1.0 - frac_bp) * bp_sub[b0_bp, :] + frac_bp * bp_sub[b0_bp + 1, :]
        bp_vals = np.where(in_range[:, None], bp_vals, 0.0)
        bp_max = np.max(bp_vals, axis=0, keepdims=True)
        bp_active = bp_max >= 0.12
        bp_norm = np.where(bp_active, bp_vals / (bp_max + 1e-9), 0.0)
        score = np.where(
            bp_active,
            stft_norm * (0.45 + 0.55 * bp_norm) + 0.28 * bp_norm,
            stft_norm,
        )

    # Continuity-constrained Viterbi DP across the 10-cent grid
    # Max jump +-50 cents per 5.8ms frame (~86 semitones/sec) prevents jumping to other strings.
    max_step_bins = 5
    dp = np.full((n_states, t_seg), -1e9, dtype=np.float64)
    back = np.zeros((n_states, t_seg), dtype=np.int32)

    if anchor_start:
        # Soft initial anchor near ref_midi (0 cents) so we lock onto this note's voice
        init_prior = -0.35 * ((grid_cents / 100.0) ** 2)
        dp[:, 0] = score[:, 0] + init_prior
    else:
        dp[:, 0] = score[:, 0]

    offsets = np.arange(-max_step_bins, max_step_bins + 1, dtype=np.int32)
    # Quadratic transition penalty favors smooth pitch evolution without hurting real fast bends
    trans_pen = 0.012 * (offsets.astype(np.float64) ** 2)

    for t in range(1, t_seg):
        prev_col = dp[:, t - 1]
        best_prev_val = np.full(n_states, -1e9, dtype=np.float64)
        best_prev_idx = np.arange(n_states, dtype=np.int32)
        for off, pen in zip(offsets, trans_pen):
            if off == 0:
                cand = prev_col - pen
                src = np.arange(n_states, dtype=np.int32)
            elif off > 0:
                cand = np.full(n_states, -1e9, dtype=np.float64)
                cand[off:] = prev_col[:-off] - pen
                src = np.clip(np.arange(n_states, dtype=np.int32) - off, 0, n_states - 1)
            else:
                k = -off
                cand = np.full(n_states, -1e9, dtype=np.float64)
                cand[:-k] = prev_col[k:] - pen
                src = np.clip(np.arange(n_states, dtype=np.int32) + k, 0, n_states - 1)
            better = cand > best_prev_val
            best_prev_val = np.where(better, cand, best_prev_val)
            best_prev_idx = np.where(better, src, best_prev_idx)
        dp[:, t] = score[:, t] + best_prev_val
        back[:, t] = best_prev_idx

    path = np.zeros(t_seg, dtype=np.int32)
    path[-1] = int(np.argmax(dp[:, -1]))
    for t in range(t_seg - 2, -1, -1):
        path[t] = back[path[t + 1], t + 1]

    # Parabolic sub-bin refinement on the raw STFT/fused score around the DP path
    cents = np.zeros(t_seg, dtype=np.float64)
    peak_salience = np.zeros(t_seg, dtype=np.float64)
    for t in range(t_seg):
        k = int(path[t])
        peak_salience[t] = float(stft_score[k, t])
        if 0 < k < n_states - 1:
            yl = float(score[k - 1, t])
            yc = float(score[k, t])
            yr = float(score[k + 1, t])
            denom = yl - 2.0 * yc + yr
            if abs(denom) > 1e-9 and yc >= yl and yc >= yr:
                delta = float(np.clip(0.5 * (yl - yr) / denom, -0.5, 0.5))
                cents[t] = grid_cents[k] + delta * step_c
            else:
                cents[t] = grid_cents[k]
        else:
            cents[t] = grid_cents[k]

    # Valid voicing mask: exclude silent release tail frames
    note_rms_peak = float(np.max(seg_rms)) if seg_rms.size else 0.0
    sal_peak = float(np.max(peak_salience)) if peak_salience.size else 0.0
    valid = (seg_rms >= max(1e-4, 0.10 * note_rms_peak)) & (peak_salience >= max(1e-5, 0.12 * sal_peak))
    return seg_times, cents, valid


def _attack_flux_at(feats: _AudioFeatures, onset_sec: float) -> float:
    n_f = feats.times.size
    lo = _sec_to_frame(onset_sec - 0.015, n_f, feats.dt)
    hi = min(n_f, _sec_to_frame(onset_sec + 0.025, n_f, feats.dt) + 1)
    if hi <= lo:
        return 0.0
    return float(np.max(feats.pick_flux[lo:hi]))


def _rms_bridge_ratio(feats: _AudioFeatures, prev: RawNoteEvent, curr: RawNoteEvent) -> float:
    """Return min_gap_rms / min(rms_prev_tail, rms_curr_body) across the prev->curr transition."""
    n_f = feats.times.size
    # Last 40ms of prev
    p_end = min(prev.offset_sec, curr.onset_sec)
    p_lo = _sec_to_frame(max(prev.onset_sec, p_end - 0.045), n_f, feats.dt)
    p_hi = min(n_f, _sec_to_frame(p_end, n_f, feats.dt) + 1)
    # First 60ms of curr
    c_lo = _sec_to_frame(curr.onset_sec, n_f, feats.dt)
    c_hi = min(n_f, _sec_to_frame(min(curr.offset_sec, curr.onset_sec + 0.065), n_f, feats.dt) + 1)
    # Transition bridge spanning [min(prev.offset, curr.onset) - 10ms, max(prev.offset, curr.onset) + 10ms]
    b_lo = _sec_to_frame(min(prev.offset_sec, curr.onset_sec) - 0.010, n_f, feats.dt)
    b_hi = min(n_f, _sec_to_frame(max(prev.offset_sec, curr.onset_sec) + 0.010, n_f, feats.dt) + 1)

    if p_hi <= p_lo or c_hi <= c_lo or b_hi <= b_lo:
        return 0.0
    rms_prev = float(np.mean(feats.frame_rms[p_lo:p_hi]))
    rms_curr = float(np.mean(feats.frame_rms[c_lo:c_hi]))
    ref = min(rms_prev, rms_curr)
    if ref <= 1e-6:
        return 0.0
    rms_min_bridge = float(np.min(feats.frame_rms[b_lo:b_hi]))
    return rms_min_bridge / ref


def _is_chord_flags(notes: list[RawNoteEvent], window_sec: float = 0.040) -> list[bool]:
    n = len(notes)
    flags = [False] * n
    for i in range(n):
        if ArticulationKind.DEAD_NOTE in notes[i].articulations:
            continue
        ti = notes[i].onset_sec
        for j in range(i + 1, n):
            if notes[j].onset_sec - ti > window_sec:
                break
            if ArticulationKind.DEAD_NOTE in notes[j].articulations:
                continue
            flags[i] = True
            flags[j] = True
    return flags


def _has_continuous_pitch_glide(
    feats: _AudioFeatures,
    prev: RawNoteEvent,
    curr: RawNoteEvent,
    *,
    contour_probs: np.ndarray | None,
    contour_frame_dt: float | None,
    min_intermediate_frames: int = 2,
) -> bool:
    """Verify actual spectral/contour energy traversing intermediate frequencies `prev` -> `curr`.

    Uses unconstrained per-frame peak lookup (no DP step cap) so discrete hammer-on / pull-off
    pitch jumps with zero intermediate energy are never mistaken for a continuous bend or slide.
    """
    dp = curr.pitch_midi - prev.pitch_midi
    if dp == 0:
        return False
    target_cents = float(dp * 100.0)
    win_start = max(prev.onset_sec, min(prev.offset_sec, curr.onset_sec) - 0.110)
    win_end = min(curr.offset_sec, curr.onset_sec + 0.085)
    if win_end - win_start < 0.045:
        return False

    n_frames_total = feats.times.size
    f0_idx = _sec_to_frame(win_start, n_frames_total, feats.dt)
    f1_idx = min(n_frames_total, _sec_to_frame(win_end, n_frames_total, feats.dt) + 1)
    if f1_idx - f0_idx < 5:
        return False

    seg_times = feats.times[f0_idx:f1_idx]
    seg_mag = feats.mag_pitch[:, f0_idx:f1_idx]
    seg_rms = feats.frame_rms[f0_idx:f1_idx]
    n_bins, t_seg = seg_mag.shape

    min_c = min(-60.0, target_cents - 60.0)
    max_c = max(60.0, target_cents + 60.0)
    step_c = 10.0
    grid_cents = np.arange(min_c, max_c + 0.5 * step_c, step_c, dtype=np.float64)
    n_states = grid_cents.size
    f_ref = _midi_to_hz(prev.pitch_midi)
    cand_freqs = f_ref * np.power(2.0, grid_cents / 1200.0)
    nyq = 0.46 * feats.sr

    comb = np.zeros((n_states, t_seg), dtype=np.float64)
    h1_e = np.zeros((n_states, t_seg), dtype=np.float64)
    w_tot = np.zeros(n_states, dtype=np.float64)
    for h_num, w in ((1, 1.00), (2, 0.50), (3, 0.25)):
        hf = cand_freqs * h_num
        valid_h = hf < nyq
        if not np.any(valid_h):
            continue
        bins = hf / _PITCH_DF
        b0 = np.clip(np.floor(bins).astype(np.int64), 0, n_bins - 2)
        frac = np.clip(bins - b0, 0.0, 1.0)[:, None]
        vals = (1.0 - frac) * seg_mag[b0, :] + frac * seg_mag[b0 + 1, :]
        vals = np.where(valid_h[:, None], vals, 0.0)
        comb += w * vals
        w_tot += np.where(valid_h, w, 0.0)
        if h_num == 1:
            h1_e = vals
    comb /= np.maximum(w_tot[:, None], 1e-6)
    score = comb * np.clip(h1_e / (0.18 * comb + 1e-9), 0.12, 1.0)

    # Fuse Basic Pitch contour posteriors if available
    if (
        contour_probs is not None
        and contour_probs.ndim == 2
        and contour_probs.shape[1] == 264
        and contour_probs.shape[0] > 0
        and contour_frame_dt
        and contour_frame_dt > 0.0
    ):
        bp_t_idx = np.clip(
            np.round(seg_times / float(contour_frame_dt)).astype(np.int64),
            0,
            contour_probs.shape[0] - 1,
        )
        bp_bins = _BP_BINS_PER_SEMITONE * ((prev.pitch_midi - _BP_MIDI_OFFSET) + grid_cents / 100.0)
        in_range = (bp_bins >= 0.0) & (bp_bins <= 263.0)
        b0_bp = np.clip(np.floor(bp_bins).astype(np.int64), 0, 262)
        frac_bp = np.clip(bp_bins - b0_bp, 0.0, 1.0)[:, None]
        bp_sub = contour_probs[bp_t_idx].T.astype(np.float64)
        bp_vals = (1.0 - frac_bp) * bp_sub[b0_bp, :] + frac_bp * bp_sub[b0_bp + 1, :]
        bp_vals = np.where(in_range[:, None], bp_vals, 0.0)
        bp_max = np.max(bp_vals, axis=0, keepdims=True)
        bp_active = bp_max >= 0.12
        bp_norm = np.where(bp_active, bp_vals / (bp_max + 1e-9), 0.0)
        score = np.where(bp_active, score * (0.55 + 0.45 * bp_norm), score)

    # Unconstrained per-frame argmax: in a discrete H/P, peak jumps straight from ~0c to ~target_cents
    # without genuinely peaking in the intermediate band.
    rms_peak = float(np.max(seg_rms)) if seg_rms.size else 0.0
    peak_idx = np.argmax(score, axis=0)
    peak_vals = score[peak_idx, np.arange(t_seg)]
    peak_cents = grid_cents[peak_idx]
    valid = (seg_rms >= max(1e-4, 0.12 * rms_peak)) & (peak_vals >= 0.15 * float(np.max(peak_vals) + 1e-9))
    if np.count_nonzero(valid) < 5:
        return False

    # Endpoint bins for verifying that intermediate glide frames genuinely dominate both endpoints
    idx_start = int(np.argmin(np.abs(grid_cents - 0.0)))
    idx_end = int(np.argmin(np.abs(grid_cents - target_cents)))

    if abs(dp) == 1:
        lo_z, hi_z = (28.0, 72.0) if dp > 0 else (-72.0, -28.0)
        req_frames = max(3, min_intermediate_frames)
    else:
        lo_z = min(0.0, target_cents) + 35.0
        hi_z = max(0.0, target_cents) - 35.0
        req_frames = max(2, min_intermediate_frames)

    best_run = 0
    cur_run = 0
    run_vals: list[float] = []
    best_vals: list[float] = []
    for t in range(t_seg):
        if not valid[t]:
            cur_run = 0
            run_vals = []
            continue
        c_val = float(peak_cents[t])
        # Intermediate peak must strictly dominate both endpoint bins (rules out crossfaded H/P!)
        end_max = max(float(score[idx_start, t]), float(score[idx_end, t]))
        if lo_z <= c_val <= hi_z and float(peak_vals[t]) > 1.15 * end_max:
            cur_run += 1
            run_vals.append(c_val)
            if cur_run > best_run:
                best_run = cur_run
                best_vals = list(run_vals)
        else:
            cur_run = 0
            run_vals = []

    if best_run < req_frames:
        return False

    glide_delta = best_vals[-1] - best_vals[0]
    if dp > 0 and glide_delta < 12.0:
        return False
    if dp < 0 and glide_delta > -12.0:
        return False

    vc = peak_cents[valid]
    start_med = float(np.median(vc[: min(3, vc.size)]))
    end_med = float(np.median(vc[-min(3, vc.size) :]))
    if abs(start_med) > 65.0:
        return False
    if abs(end_med - target_cents) > 75.0:
        return False
    return True


def _deduplicate_bend_splits(
    notes: list[RawNoteEvent],
    feats: _AudioFeatures,
    *,
    contour_probs: np.ndarray | None,
    contour_frame_dt: float | None,
) -> list[RawNoteEvent]:
    """Merge AMT bend-splits (e.g., base note + subsequent +1/+2st note on continuous upward glide)."""
    if len(notes) < 2:
        return notes

    is_chord = _is_chord_flags(notes)
    fluxes = [_attack_flux_at(feats, n.onset_sec) for n in notes]
    # Baseline local picked flux for normalizing low-attack thresholds
    non_zero_flux = [f for f in fluxes if f > 1e-6]
    global_med_flux = float(np.median(non_zero_flux)) if non_zero_flux else 0.0

    merged: list[RawNoteEvent] = []
    i = 0
    n = len(notes)
    while i < n:
        base = notes[i].model_copy(deep=True)
        if (
            is_chord[i]
            or ArticulationKind.DEAD_NOTE in base.articulations
            or base.pitch_midi < 50
        ):
            merged.append(base)
            i += 1
            continue

        base_flux = max(fluxes[i], 0.65 * global_med_flux)
        j = i + 1
        # Check if next note is a +1 or +2 semitone bend-split during continuous upward glide
        if j < n and not is_chord[j] and ArticulationKind.DEAD_NOTE not in notes[j].articulations:
            nxt = notes[j]
            dp = nxt.pitch_midi - base.pitch_midi
            gap = nxt.onset_sec - base.offset_sec
            if (
                dp in (1, 2)
                and -0.085 <= gap <= 0.045
                and (nxt.onset_sec - base.onset_sec) >= 0.045
                and base_flux > 1e-6
                and fluxes[j] < 0.45 * base_flux
                and _rms_bridge_ratio(feats, base, nxt) >= 0.15
                and _has_continuous_pitch_glide(
                    feats,
                    base,
                    nxt,
                    contour_probs=contour_probs,
                    contour_frame_dt=contour_frame_dt,
                    min_intermediate_frames=3,
                )
            ):
                base.offset_sec = round(max(base.offset_sec, nxt.offset_sec), 4)
                base.confidence = round(max(base.confidence, nxt.confidence), 3)
                j += 1
                # Also merge an immediate bend-release tail back down to base.pitch_midi
                if j < n and not is_chord[j] and ArticulationKind.DEAD_NOTE not in notes[j].articulations:
                    rel = notes[j]
                    gap2 = rel.onset_sec - base.offset_sec
                    if (
                        rel.pitch_midi == base.pitch_midi
                        and -0.085 <= gap2 <= 0.045
                        and fluxes[j] < 0.45 * base_flux
                        and _rms_bridge_ratio(feats, nxt, rel) >= 0.15
                        and _has_continuous_pitch_glide(
                            feats,
                            nxt,
                            rel,
                            contour_probs=contour_probs,
                            contour_frame_dt=contour_frame_dt,
                            min_intermediate_frames=2,
                        )
                    ):
                        base.offset_sec = round(max(base.offset_sec, rel.offset_sec), 4)
                        j += 1

        merged.append(base)
        i = j

    return merged


def _detect_bend_and_vibrato(
    ev: RawNoteEvent,
    feats: _AudioFeatures,
    *,
    contour_probs: np.ndarray | None,
    contour_frame_dt: float | None,
) -> tuple[bool, float | None, bool, bool]:
    """Return `(is_bend, bend_semitones, bend_release, is_vibrato)` for a single note."""
    dur = ev.duration_sec
    if dur < 0.12 or ArticulationKind.DEAD_NOTE in ev.articulations:
        return False, None, False, False

    seg_times, cents, valid = _track_note_pitch_cents(
        feats,
        ev.onset_sec,
        ev.offset_sec,
        ev.pitch_midi,
        contour_probs=contour_probs,
        contour_frame_dt=contour_frame_dt,
        min_cents=-180.0,
        max_cents=360.0,
        anchor_start=True,
    )
    if np.count_nonzero(valid) < 8:
        return False, None, False, False

    # Interpolate tiny gaps in valid mask for smooth trajectory analysis, restricted to valid span
    valid_indices = np.where(valid)[0]
    i_start = int(valid_indices[0])
    i_end = int(valid_indices[-1]) + 1
    t_rel = seg_times[i_start:i_end] - ev.onset_sec
    c_sub = cents[i_start:i_end].copy()
    v_sub = valid[i_start:i_end]
    if not np.all(v_sub):
        good = np.where(v_sub)[0]
        c_sub = np.interp(np.arange(c_sub.size), good, c_sub[good])

    if c_sub.size >= 3:
        c_smooth = ndimage.median_filter(c_sub, size=3, mode="nearest")
    else:
        c_smooth = c_sub

    # Baseline struck pitch in initial 0..28ms (short enough not to absorb immediate bend rise)
    base_mask = (t_rel >= 0.000) & (t_rel <= 0.028)
    if np.count_nonzero(base_mask) < 2:
        base_mask = np.arange(c_smooth.size) < min(3, c_smooth.size)
    c_base = float(np.median(c_smooth[base_mask]))
    if abs(c_base) > 65.0:
        return False, None, False, False

    rel = c_smooth - c_base
    dt = feats.dt

    # --- 1. Conservative Bend Detection (pitch >= 50) ---
    is_bend = False
    bend_semitones: float | None = None
    bend_release = False

    if ev.pitch_midi >= 50:
        # Ignore initial 20ms transient when searching for sustained bend peak
        post_idx = int(np.searchsorted(t_rel, 0.020))
        body = rel[post_idx:]
        body_abs = c_smooth[post_idx:]
        hold_frames = max(3, int(round(0.035 / dt)))  # >= 35ms sustained plateau
        if body.size >= hold_frames:
            # Sliding window 25th-percentile (robust sustained level held for >= 35ms)
            n_win = body.size - hold_frames + 1
            sustained = np.empty(n_win, dtype=np.float64)
            sustained_abs = np.empty(n_win, dtype=np.float64)
            for w_i in range(n_win):
                sustained[w_i] = float(np.percentile(body[w_i : w_i + hold_frames], 25))
                sustained_abs[w_i] = float(np.percentile(body_abs[w_i : w_i + hold_frames], 25))
            best_w = int(np.argmax(sustained))
            delta_cents = float(sustained[best_w])
            peak_abs = float(sustained_abs[best_w])
            peak_center_idx = post_idx + best_w + hold_frames // 2

            # Evaluate anti-vibrato asymmetry on the local bend neighborhood (+-180ms around
            # the bend peak) so an expressive bend inside a long sustained note is not diluted
            # by steady sustain tails before/after the bend, while periodic vibrato (4..8.5Hz)
            # still completes multiple negative troughs inside every 360ms window.
            win_half = int(round(0.180 / dt))
            loc_lo = max(0, best_w - win_half)
            loc_hi = min(body.size, best_w + hold_frames + win_half)
            loc_body = body[loc_lo:loc_hi]
            loc_abs = body_abs[loc_lo:loc_hi]

            min_post = float(np.percentile(loc_body, 5))
            min_abs = float(np.percentile(loc_abs, 5))
            mean_local = float(np.mean(loc_body))

            # Anti-vibrato checks:
            # 1) delta_cents >= +75 cents relative to baseline AND >= +68 cents above ref_midi
            #    (prevents negative-phase vibrato troughs from inflating delta_cents!)
            # 2) Strictly unidirectional / arch rise: never dips strongly negative like vibrato
            # 3) Positive local arch mean (>= 0.14 * delta_cents)
            # 4) Reject balanced multi-cycle zero-mean oscillation
            zc_around_mean = int(np.count_nonzero(np.diff(np.signbit(loc_body - mean_local))))
            is_symmetric_osc = (
                zc_around_mean >= 4
                and min_abs < -25.0
                and abs(float(np.mean(loc_abs))) < 40.0
            )

            if (
                delta_cents >= 75.0
                and peak_abs >= 68.0
                and min_post >= -45.0
                and abs(min(0.0, min_post)) < 0.35 * delta_cents
                and mean_local >= 0.14 * delta_cents
                and not is_symmetric_osc
            ):
                is_bend = True
                if delta_cents < 145.0:
                    bend_semitones = 0.5
                elif delta_cents < 260.0:
                    bend_semitones = 1.0
                else:
                    bend_semitones = 1.5

                # Bend-release check: smooth return within +-40c of baseline after peak
                tail_start = peak_center_idx + max(2, hold_frames // 2)
                if tail_start + 3 < rel.size and (t_rel[-1] - t_rel[peak_center_idx]) >= 0.055:
                    tail = rel[tail_start:]
                    end_window = tail[-max(3, int(round(0.025 / dt))) :]
                    end_level = float(np.median(end_window))
                    drop_from_peak = delta_cents - end_level
                    # Check no fresh pick re-attack inside the release descent
                    re_lo = _sec_to_frame(ev.onset_sec + t_rel[peak_center_idx] + 0.02, feats.times.size, dt)
                    re_hi = _sec_to_frame(ev.offset_sec - 0.01, feats.times.size, dt)
                    onset_flux = _attack_flux_at(feats, ev.onset_sec)
                    mid_flux = float(np.max(feats.pick_flux[re_lo : max(re_lo + 1, re_hi)])) if re_hi > re_lo else 0.0
                    no_repick = (onset_flux <= 1e-6) or (mid_flux < 0.65 * onset_flux)
                    if (
                        -45.0 <= end_level <= 40.0
                        and drop_from_peak >= max(45.0, 0.55 * delta_cents)
                        and no_repick
                    ):
                        bend_release = True

    if is_bend:
        return True, bend_semitones, bend_release, False

    # --- 2. Conservative Vibrato Detection (dur >= 0.28s, no monotonic bend) ---
    is_vibrato = False
    if dur >= 0.28:
        body_mask = (t_rel >= 0.020) & (t_rel <= max(0.025, dur - 0.010))
        if np.count_nonzero(body_mask) >= int(round(0.24 / dt)):
            vib_seg = rel[body_mask]
            mean_drift = float(np.mean(vib_seg))
            # Exclude monotonic pitch drift/bends
            if abs(mean_drift) < 45.0:
                detrended = signal.detrend(vib_seg, type="linear")
                # Low-pass smooth slightly (~12 Hz cutoff via 3-tap moving average) to reject frame jitter
                if detrended.size >= 5:
                    det_smooth = np.convolve(detrended, np.array([0.25, 0.50, 0.25]), mode="same")
                else:
                    det_smooth = detrended

                # Peak-to-peak excursion (95th - 5th percentile avoids single-sample spikes)
                p2p = float(np.percentile(det_smooth, 95) - np.percentile(det_smooth, 5))
                if 28.0 <= p2p <= 105.0:
                    # Zero-crossing cycle count (require >= 2.5 cycles -> >= 5 crossings)
                    zc_count = int(np.count_nonzero(np.diff(np.signbit(det_smooth))))
                    n_cycles = zc_count / 2.0
                    # Dominant modulation frequency via zero-padded FFT in 4.0..8.5 Hz band
                    n_fft_v = max(256, 1 << int(np.ceil(np.log2(det_smooth.size * 4))))
                    win_v = np.hanning(det_smooth.size)
                    spec_v = np.abs(np.fft.rfft(det_smooth * win_v, n=n_fft_v)) ** 2
                    freqs_v = np.fft.rfftfreq(n_fft_v, d=dt)
                    band_v = (freqs_v >= 4.0) & (freqs_v <= 8.5)
                    total_v = float(np.sum(spec_v[freqs_v >= 1.5])) + 1e-12
                    band_energy = float(np.sum(spec_v[band_v]))
                    if np.any(band_v):
                        peak_f = float(freqs_v[band_v][int(np.argmax(spec_v[band_v]))])
                    else:
                        peak_f = 0.0

                    if (
                        n_cycles >= 2.5
                        and 4.0 <= peak_f <= 8.5
                        and (band_energy / total_v) >= 0.45
                    ):
                        is_vibrato = True

    return False, None, False, is_vibrato


def _detect_slide_in_or_out(
    ev: RawNoteEvent,
    feats: _AudioFeatures,
    *,
    contour_probs: np.ndarray | None,
    contour_frame_dt: float | None,
) -> Literal["in_up", "out_down"] | None:
    """Detect rapid slide-in from below (`in_up`) or slide-off downward (`out_down`)."""
    if ArticulationKind.DEAD_NOTE in ev.articulations or ev.pitch_midi < 45:
        return None
    dur = ev.duration_sec
    if dur < 0.12:
        return None

    seg_times, cents, valid = _track_note_pitch_cents(
        feats,
        ev.onset_sec,
        ev.offset_sec,
        ev.pitch_midi,
        contour_probs=contour_probs,
        contour_frame_dt=contour_frame_dt,
        min_cents=-380.0,
        max_cents=200.0,
        anchor_start=False,
    )
    if np.count_nonzero(valid) < 8:
        return None

    t_rel = seg_times - ev.onset_sec

    # 1. Slide in_up: rapid upward glide >= 150 cents in initial 30..85ms into steady pitch
    steady_mask = valid & (t_rel >= 0.080) & (t_rel <= min(dur - 0.015, 0.240))
    init_mask = valid & (t_rel >= 0.000) & (t_rel <= 0.080)
    if np.count_nonzero(steady_mask) >= 4 and np.count_nonzero(init_mask) >= 4:
        c_steady = float(np.median(cents[steady_mask]))
        if abs(c_steady) <= 55.0:
            c_init = cents[init_mask]
            start_c = float(np.median(c_init[: min(2, c_init.size)]))
            end_init_c = float(np.median(c_init[-min(2, c_init.size) :]))
            rise = c_steady - start_c
            # Require monotonic upward trajectory starting >= 150c below steady target
            diffs = np.diff(c_init)
            pos_frac = float(np.mean(diffs >= -8.0)) if diffs.size > 0 else 0.0
            if rise >= 150.0 and abs(end_init_c - c_steady) <= 55.0 and pos_frac >= 0.72:
                return "in_up"

    # 2. Slide out_down: rapid downward fall >= 150 cents in final 40..100ms (not bend_release)
    if dur >= 0.16 and not ev.bend_release:
        mid_mask = valid & (t_rel >= 0.035) & (t_rel <= max(0.045, dur - 0.100))
        tail_mask = valid & (t_rel >= max(0.050, dur - 0.100)) & (t_rel <= dur)
        if np.count_nonzero(mid_mask) >= 4 and np.count_nonzero(tail_mask) >= 4:
            c_mid = float(np.median(cents[mid_mask]))
            c_tail = cents[tail_mask]
            end_c = float(np.median(c_tail[-min(2, c_tail.size) :]))
            fall = c_mid - end_c
            diffs = np.diff(c_tail)
            neg_frac = float(np.mean(diffs <= 8.0)) if diffs.size > 0 else 0.0
            if abs(c_mid) <= 65.0 and fall >= 150.0 and neg_frac >= 0.72:
                return "out_down"

    return None


def _detect_palm_mute(ev: RawNoteEvent, feats: _AudioFeatures) -> bool:
    """Detect damped low/mid palm-muted guitar chug (`pitch <= 58`).

    Requires both a clean fundamental percussive thump (80..380 Hz) AND rapid damping
    (upper-harmonic >1800 Hz decay ratio_50ms / ratio_15ms < 0.35 or heavily lowpass-damped
    spectrum combined with damped sustain envelope so open ringing strings are never flagged).
    """
    if ev.pitch_midi > 58 or ArticulationKind.DEAD_NOTE in ev.articulations:
        return False
    if ArticulationKind.BEND in ev.articulations or ArticulationKind.VIBRATO in ev.articulations:
        return False

    n_f = feats.times.size
    freqs_s = np.arange(feats.mag_short.shape[0], dtype=np.float32) * _SHORT_DF
    f0 = _midi_to_hz(ev.pitch_midi)

    low_mask = (freqs_s >= max(65.0, 0.75 * f0)) & (freqs_s <= min(420.0, max(380.0, 2.5 * f0)))
    hi_mask = (freqs_s >= 1800.0) & (freqs_s <= 7500.0)
    mid_hi_mask = (freqs_s >= max(650.0, 3.5 * f0)) & (freqs_s <= 7500.0)
    all_mask = (freqs_s >= 65.0) & (freqs_s <= 7500.0)

    def _window_energy(t0: float, t1: float, fmask: np.ndarray) -> float:
        a = _sec_to_frame(t0, n_f, feats.dt)
        b = min(n_f, _sec_to_frame(t1, n_f, feats.dt) + 1)
        if b <= a or not np.any(fmask):
            return 0.0
        sub = feats.mag_short[fmask, a:b]
        # Total Parseval band power per frame, averaged across frames in the window
        return float(np.mean(np.sum(sub * sub, axis=0)))

    # Measure attack window (5..28ms, centered ~15ms) and damped window (45..95ms, centered ~65ms)
    e_low_15 = _window_energy(ev.onset_sec + 0.005, ev.onset_sec + 0.028, low_mask)
    e_all_15 = _window_energy(ev.onset_sec + 0.005, ev.onset_sec + 0.032, all_mask)
    if e_all_15 <= 1e-10 or e_low_15 <= 1e-10:
        return False

    # Fundamental thump must be substantial in the attack
    if (e_low_15 / (e_all_15 + 1e-12)) < 0.30:
        return False

    e_hi_15 = _window_energy(ev.onset_sec + 0.005, ev.onset_sec + 0.028, hi_mask)
    e_hi_50 = _window_energy(ev.onset_sec + 0.045, ev.onset_sec + 0.095, hi_mask)
    e_low_50 = _window_energy(ev.onset_sec + 0.045, ev.onset_sec + 0.095, low_mask)
    e_mh_15 = _window_energy(ev.onset_sec + 0.010, ev.onset_sec + 0.032, mid_hi_mask)
    e_mh_50 = _window_energy(ev.onset_sec + 0.050, ev.onset_sec + 0.095, mid_hi_mask)

    # Use RMS amplitude ratios so upper-harmonic energy is physically comparable to fundamental
    ratio_15 = float(np.sqrt(e_hi_15 / (e_low_15 + 1e-12)))
    ratio_50 = float(np.sqrt(e_hi_50 / (e_low_50 + 1e-12)))
    mh_decay = float(np.sqrt(e_mh_50 / (e_mh_15 + 1e-12)))

    # Check overall sustain envelope damping (rejects open ringing strings!)
    # Clamp late window to note offset so rapid sequential 8th/16th chugs don't include the next hit
    late_end = min(ev.onset_sec + 0.145, max(ev.onset_sec + 0.095, ev.offset_sec))
    late_start = min(ev.onset_sec + 0.072, late_end - 0.015)
    a_early = _sec_to_frame(ev.onset_sec + 0.008, n_f, feats.dt)
    b_early = min(n_f, _sec_to_frame(ev.onset_sec + 0.045, n_f, feats.dt) + 1)
    a_late = _sec_to_frame(late_start, n_f, feats.dt)
    b_late = min(n_f, _sec_to_frame(late_end, n_f, feats.dt) + 1)
    if b_early <= a_early or b_late <= a_late:
        return False

    rms_early = float(np.mean(feats.frame_rms[a_early:b_early]))
    rms_late = float(np.mean(feats.frame_rms[a_late:b_late]))
    if rms_early <= 1e-5:
        return False
    sustain_ratio = rms_late / rms_early

    # Open ringing strings sustain strongly (sustain_ratio >= 0.55) AND keep ringing harmonics.
    if sustain_ratio >= 0.52:
        return False

    # Case A: Pick attack had >1800Hz upper-harmonic content that decayed rapidly (ratio_50 / ratio_15 < 0.35)
    if ratio_15 >= 0.015 and (ratio_50 / (ratio_15 + 1e-12)) < 0.35 and mh_decay < 0.55:
        return True

    # Case B: Heavily lowpass-damped chug (almost no >1800Hz energy even at 15ms) with fast damped decay
    if ratio_15 < 0.05 and ratio_50 < 0.02 and sustain_ratio < 0.48 and mh_decay < 0.55:
        return True

    return False


def _detect_natural_harmonic(
    ev: RawNoteEvent,
    feats: _AudioFeatures,
    harmonic_nodes: set[int],
) -> bool:
    """Detect conservative high-Q natural harmonic matching an open-string harmonic node."""
    if ev.pitch_midi < 56 or ev.pitch_midi not in harmonic_nodes:
        return False
    if any(
        k in ev.articulations
        for k in (
            ArticulationKind.DEAD_NOTE,
            ArticulationKind.BEND,
            ArticulationKind.PALM_MUTE,
            ArticulationKind.HAMMER_ON,
            ArticulationKind.PULL_OFF,
            ArticulationKind.SLIDE,
            ArticulationKind.TAP,
        )
    ):
        return False
    if ev.duration_sec < 0.12:
        return False

    n_f = feats.times.size
    a = _sec_to_frame(ev.onset_sec + 0.030, n_f, feats.dt)
    b = min(n_f, _sec_to_frame(min(ev.offset_sec, ev.onset_sec + 0.220), n_f, feats.dt) + 1)
    if b - a < 3:
        return False

    spec = np.mean(feats.mag_pitch[:, a:b], axis=1).astype(np.float64)
    n_bins = spec.size
    f0 = _midi_to_hz(ev.pitch_midi)
    bin_f0 = int(round(f0 / _PITCH_DF))
    if bin_f0 < 4 or bin_f0 >= n_bins - 4:
        return False

    # Measure narrowband peak at f0 vs upper harmonics h2..h4
    def _harm_peak(freq: float) -> float:
        if freq >= 0.46 * feats.sr:
            return 0.0
        lo = max(1, int(np.floor((freq * 0.97) / _PITCH_DF)))
        hi = min(n_bins - 1, int(np.ceil((freq * 1.03) / _PITCH_DF)))
        return float(np.max(spec[lo : hi + 1]))

    p1 = _harm_peak(f0)
    if p1 <= 1e-6:
        return False
    p2 = _harm_peak(2.0 * f0)
    p3 = _harm_peak(3.0 * f0)
    p4 = _harm_peak(4.0 * f0)

    # Natural harmonics exhibit pure bell-like sine concentration (heavily suppressed upper partials
    # compared to normal plucked notes where h2/h1 ~ 0.35-0.55 and h3/h1 ~ 0.15-0.30).
    if (p2 / p1) >= 0.18 or (p3 / p1) >= 0.12 or ((p2 + p3 + p4) / p1) >= 0.26:
        return False

    # High-Q narrowband peak sharpness vs local spectral floor around f0
    fl_lo = max(1, bin_f0 - 18)
    fl_hi = min(n_bins, bin_f0 + 19)
    local_med = float(np.median(spec[fl_lo:fl_hi])) + 1e-9
    q_sharpness = p1 / local_med
    if q_sharpness < 20.0:
        return False

    # Weak woody low-frequency body energy below 0.65 * f0
    sub_lo = max(1, int(round(75.0 / _PITCH_DF)))
    sub_hi = max(sub_lo + 1, int(round((0.65 * f0) / _PITCH_DF)))
    sub_energy = float(np.sqrt(np.mean(spec[sub_lo:sub_hi] ** 2)))
    if sub_energy > 0.10 * p1:
        return False

    return True


def _add_articulation(ev: RawNoteEvent, kind: ArticulationKind) -> None:
    if kind not in ev.articulations:
        ev.articulations.append(kind)


def _sync_articulation_hint(ev: RawNoteEvent) -> None:
    # Deduplicate while preserving deterministic priority order
    seen: set[ArticulationKind] = set()
    unique: list[ArticulationKind] = []
    for k in ev.articulations:
        if k not in seen:
            seen.add(k)
            unique.append(k)
    # Only preserve legacy DEAD_NOTE hint; never promote unverified upstream hints (e.g. raw Basic Pitch bend)
    # that did not pass our conservative acoustic detectors.
    if not unique and ev.articulation_hint == ArticulationKind.DEAD_NOTE.value:
        unique.append(ArticulationKind.DEAD_NOTE)
    ev.articulations = unique
    if not unique:
        ev.articulation_hint = None
        return
    for pref in _HINT_PRIORITY:
        if pref in unique:
            ev.articulation_hint = pref.value
            return
    ev.articulation_hint = unique[0].value


def annotate_guitar_articulations(
    raw_notes: list[RawNoteEvent],
    guitar_wav_path: Path | str | None,
    *,
    contour_probs: np.ndarray | None = None,
    contour_frame_dt: float | None = None,
    setup_open_midi: list[int] | None = None,
    detect_dead_notes: bool = True,
) -> list[RawNoteEvent]:
    """Annotate `RawNoteEvent`s with conservative, acoustically verified guitar articulations."""
    notes = [ev.model_copy(deep=True) for ev in raw_notes]
    notes.sort(key=lambda e: (e.onset_sec, e.pitch_midi))

    # Preserve any pre-tagged dead_note hints
    for ev in notes:
        if ev.articulation_hint == ArticulationKind.DEAD_NOTE.value:
            _add_articulation(ev, ArticulationKind.DEAD_NOTE)

    if guitar_wav_path is None or not Path(guitar_wav_path).is_file():
        for ev in notes:
            _sync_articulation_hint(ev)
        return notes

    mono, sr = load_audio(guitar_wav_path, target_sr=_SR, mono=True)
    if mono.size < 512 or float(np.max(np.abs(mono))) < 1e-5:
        for ev in notes:
            _sync_articulation_hint(ev)
        return notes

    feats = _compute_audio_features(mono, sr=sr)

    # 1. Classify existing short unpitched percussive events as DEAD_NOTE
    for ev in notes:
        if ArticulationKind.DEAD_NOTE in ev.articulations:
            continue
        if ev.duration_sec <= 0.18:
            periodicity, sfm, zcr = _measure_transient_characteristics(
                mono, sr, ev.onset_sec, window_sec=min(0.050, max(0.032, ev.duration_sec))
            )
            if periodicity < 0.22 and sfm > 0.45 and zcr >= 0.08:
                _add_articulation(ev, ArticulationKind.DEAD_NOTE)

    # Optionally detect un-annotated broadband percussive dead-note spikes
    if detect_dead_notes:
        extra_dead = detect_dead_note_events(mono, notes, sr=sr)
        if extra_dead:
            notes.extend(extra_dead)
            notes.sort(key=lambda e: (e.onset_sec, e.pitch_midi))

    if not notes:
        return notes

    # 2. Bend-split deduplication (merge continuous upward bend split across +1/+2 semitones)
    notes = _deduplicate_bend_splits(
        notes,
        feats,
        contour_probs=contour_probs,
        contour_frame_dt=contour_frame_dt,
    )

    is_chord = _is_chord_flags(notes)
    fluxes = [_attack_flux_at(feats, n.onset_sec) for n in notes]
    non_zero_flux = [f for f in fluxes if f > 1e-6]
    global_med_flux = float(np.median(non_zero_flux)) if non_zero_flux else 0.0

    # 3. Bend & Vibrato detection (mutually exclusive; vibrato never triggers bend)
    for ev in notes:
        is_bend, bend_st, bend_rel, is_vib = _detect_bend_and_vibrato(
            ev,
            feats,
            contour_probs=contour_probs,
            contour_frame_dt=contour_frame_dt,
        )
        if is_bend and bend_st is not None:
            _add_articulation(ev, ArticulationKind.BEND)
            ev.bend_semitones = bend_st
            ev.bend_release = bend_rel
        elif is_vib:
            _add_articulation(ev, ArticulationKind.VIBRATO)

    # 4. Slide (shift) + Hammer-On / Pull-Off detection on consecutive single non-chord notes
    prev_picked_flux = global_med_flux
    prev_single_idx: int | None = None

    for i, curr in enumerate(notes):
        if ArticulationKind.DEAD_NOTE in curr.articulations or is_chord[i]:
            prev_single_idx = None
            if not (ArticulationKind.DEAD_NOTE in curr.articulations):
                prev_picked_flux = max(fluxes[i], 0.5 * global_med_flux)
            continue

        if prev_single_idx is None:
            prev_single_idx = i
            prev_picked_flux = max(fluxes[i], 0.5 * global_med_flux)
            continue

        prev = notes[prev_single_idx]
        gap = curr.onset_sec - prev.offset_sec
        ioi = curr.onset_sec - prev.onset_sec
        dp = curr.pitch_midi - prev.pitch_midi

        # Reset phrase reference on long rest gap
        if gap > 0.35:
            prev_picked_flux = max(fluxes[i], 0.5 * global_med_flux)
            prev_single_idx = i
            continue

        ref_flux = max(prev_picked_flux, fluxes[prev_single_idx], 0.45 * global_med_flux)
        is_legato_tagged = False

        if ioi >= 0.035 and -0.025 <= gap <= 0.040 and 1 <= abs(dp) <= 7 and ref_flux > 1e-6:
            flux_ratio = fluxes[i] / ref_flux
            bridge = _rms_bridge_ratio(feats, prev, curr)

            # 4a. Shift slide: continuous intermediate pitch contour + low re-pick flux
            if (
                flux_ratio < 0.55
                and bridge >= 0.15
                and _has_continuous_pitch_glide(
                    feats,
                    prev,
                    curr,
                    contour_probs=contour_probs,
                    contour_frame_dt=contour_frame_dt,
                )
            ):
                _add_articulation(curr, ArticulationKind.SLIDE)
                curr.slide_type = "shift"
                is_legato_tagged = True
            # 4b. Hammer-on / Pull-off: discrete jump (1..5 semitones), low onset flux (<0.50), continuous RMS bridge
            elif gap <= 0.035 and 1 <= abs(dp) <= 5 and flux_ratio < 0.50 and bridge >= 0.15:
                if dp > 0:
                    _add_articulation(curr, ArticulationKind.HAMMER_ON)
                else:
                    _add_articulation(curr, ArticulationKind.PULL_OFF)
                is_legato_tagged = True

        if not is_legato_tagged:
            prev_picked_flux = max(fluxes[i], 0.5 * global_med_flux)
        prev_single_idx = i

    # 5. Slide in_up / out_down for notes without shift slide
    for i, ev in enumerate(notes):
        if ArticulationKind.SLIDE in ev.articulations or ArticulationKind.DEAD_NOTE in ev.articulations:
            continue
        if is_chord[i]:
            continue
        if ArticulationKind.HAMMER_ON in ev.articulations or ArticulationKind.PULL_OFF in ev.articulations:
            continue
        s_type = _detect_slide_in_or_out(
            ev,
            feats,
            contour_probs=contour_probs,
            contour_frame_dt=contour_frame_dt,
        )
        if s_type is not None:
            _add_articulation(ev, ArticulationKind.SLIDE)
            ev.slide_type = s_type

    # 6. Tapping detection: rapid legato sequence (IOI <= 140ms) with upward leap >= +5st,
    # low pick-attack flux (< 0.55), immediately followed (<= 160ms) by pull-off leap <= -4st.
    single_indices = [
        idx
        for idx, ev in enumerate(notes)
        if not is_chord[idx] and ArticulationKind.DEAD_NOTE not in ev.articulations
    ]
    ref_flux_tap = global_med_flux
    for k in range(1, len(single_indices) - 1):
        i_prev = single_indices[k - 1]
        i_curr = single_indices[k]
        i_next = single_indices[k + 1]
        ev_prev = notes[i_prev]
        ev_curr = notes[i_curr]
        ev_next = notes[i_next]

        # Track most recent clearly picked note flux for normalization
        if (
            ArticulationKind.HAMMER_ON not in ev_prev.articulations
            and ArticulationKind.PULL_OFF not in ev_prev.articulations
            and ArticulationKind.TAP not in ev_prev.articulations
            and fluxes[i_prev] > 0.35 * global_med_flux
        ):
            ref_flux_tap = max(fluxes[i_prev], 0.5 * global_med_flux)

        ioi_in = ev_curr.onset_sec - ev_prev.onset_sec
        ioi_out = ev_next.onset_sec - ev_curr.onset_sec
        dp_up = ev_curr.pitch_midi - ev_prev.pitch_midi
        dp_down = ev_next.pitch_midi - ev_curr.pitch_midi
        gap_in = ev_curr.onset_sec - ev_prev.offset_sec
        gap_out = ev_next.onset_sec - ev_curr.offset_sec

        if (
            0.025 <= ioi_in <= 0.140
            and 0.025 <= ioi_out <= 0.160
            and gap_in <= 0.045
            and gap_out <= 0.045
            and dp_up >= 5
            and dp_down <= -4
            and ref_flux_tap > 1e-6
            and fluxes[i_curr] < 0.55 * ref_flux_tap
            and fluxes[i_next] < 0.55 * ref_flux_tap
            and _rms_bridge_ratio(feats, ev_prev, ev_curr) >= 0.12
            and _rms_bridge_ratio(feats, ev_curr, ev_next) >= 0.12
        ):
            if ArticulationKind.HAMMER_ON in ev_curr.articulations:
                ev_curr.articulations.remove(ArticulationKind.HAMMER_ON)
            _add_articulation(ev_curr, ArticulationKind.TAP)
            _add_articulation(ev_next, ArticulationKind.PULL_OFF)

    # 7. Palm Mute & Natural Harmonic detection
    harmonic_nodes: set[int] = set()
    open_sets = (tuple(setup_open_midi),) if setup_open_midi else _DEFAULT_HARMONIC_OPEN_SETS
    for opens in open_sets:
        for om in opens:
            harmonic_nodes.add(int(om) + 12)
            harmonic_nodes.add(int(om) + 19)
            harmonic_nodes.add(int(om) + 24)

    for ev in notes:
        if _detect_palm_mute(ev, feats):
            _add_articulation(ev, ArticulationKind.PALM_MUTE)
        if _detect_natural_harmonic(ev, feats, harmonic_nodes):
            _add_articulation(ev, ArticulationKind.HARMONIC)

    # 8. Sync legacy articulation_hint on every event
    for ev in notes:
        _sync_articulation_hint(ev)

    return notes
