"""Hybrid Neural+Contour Ensemble Transcriber (YourMT3+ & Basic Pitch ONNX).

Combines:
1. YourMT3+ GPU transformer (GM-aware polyphonic transcription + low-6th-string recovery)
2. Basic Pitch ONNX posteriors (`note_probs`, `onset_probs`, 33-cent `contour_probs`)
3. Stage 2 Demucs `stem_envelopes.npz` & `guitar_lead_aux.wav` spillover recovery
4. Stereo L/R `pan`, harmonic `timbre_brightness`, conservative `dead_note` (`X`) detection,
   and acoustic articulation annotation (`articulation.py`).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

from app.domain.models import ArticulationKind, RawNoteEvent
from app.pipeline.articulation import annotate_guitar_articulations, detect_dead_note_events
from app.pipeline.dsp import load_audio, save_wav
from app.pipeline.transcriber.oss_backends import (
    BASIC_PITCH_MIDI_OFFSET,
    GUITAR_MAX_MIDI,
    GUITAR_MIN_MIDI,
    BasicPitchTranscriber,
    YourMT3Transcriber,
    _merge_sustain_fragments,
    _midi_to_hz,
    _suppress_harmonic_ghosts,
    load_stem_envelopes,
    stem_envelope_level,
)

_ANALYSIS_SR = 22050
_ANALYSIS_NFFT = 2048
_ANALYSIS_HOP = 256


def _compute_rms_curve(mono: np.ndarray, sr: int, hop_samples: int = 256) -> tuple[np.ndarray, float]:
    """Compute short-window RMS envelope with spacing `hop_samples / sr`."""
    n = mono.size
    if n < 64:
        return np.zeros(1, dtype=np.float32), hop_samples / float(sr)
    win = min(1024, n)
    sq = mono.astype(np.float64) ** 2
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    centers = np.arange(0, n, hop_samples, dtype=np.int64)
    half_w = win // 2
    starts = np.clip(centers - half_w, 0, n)
    ends = np.clip(centers + half_w, 0, n)
    counts = np.maximum(1, ends - starts)
    rms = np.sqrt(np.maximum(0.0, (csum[ends] - csum[starts]) / counts)).astype(np.float32)
    return rms, hop_samples / float(sr)


def _local_rms_level(rms_env: np.ndarray, rms_dt: float, start_sec: float, end_sec: float) -> float:
    if rms_env.size == 0:
        return 0.0
    lo = max(0, min(rms_env.size - 1, int(round(start_sec / rms_dt))))
    hi = max(lo + 1, min(rms_env.size, int(round(min(end_sec, start_sec + 0.18) / rms_dt)) + 1))
    return float(np.mean(rms_env[lo:hi]))


def _bp_note_prob(
    note_probs: np.ndarray | None,
    frame_dt: float | None,
    pitch_midi: int,
    start_sec: float,
    end_sec: float,
) -> float | None:
    """Query Basic Pitch posterior probability for `pitch_midi` during [start_sec, min(end_sec, start+0.25)]."""
    if note_probs is None or frame_dt is None or frame_dt <= 0.0 or note_probs.ndim != 2:
        return None
    p_idx = pitch_midi - BASIC_PITCH_MIDI_OFFSET
    if not (0 <= p_idx < note_probs.shape[1]):
        return 0.0
    n_t = note_probs.shape[0]
    if n_t == 0:
        return 0.0
    lo = max(0, min(n_t - 1, int(round((start_sec - 0.025) / frame_dt))))
    hi = max(lo + 1, min(n_t, int(round((min(end_sec + 0.015, start_sec + 0.250)) / frame_dt)) + 1))
    seg = note_probs[lo:hi, p_idx].astype(np.float64)
    if seg.size == 0:
        return 0.0
    if seg.size >= 3:
        # 3-frame moving average (~35ms) rejects single-frame spikes while preserving rapid notes
        smoothed = np.convolve(seg, np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]), mode="valid")
        return float(np.max(smoothed))
    return float(np.max(seg))


def _annotate_pan_and_timbre(
    events: list[RawNoteEvent],
    stereo: np.ndarray,
    sr: int = _ANALYSIS_SR,
) -> None:
    """Populate per-note stereo `pan` ([-1, +1]) and `timbre_brightness` ([0, 1]) in place."""
    if not events or stereo.ndim != 2 or stereo.shape[0] != 2 or stereo.shape[1] < 256:
        return

    mono = 0.5 * (stereo[0] + stereo[1])
    nperseg = min(_ANALYSIS_NFFT, stereo.shape[1])
    noverlap = max(0, nperseg - min(_ANALYSIS_HOP, nperseg - 1))

    _, times, z_l = signal.stft(
        stereo[0].astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=_ANALYSIS_NFFT,
        padded=True,
        boundary="zeros",
    )
    _, _, z_r = signal.stft(
        stereo[1].astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=_ANALYSIS_NFFT,
        padded=True,
        boundary="zeros",
    )
    _, _, z_m = signal.stft(
        mono.astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=_ANALYSIS_NFFT,
        padded=True,
        boundary="zeros",
    )

    p_l = (np.abs(z_l) ** 2).astype(np.float64)
    p_r = (np.abs(z_r) ** 2).astype(np.float64)
    p_m = (np.abs(z_m) ** 2).astype(np.float64)
    n_bins, n_frames = p_m.shape
    if n_frames == 0:
        return
    dt = float(times[1] - times[0]) if n_frames >= 2 else (_ANALYSIS_HOP / float(sr))
    df = sr / float(_ANALYSIS_NFFT)
    freqs = np.arange(n_bins, dtype=np.float64) * df
    nyq = 0.47 * sr

    for ev in events:
        if ArticulationKind.DEAD_NOTE in ev.articulations:
            continue
        f0 = _midi_to_hz(ev.pitch_midi)
        t_end_pan = min(ev.offset_sec, ev.onset_sec + 0.150)
        t_end_tim = min(ev.offset_sec, ev.onset_sec + 0.180)
        a = max(0, min(n_frames - 1, int(round(ev.onset_sec / dt))))
        b_pan = max(a + 1, min(n_frames, int(round(t_end_pan / dt)) + 1))
        b_tim = max(a + 1, min(n_frames, int(round(t_end_tim / dt)) + 1))

        # 1. Band-filtered L/R pan around fundamental + 2nd harmonic (+-0.45 semitones)
        e_l = 0.0
        e_r = 0.0
        for h in (1.0, 2.0):
            fh = f0 * h
            if fh >= nyq:
                break
            hw = fh * (2.0 ** (0.45 / 12.0) - 1.0)
            b0 = max(1, int(np.floor((fh - hw) / df)))
            b1 = min(n_bins - 1, int(np.ceil((fh + hw) / df)))
            e_l += float(np.sum(p_l[b0 : b1 + 1, a:b_pan]))
            e_r += float(np.sum(p_r[b0 : b1 + 1, a:b_pan]))
        l_rms = float(np.sqrt(max(0.0, e_l)))
        r_rms = float(np.sqrt(max(0.0, e_r)))
        if (l_rms + r_rms) > 1e-8:
            ev.pan = round(float(np.clip((r_rms - l_rms) / (r_rms + l_rms + 1e-9), -1.0, 1.0)), 3)
        else:
            ev.pan = 0.0

        # 2. Normalized timbre_brightness in [0.0, 1.0] (upper-harmonic ratio + spectral centroid)
        f_lo_min = max(65.0, 0.80 * f0)
        f_split = min(nyq * 0.85, 3.20 * f0)
        f_hi_max = min(nyq, 10.0 * f0)
        b_lo0 = max(1, int(np.floor(f_lo_min / df)))
        b_sp = max(b_lo0 + 1, min(n_bins - 1, int(np.round(f_split / df))))
        b_hi1 = max(b_sp + 1, min(n_bins, int(np.ceil(f_hi_max / df)) + 1))

        mean_pow = np.mean(p_m[:, a:b_tim], axis=1)
        e_low = float(np.sum(mean_pow[b_lo0:b_sp]))
        e_high = float(np.sum(mean_pow[b_sp:b_hi1]))
        tot_e = e_low + e_high
        if tot_e > 1e-10:
            upper_ratio = e_high / tot_e
            band_pow = mean_pow[b_lo0:b_hi1]
            centroid = float(np.sum(freqs[b_lo0:b_hi1] * band_pow) / (np.sum(band_pow) + 1e-12))
            centroid_norm = float(np.clip((centroid / max(f0, 70.0) - 1.0) / 5.0, 0.0, 1.0))
            brightness = float(np.clip(0.65 * upper_ratio + 0.35 * centroid_norm, 0.0, 1.0))
            ev.timbre_brightness = round(brightness, 3)
        else:
            ev.timbre_brightness = 0.5


def _find_dropout_intervals(
    lead_aux_mono: np.ndarray,
    sr: int,
    ymt_kept_notes: list[RawNoteEvent],
    *,
    min_interval_sec: float = 0.30,
    merge_gap_sec: float = 1.50,
    pad_sec: float = 0.35,
) -> list[tuple[float, float, list[tuple[float, float]]]]:
    """Find contiguous high-energy intervals in `lead_aux` where YourMT3+ produced zero notes.

    Returns list of `(padded_start, padded_end, [(core_start, core_end), ...])`.
    """
    hop = int(round(0.050 * sr))  # 50ms
    rms, dt = _compute_rms_curve(lead_aux_mono, sr, hop_samples=hop)
    if rms.size < 6:
        return []
    pos = rms[rms > 1e-5]
    if pos.size == 0:
        return []
    rms_thresh = max(0.020, 0.15 * float(np.percentile(pos, 95)))
    active = rms >= rms_thresh

    # Mask out frames within +-0.40s of any YourMT3+ note
    ymt_onsets = np.array([n.onset_sec for n in ymt_kept_notes], dtype=np.float64)
    if ymt_onsets.size > 0:
        times = np.arange(rms.size, dtype=np.float64) * dt
        for i, t in enumerate(times):
            if active[i] and float(np.min(np.abs(ymt_onsets - t))) <= 0.40:
                active[i] = False

    if not np.any(active):
        return []

    padded = np.concatenate([[False], active, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]

    core_intervals: list[tuple[float, float]] = []
    for s, e in zip(starts, ends):
        s_sec = float(s * dt)
        e_sec = float(e * dt)
        if e_sec - s_sec >= min_interval_sec:
            core_intervals.append((s_sec, e_sec))

    if not core_intervals:
        return []

    total_dur = lead_aux_mono.size / float(sr)
    merged_groups: list[tuple[float, float, list[tuple[float, float]]]] = []
    for cs, ce in core_intervals:
        ps = max(0.0, cs - pad_sec)
        pe = min(total_dur, ce + pad_sec)
        if merged_groups and (ps - merged_groups[-1][1]) <= merge_gap_sec:
            prev_ps, prev_pe, prev_cores = merged_groups[-1]
            merged_groups[-1] = (prev_ps, max(prev_pe, pe), [*prev_cores, (cs, ce)])
        else:
            merged_groups.append((ps, pe, [(cs, ce)]))

    return merged_groups


class HybridEnsembleTranscriber:
    """Default neural+contour ensemble combining YourMT3+, Basic Pitch ONNX, and acoustic DSP."""

    id: str = "hybrid_ensemble"
    name: str = "Hybrid Neural+Contour Ensemble (YourMT3+ & Basic Pitch)"
    kind: str = "oss"
    description: str = (
        "Hybrid ensemble fusing YourMT3+ GPU transformer with Basic Pitch ONNX note/contour "
        "posteriors, stem-bleed rejection, high-gain solo recovery, stereo pan/timbre, and "
        "conservative acoustic articulation detection."
    )
    supports_full_mix: bool = True
    supports_aux_stems: bool = True

    def __init__(self) -> None:
        self._yourmt3 = YourMT3Transcriber()
        self._basic_pitch = BasicPitchTranscriber()

    def is_available(self) -> bool:
        return self._yourmt3.is_available() or self._basic_pitch.is_available()

    def preferred_device(self) -> str:
        if self._yourmt3.is_available():
            return self._yourmt3.preferred_device()
        return "cpu"

    def transcribe(
        self,
        guitar_wav_path: Path | str,
        prefer_gpu: bool = True,
        full_mix_path: Path | str | None = None,
        lead_aux_path: Path | str | None = None,
        stem_envelopes_path: Path | str | None = None,
    ) -> tuple[list[RawNoteEvent], str]:
        guitar_path = Path(guitar_wav_path)
        stereo, sr = load_audio(guitar_path, target_sr=_ANALYSIS_SR, mono=False)
        mono = 0.5 * (stereo[0] + stereo[1])
        if mono.size < 512 or float(np.max(np.abs(mono))) < 1e-5:
            return [], self.preferred_device()

        envelopes = load_stem_envelopes(stem_envelopes_path)
        guitar_rms_env, rms_dt = _compute_rms_curve(mono, sr, hop_samples=_ANALYSIS_HOP)

        # 2. Run YourMT3+ and Basic Pitch (single-pass notes + posteriors)
        ymt_notes: list[RawNoteEvent] = []
        ymt_ran = False
        device_used = "cpu"
        ymt_err: Exception | None = None

        if self._yourmt3.is_available():
            try:
                # Pass include_bass_low=True and stem_envelopes_path=None so we receive all tagged
                # program candidates (guitar, bass_low, synth_lead, bleed_candidate) and cross-validate
                # them jointly against Basic Pitch posteriors + stem_envelopes below.
                ymt_notes, device_used = self._yourmt3.transcribe(
                    guitar_path,
                    prefer_gpu=prefer_gpu,
                    full_mix_path=full_mix_path,
                    stem_envelopes_path=None,
                    include_bass_low=True,
                )
                ymt_ran = True
            except Exception as exc:
                ymt_err = exc

        bp_notes: list[RawNoteEvent] = []
        note_probs: np.ndarray | None = None
        contour_probs: np.ndarray | None = None
        bp_frame_dt: float | None = None
        bp_ran = False
        bp_err: Exception | None = None

        if self._basic_pitch.is_available():
            try:
                bp_notes, posteriors, _ = self._basic_pitch.transcribe_with_posteriors(
                    guitar_path,
                    prefer_gpu=False,
                    onset_threshold=0.48,
                    frame_threshold=0.32,
                    minimum_note_length=40.0,
                )
                if posteriors is not None:
                    note_probs, _onset_probs, contour_probs, bp_frame_dt = posteriors
                bp_ran = True
            except Exception as exc:
                bp_err = exc

        if not ymt_ran and not bp_ran:
            if ymt_err is not None:
                raise ymt_err
            if bp_err is not None:
                raise bp_err
            raise RuntimeError("Neither YourMT3+ nor Basic Pitch is available for HybridEnsembleTranscriber.")

        # 3. Cross-validate YourMT3+ events against Basic Pitch posteriors + stem_envelopes
        fused: list[RawNoteEvent] = []
        if ymt_ran:
            bleed_onsets = np.array(
                [e.onset_sec for e in ymt_notes if e.source_program_kind == "bleed_candidate"],
                dtype=np.float64,
            )
            for ev in ymt_notes:
                kind = ev.source_program_kind or "guitar"
                bp_p = _bp_note_prob(note_probs, bp_frame_dt, ev.pitch_midi, ev.onset_sec, ev.offset_sec)
                local_rms = _local_rms_level(guitar_rms_env, rms_dt, ev.onset_sec, ev.offset_sec)
                g_env = stem_envelope_level(envelopes, "guitar", ev.onset_sec, ev.offset_sec)
                p_env = stem_envelope_level(envelopes, "piano", ev.onset_sec, ev.offset_sec)
                v_env = stem_envelope_level(envelopes, "vocals", ev.onset_sec, ev.offset_sec)
                b_env = stem_envelope_level(envelopes, "bass", ev.onset_sec, ev.offset_sec)
                g_mh = stem_envelope_level(envelopes, "guitar_mid_hi", ev.onset_sec, ev.offset_sec)

                item = ev.model_copy(deep=True)
                if kind == "guitar":
                    if bp_p is not None and bp_p >= 0.35:
                        item.confidence = round(min(0.98, item.confidence + 0.05), 3)
                    fused.append(item)

                elif kind == "bleed_candidate":
                    if envelopes is not None and p_env >= 0.55 * max(g_env, 1e-6):
                        continue
                    if envelopes is not None and v_env >= 0.90 * max(g_env, 1e-6) and g_env < 0.025:
                        continue
                    sim_bleed = (
                        int(np.sum(np.abs(bleed_onsets - ev.onset_sec) <= 0.050))
                        if bleed_onsets.size > 0
                        else 1
                    )
                    if sim_bleed >= 3:
                        # Reject >=3-note piano/keyboard bleed chords unless strongly confirmed on guitar
                        if bp_p is None or bp_p < 0.52 or local_rms < 0.022:
                            continue
                        if envelopes is not None and p_env >= 0.35 * max(g_env, 1e-6):
                            continue
                        item.confidence = round(min(0.80, 0.45 * item.confidence + 0.55 * bp_p), 3)
                        fused.append(item)
                    else:
                        # Isolated 1-2 note bleed_candidate: retain only when strongly confirmed by Basic Pitch
                        if bp_p is not None:
                            if bp_p < 0.55:
                                continue
                            if envelopes is not None and p_env >= 0.45 * max(g_env, 1e-6):
                                continue
                            item.confidence = round(min(0.84, 0.45 * item.confidence + 0.55 * bp_p), 3)
                            fused.append(item)
                        else:
                            if local_rms >= 0.022 and (envelopes is None or p_env < 0.40 * max(g_env, 1e-6)):
                                fused.append(item)

                elif kind == "bass_low":
                    if not (38 <= ev.pitch_midi <= 50):
                        continue
                    if envelopes is not None:
                        if g_env < 0.012 or (b_env > 0.0 and g_env < 0.25 * b_env and g_mh < 0.008):
                            continue
                    bp_ok = bp_p is not None and bp_p >= 0.32
                    if bp_ok or local_rms > 0.025:
                        if bp_ok:
                            item.confidence = round(min(0.88, item.confidence + 0.05), 3)
                        fused.append(item)

                elif kind == "synth_lead":
                    if envelopes is not None:
                        if p_env >= 0.55 * max(g_env, 1e-6):
                            continue
                        if v_env >= 0.85 * max(g_env, 1e-6):
                            continue
                    if bp_p is not None:
                        if bp_p < 0.35:
                            continue
                        if bp_p >= 0.50:
                            item.confidence = round(min(0.90, item.confidence + 0.05), 3)
                        fused.append(item)
                    elif local_rms >= 0.022:
                        fused.append(item)

        ymt_kept_snapshot = list(fused)
        # Track genuine guitar-family YourMT3+ notes separately from bleed_candidates so a stray
        # bleed_candidate does not mask a real YourMT3+ guitar dropout window (e.g. heavy power chords / solos).
        ymt_guitar_snapshot = [
            e
            for e in ymt_kept_snapshot
            if (e.source_program_kind or "guitar") in ("guitar", "synth_lead", "bass_low")
        ]
        ymt_guitar_onsets = np.array([e.onset_sec for e in ymt_guitar_snapshot], dtype=np.float64)

        # 4a. High-recall gap / rapid legato / tapping / dropout recovery from Basic Pitch on guitar.wav
        if bp_ran and bp_notes:
            # Count simultaneous chords ONLY across candidate-eligible notes (conf >= 0.44)
            # so weak background detections (< 0.44) never turn a 2-note power chord/dyad into
            # a false >=3-note piano-chord veto.
            bp_elig_onsets = np.array(
                [b.onset_sec for b in bp_notes if b.confidence >= 0.44 and b.duration_sec >= 0.040],
                dtype=np.float64,
            )
            if not ymt_ran:
                # Basic Pitch-only mode: apply stem_envelopes bleed filter if provided
                for bn in bp_notes:
                    if bn.duration_sec < 0.040 or not (GUITAR_MIN_MIDI <= bn.pitch_midi <= GUITAR_MAX_MIDI):
                        continue
                    if envelopes is not None:
                        g_env = stem_envelope_level(envelopes, "guitar", bn.onset_sec, bn.offset_sec)
                        p_env = stem_envelope_level(envelopes, "piano", bn.onset_sec, bn.offset_sec)
                        v_env = stem_envelope_level(envelopes, "vocals", bn.onset_sec, bn.offset_sec)
                        bp_sim = (
                            int(np.sum(np.abs(bp_elig_onsets - bn.onset_sec) <= 0.050))
                            if bp_elig_onsets.size > 0
                            else 1
                        )
                        if p_env >= 1.15 * max(g_env, 1e-6) and g_env < 0.050:
                            continue
                        if bp_sim >= 3 and p_env >= 0.60 * max(g_env, 1e-6):
                            continue
                        if v_env >= 1.05 * max(g_env, 1e-6) and g_env < 0.020:
                            continue
                    item = bn.model_copy(deep=True)
                    item.articulation_hint = None
                    item.source_program_kind = "guitar"
                    fused.append(item)
            else:
                for bn in bp_notes:
                    if bn.duration_sec < 0.040 or not (GUITAR_MIN_MIDI <= bn.pitch_midi <= GUITAR_MAX_MIDI):
                        continue
                    local_rms = _local_rms_level(guitar_rms_env, rms_dt, bn.onset_sec, bn.offset_sec)
                    in_dropout = (
                        local_rms >= 0.018
                        and (
                            ymt_guitar_onsets.size == 0
                            or float(np.min(np.abs(ymt_guitar_onsets - bn.onset_sec))) > 0.50
                        )
                    )
                    conf_thresh = 0.44 if in_dropout else 0.52
                    if bn.confidence < conf_thresh:
                        continue

                    if envelopes is not None:
                        g_env = stem_envelope_level(envelopes, "guitar", bn.onset_sec, bn.offset_sec)
                        p_env = stem_envelope_level(envelopes, "piano", bn.onset_sec, bn.offset_sec)
                        v_env = stem_envelope_level(envelopes, "vocals", bn.onset_sec, bn.offset_sec)
                        bp_sim = (
                            int(np.sum(np.abs(bp_elig_onsets - bn.onset_sec) <= 0.050))
                            if bp_elig_onsets.size > 0
                            else 1
                        )
                        # Only veto Basic Pitch recovery on guitar.wav when piano strongly dominates a
                        # quiet guitar stem OR when >=3 simultaneous eligible notes form keyboard chord
                        # bleed (preserving loud single/dyad guitar leads & power chords alongside keys!).
                        if p_env >= 1.15 * max(g_env, 1e-6) and g_env < 0.050:
                            continue
                        if bp_sim >= 3 and p_env >= 0.60 * max(g_env, 1e-6):
                            continue
                        if v_env >= 1.05 * max(g_env, 1e-6) and g_env < 0.020:
                            continue

                    # Skip if YourMT3+ already has the same pitch within +-65ms or sustaining over it
                    matched = False
                    overtone_ghost = False
                    for ex in ymt_kept_snapshot:
                        if ex.pitch_midi == bn.pitch_midi:
                            if abs(ex.onset_sec - bn.onset_sec) <= 0.065:
                                matched = True
                                break
                            if (
                                ex.onset_sec + 0.040 < bn.onset_sec <= ex.offset_sec - 0.015
                                and bn.confidence < ex.confidence * 0.90
                            ):
                                matched = True
                                break
                        elif (
                            ex.pitch_midi < bn.pitch_midi
                            and ex.onset_sec - 0.055 <= bn.onset_sec <= ex.offset_sec - 0.015
                        ):
                            delta = bn.pitch_midi - ex.pitch_midi
                            if delta in (19, 24, 28, 31) and bn.confidence < ex.confidence * 0.80:
                                overtone_ghost = True
                                break
                            if (
                                delta == 12
                                and (bn.onset_sec - ex.onset_sec) > 0.045
                                and bn.confidence < ex.confidence * 0.78
                            ):
                                overtone_ghost = True
                                break
                    if matched or overtone_ghost:
                        continue

                    item = bn.model_copy(deep=True)
                    # Let conservative articulation.py be the single source of truth for bends
                    item.articulation_hint = None
                    item.source_program_kind = "guitar"
                    fused.append(item)

        # 4b. High-gain distorted lead solo spillover recovery from `lead_aux_path` ONLY on dropout intervals
        if lead_aux_path is not None and Path(lead_aux_path).is_file() and self._basic_pitch.is_available():
            try:
                lead_mono, lead_sr = load_audio(lead_aux_path, target_sr=_ANALYSIS_SR, mono=True)
                dropout_groups = _find_dropout_intervals(lead_mono, lead_sr, ymt_guitar_snapshot)
                if dropout_groups:
                    with tempfile.TemporaryDirectory(prefix="tabstudio_lead_aux_") as tmp_dir:
                        for g_idx, (w_start, w_end, core_spans) in enumerate(dropout_groups):
                            s0 = max(0, int(round(w_start * lead_sr)))
                            s1 = min(lead_mono.size, int(round(w_end * lead_sr)))
                            if s1 - s0 < int(0.25 * lead_sr):
                                continue
                            seg_wav = save_wav(
                                Path(tmp_dir) / f"lead_seg_{g_idx}.wav",
                                lead_mono[s0:s1],
                                sample_rate=lead_sr,
                            )
                            aux_notes, aux_post, _ = self._basic_pitch.transcribe_with_posteriors(
                                seg_wav,
                                prefer_gpu=False,
                                onset_threshold=0.46,
                                frame_threshold=0.30,
                                minimum_note_length=40.0,
                            )
                            # Splice aux contour posteriors into dropout frames where guitar contour is weak
                            if (
                                aux_post is not None
                                and contour_probs is not None
                                and bp_frame_dt is not None
                                and bp_frame_dt > 0.0
                            ):
                                aux_c = aux_post[2]
                                aux_dt = aux_post[3]
                                if aux_c.ndim == 2 and aux_c.shape[1] == 264 and aux_dt > 0.0:
                                    for cs, ce in core_spans:
                                        a0 = max(0, int(round((cs - w_start) / aux_dt)))
                                        a1 = min(aux_c.shape[0], int(round((ce - w_start) / aux_dt)))
                                        g0 = max(0, int(round(cs / bp_frame_dt)))
                                        g1 = min(contour_probs.shape[0], g0 + (a1 - a0))
                                        span = min(a1 - a0, g1 - g0)
                                        if span > 0:
                                            contour_probs[g0 : g0 + span] = np.maximum(
                                                contour_probs[g0 : g0 + span],
                                                aux_c[a0 : a0 + span],
                                            )

                            for an in aux_notes:
                                t_on = w_start + an.onset_sec
                                t_off = w_start + an.offset_sec
                                if (t_off - t_on) < 0.040 or an.confidence < 0.48:
                                    continue
                                if not any(cs - 0.05 <= t_on <= ce + 0.05 for cs, ce in core_spans):
                                    continue
                                if any(
                                    ex.pitch_midi == an.pitch_midi and abs(ex.onset_sec - t_on) <= 0.065
                                    for ex in fused
                                ):
                                    continue
                                fused.append(
                                    RawNoteEvent(
                                        onset_sec=round(max(0.0, t_on), 4),
                                        offset_sec=round(max(t_on + 0.040, t_off), 4),
                                        pitch_midi=an.pitch_midi,
                                        confidence=round(min(0.92, an.confidence), 3),
                                        articulation_hint=None,
                                        source_program_kind="synth_lead",
                                    )
                                )
            except Exception:
                # Auxiliary spillover recovery is strictly best-effort
                pass

        # Clean up fused notes (merge tiny sustain fragments + conservative neural overtone filter)
        fused = _merge_sustain_fragments(fused, max_gap_sec=0.040, decay_conf_ratio=0.82)
        fused = _suppress_harmonic_ghosts(fused, strict_dsp=False)
        fused.sort(key=lambda e: (e.onset_sec, e.pitch_midi))

        # 5. Compute per-note stereo pan and timbre_brightness on guitar.wav
        _annotate_pan_and_timbre(fused, stereo, sr=sr)

        # 6. Conservative Dead-Note (X) percussive strum detection
        dead_events = detect_dead_note_events(
            mono,
            fused,
            sr=sr,
            stem_envelopes=envelopes,
            stereo=stereo,
        )
        if dead_events:
            fused.extend(dead_events)
            fused.sort(key=lambda e: (e.onset_sec, e.pitch_midi))

        # 7. Conservative acoustic articulation annotation (bends, vibrato, slides, H/P, tap, P.M., harmonic)
        annotated = annotate_guitar_articulations(
            fused,
            guitar_path,
            contour_probs=contour_probs,
            contour_frame_dt=bp_frame_dt,
            detect_dead_notes=False,
        )
        annotated.sort(key=lambda e: (e.onset_sec, e.pitch_midi))
        return annotated, device_used
