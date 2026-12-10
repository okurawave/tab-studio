from __future__ import annotations

import importlib.util
import io
import os
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, signal

from app.domain.models import RawNoteEvent
from app.pipeline.dsp import get_torch_device, load_audio, onset_strength_envelope

# Guitar pitch bounds (D2=38 through E6=88)
GUITAR_MIN_MIDI = 38
GUITAR_MAX_MIDI = 88
NUM_GUITAR_PITCHES = GUITAR_MAX_MIDI - GUITAR_MIN_MIDI + 1

# General MIDI guitar program numbers (24=Acoustic Nylon .. 31=Guitar Harmonics)
GM_GUITAR_PROGRAMS = frozenset(range(24, 32))
# General MIDI bass (32..39), voice/choir (52..55), and synth lead (80..87) programs
GM_BASS_PROGRAMS = frozenset(range(32, 40))
GM_VOCAL_PROGRAMS = frozenset(range(52, 56))
GM_SYNTH_LEAD_PROGRAMS = frozenset(range(80, 88))

# Basic Pitch standard posterior grid constants (A0=MIDI 21, 256/22050 s/frame)
BASIC_PITCH_MIDI_OFFSET = 21
BASIC_PITCH_FRAME_DT = 256.0 / 22050.0

_PROGRAM_KIND_PRIORITY: dict[str, int] = {
    "guitar": 3,
    "synth_lead": 2,
    "bass_low": 1,
    "bleed_candidate": 0,
}

# Default YourMT3 checkpoint relative path under <MT3_CHECKPOINT_DIR> (models/cache)
_YOURMT3_DEFAULT_RELPATH = (
    Path("yourmt3")
    / "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
    / "last.ckpt"
)

_MODEL_CACHE_LOCK = threading.RLock()
_BASIC_PITCH_MODEL_CACHE: dict[str, Any] = {}
_YOURMT3_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def load_stem_envelopes(path: Path | str | None) -> dict[str, np.ndarray] | None:
    """Load optional `stem_envelopes.npz` produced by Stage 2 Demucs separation."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with np.load(str(p), allow_pickle=False) as data:
            if "times" not in data.files:
                return None
            return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    except Exception:
        return None


def stem_envelope_level(
    envelopes: dict[str, np.ndarray] | None,
    key: str,
    start_sec: float,
    end_sec: float,
    *,
    agg: str = "mean",
) -> float:
    """Query aggregate RMS envelope level for a stem key over [start_sec, end_sec]."""
    if envelopes is None or key not in envelopes or "times" not in envelopes:
        return 0.0
    times = envelopes["times"]
    vals = envelopes[key]
    if times.size == 0 or vals.size == 0:
        return 0.0
    lo = int(np.searchsorted(times, start_sec, side="left"))
    hi = int(np.searchsorted(times, max(end_sec, start_sec + 0.05), side="right"))
    lo = max(0, min(lo, vals.size - 1))
    hi = max(lo + 1, min(hi, vals.size))
    seg = vals[lo:hi]
    if seg.size == 0:
        return 0.0
    return float(np.max(seg) if agg == "max" else np.mean(seg))


def _suppress_harmonic_ghosts(
    events: list[RawNoteEvent],
    *,
    global_flux: np.ndarray | None = None,
    frame_dt: float = 0.01161,
    strict_dsp: bool = True,
) -> list[RawNoteEvent]:
    """Suppress universal harmonic overtone ghosts (+12/+19/+24/+28/+31/+36) while preserving real chords.

    - In ``strict_dsp=True`` mode (for DSP transcribers), removes co-onset and ringing-sustain
      3rd/4th/5th/6th/8th overtones (+19..+36), power-chord sum ghosts (root + 5th -> root + 19),
      and weak ringing 2nd-harmonic swells (+12), while keeping strong co-onset octave chords.
    - In ``strict_dsp=False`` mode (for neural AMT like Basic Pitch), only trims clearly weak
      upper-harmonic ghosts (+19/+24/+28/+31) that coincide with a much stronger lower note.
    """
    if len(events) < 2:
        return list(events)

    ordered = sorted(events, key=lambda e: (e.onset_sec, e.pitch_midi))
    n_frames = len(global_flux) if global_flux is not None else 0
    kept: list[RawNoteEvent] = []

    for ev in ordered:
        is_ghost = False
        has_sharp_attack = False
        if global_flux is not None and n_frames > 0:
            f_idx = min(n_frames - 1, max(0, int(round(ev.onset_sec / frame_dt))))
            has_sharp_attack = float(global_flux[f_idx]) > 0.36

        overlapping_lower = [
            lo
            for lo in ordered
            if lo is not ev
            and lo.pitch_midi < ev.pitch_midi
            and lo.onset_sec - 0.055 <= ev.onset_sec <= lo.offset_sec - 0.015
        ]
        if not overlapping_lower:
            kept.append(ev)
            continue

        sounding_midis = {lo.pitch_midi for lo in overlapping_lower}
        for lo in overlapping_lower:
            delta = ev.pitch_midi - lo.pitch_midi
            dt = ev.onset_sec - lo.onset_sec
            co_onset = abs(dt) <= 0.055

            if strict_dsp:
                if delta in (19, 24, 28, 31, 36):
                    # Power-chord sum ghost: root + 5th share 3rd/2nd partial at root + 19
                    if delta == 19 and (lo.pitch_midi + 7) in sounding_midis and (
                        co_onset or not has_sharp_attack
                    ):
                        is_ghost = True
                        break
                    if co_onset and ev.confidence <= lo.confidence * 1.12:
                        is_ghost = True
                        break
                    if dt > 0.055 and (not has_sharp_attack or ev.confidence < lo.confidence * 0.95):
                        is_ghost = True
                        break
                elif delta == 12:
                    # 2nd harmonic: preserve strong co-onset octave chords, drop weak sustain swells
                    if dt > 0.055 and not has_sharp_attack and ev.confidence < lo.confidence * 0.92:
                        is_ghost = True
                        break
                    if co_onset and ev.confidence < lo.confidence * 0.72:
                        is_ghost = True
                        break
            else:
                # Conservative neural-AMT cleanup: only drop weak ringing upper overtones
                if delta in (19, 24, 28, 31):
                    if delta == 19 and (lo.pitch_midi + 7) in sounding_midis and ev.confidence < lo.confidence * 0.78:
                        is_ghost = True
                        break
                    if co_onset and ev.confidence < lo.confidence * 0.65:
                        is_ghost = True
                        break
                    if dt > 0.055 and ev.confidence < lo.confidence * 0.62:
                        is_ghost = True
                        break

        if not is_ghost:
            kept.append(ev)

    return kept


def _merge_sustain_fragments(
    events: list[RawNoteEvent],
    *,
    max_gap_sec: float = 0.045,
    decay_conf_ratio: float = 0.88,
) -> list[RawNoteEvent]:
    """Merge fragmented sustain re-triggers of the same ringing guitar string.

    Neural frame models (especially Basic Pitch) sometimes split a single ringing bass/clean
    string into multiple decaying fragments separated by a tiny 10-45ms gap. If the follow-up
    fragment is strictly weaker than the preceding note's confidence, merge it into the sustain.
    """
    if len(events) < 2:
        return list(events)

    by_pitch: dict[int, list[RawNoteEvent]] = {}
    for ev in events:
        by_pitch.setdefault(ev.pitch_midi, []).append(ev)

    merged: list[RawNoteEvent] = []
    for pitch_events in by_pitch.values():
        pitch_events.sort(key=lambda e: e.onset_sec)
        cur = pitch_events[0].model_copy(deep=True)
        for nxt in pitch_events[1:]:
            gap = nxt.onset_sec - cur.offset_sec
            if -0.02 <= gap <= max_gap_sec and nxt.confidence <= cur.confidence * decay_conf_ratio:
                cur.offset_sec = round(max(cur.offset_sec, nxt.offset_sec), 4)
                if cur.articulation_hint is None and nxt.articulation_hint is not None:
                    cur.articulation_hint = nxt.articulation_hint
            else:
                merged.append(cur)
                cur = nxt.model_copy(deep=True)
        merged.append(cur)

    merged.sort(key=lambda e: (e.onset_sec, e.pitch_midi))
    return merged


class GuitarDSPTranscriber:
    """Guitar-tuned polyphonic harmonic-comb DSP transcriber with ghost suppression & articulation hints."""

    id: str = "guitar_dsp"
    name: str = "Guitar Harmonic-Comb DSP Transcriber"
    kind: str = "dsp"
    description: str = (
        "Deterministic polyphonic guitar note transcriber with fundamental-first harmonic peeling, "
        "overtone/subharmonic ghost suppression, strum re-attack splitting, and legato hints."
    )

    def is_available(self) -> bool:
        return True

    def preferred_device(self) -> str:
        return "cpu"

    def transcribe(
        self,
        guitar_wav_path: Path | str,
        prefer_gpu: bool = True,
    ) -> tuple[list[RawNoteEvent], str]:
        del prefer_gpu
        # 22.05 kHz with nperseg=4096 zero-padded to n_fft=8192 gives 2.69 Hz bin spacing
        # (sharp low-string E2/F2 separation while keeping 11.6 ms hop temporal resolution)
        sr = 22050
        mono, sr = load_audio(guitar_wav_path, target_sr=sr, mono=True)
        if mono.size < 512 or float(np.max(np.abs(mono))) < 1e-5:
            return [], "cpu"

        n_fft = 8192
        nperseg = min(4096, len(mono))
        hop_length = 256  # ~11.6 ms frame step
        noverlap = max(0, nperseg - hop_length)
        _, times, zxx = signal.stft(
            mono.astype(np.float32),
            fs=sr,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=n_fft,
            padded=True,
            boundary="zeros",
        )
        mag = np.abs(zxx).astype(np.float64)  # (F, T)
        n_bins, n_frames = mag.shape
        if n_frames < 3:
            return [], "cpu"

        df = sr / float(n_fft)
        frame_dt = hop_length / float(sr)

        # Global onset flux for distinguishing picked re-attacks vs legato (hammer-on/pull-off/slide)
        _, global_flux = onset_strength_envelope(mono, sr, n_fft=2048, hop_length=hop_length)
        if len(global_flux) < n_frames:
            global_flux = np.pad(global_flux, (0, n_frames - len(global_flux)))
        else:
            global_flux = global_flux[:n_frames]

        peak_mag = float(np.max(mag))
        if peak_mag <= 1e-7:
            return [], "cpu"

        # Mild sub-linear compression keeps bright pickup/distortion overtones from overwhelming
        # fundamentals without lifting broadband background noise.
        spec = np.power(mag / peak_mag, 0.85)
        # Local frequency median subtraction rejects broadband distortion fuzz & Hann main-lobe skirts.
        local_med = ndimage.median_filter(spec, size=(13, 1), mode="nearest")
        spec_clean = np.maximum(0.0, spec - 0.70 * local_med)

        # Build fundamental energy, per-harmonic tracking, and harmonic-comb salience over MIDI 38..88
        harm_weights = (1.00, 0.52, 0.30, 0.16, 0.08)
        n_harms = len(harm_weights)
        harm_energy = np.zeros((n_harms, NUM_GUITAR_PITCHES, n_frames), dtype=np.float64)
        salience = np.zeros((NUM_GUITAR_PITCHES, n_frames), dtype=np.float64)

        for idx in range(NUM_GUITAR_PITCHES):
            midi = GUITAR_MIN_MIDI + idx
            f0 = _midi_to_hz(midi)
            comb = np.zeros(n_frames, dtype=np.float64)
            w_sum = 0.0
            for h_i, w in enumerate(harm_weights):
                fh = f0 * (h_i + 1)
                if fh >= 0.47 * sr:
                    break
                # Local peak within +-0.26 semitones around each harmonic
                hw = fh * (2.0 ** (0.26 / 12.0) - 1.0)
                lo = max(1, int(np.floor((fh - hw) / df)))
                hi = min(n_bins - 1, int(np.ceil((fh + hw) / df)))
                hv = np.max(spec_clean[lo : hi + 1, :], axis=0)
                harm_energy[h_i, idx] = hv
                comb += w * hv
                w_sum += w
            if w_sum > 0.0:
                comb /= w_sum
            fund = harm_energy[0, idx]
            # Gate by fundamental presence so pure overtones & subharmonics don't hallucinate notes
            fund_gate = np.clip(fund / (0.28 * comb + 1e-9), 0.0, 1.0)
            # Odd vs even harmonic balance: sub-octave ghosts (p-12) have loud h2/h4 and weak h1/h3
            odd_e = fund + 0.5 * harm_energy[2, idx]
            even_e = harm_energy[1, idx] + 0.5 * harm_energy[3, idx]
            sub_guard = np.where(
                even_e > 1e-9,
                np.clip(odd_e / (0.48 * even_e + 1e-9), 0.15, 1.0),
                1.0,
            )
            salience[idx] = comb * fund_gate * sub_guard

        # Mild temporal smoothing (3 frames ~35ms) to suppress transient spikes
        salience_smooth = ndimage.uniform_filter1d(salience, size=3, axis=1)
        f0_smooth = ndimage.uniform_filter1d(harm_energy[0], size=3, axis=1)

        pos_vals = salience_smooth[salience_smooth > 0]
        if pos_vals.size == 0:
            return [], "cpu"
        global_peak = float(np.percentile(pos_vals, 99.7))
        if global_peak <= 1e-7:
            return [], "cpu"
        salience_norm = np.clip(salience_smooth / global_peak, 0.0, 1.5)
        f0_norm = f0_smooth / (float(np.max(f0_smooth)) + 1e-9)

        # Iterative greedy polyphonic peeling per frame (max 6 strings):
        # 1. Fundamental-first ordering (so +12/+19/+24 don't steal the pick before their fundamental)
        # 2. Subharmonic rejection (+12, +19)
        # 3. Strong upper-harmonic suppression (+19..+36) + octave-preserving +12 suppression
        active = np.zeros((NUM_GUITAR_PITCHES, n_frames), dtype=np.float64)
        upper_harmonics = (
            (12, 0.55, 0.62),  # 2nd harmonic: calibrated so real octave chords still pass
            (19, 0.92, 0.15),  # 3rd harmonic: strong overtone suppression
            (24, 0.95, 0.10),  # 4th harmonic
            (28, 0.92, 0.12),  # 5th harmonic
            (31, 0.90, 0.12),  # 6th harmonic
            (36, 0.90, 0.12),  # 8th harmonic
        )
        abs_thresh = 0.15

        for t in range(n_frames):
            residual = salience_norm[:, t].copy()
            frame_max = float(np.max(residual))
            if frame_max < abs_thresh:
                continue
            frame_thresh = max(abs_thresh, 0.24 * frame_max)
            picked: set[int] = set()

            for _ in range(6):
                p_idx = int(np.argmax(residual))
                val = float(residual[p_idx])
                if val < frame_thresh:
                    break
                # Local spectral peak check across adjacent semitones
                left_v = float(residual[p_idx - 1]) if p_idx > 0 else 0.0
                right_v = float(residual[p_idx + 1]) if p_idx + 1 < NUM_GUITAR_PITCHES else 0.0
                if val < left_v or val < right_v:
                    residual[p_idx] = 0.0
                    continue

                # Fundamental-first preference: if p_idx is +12/+19/+24 of an active unpicked
                # lower fundamental, peel the lower fundamental FIRST so harmonic suppression works.
                chosen = p_idx
                for sub_off, min_sal_frac, min_f0_frac in (
                    (12, 0.48, 0.30),
                    (19, 0.42, 0.25),
                    (24, 0.38, 0.22),
                ):
                    base = p_idx - sub_off
                    if base >= 0 and base not in picked:
                        b_val = float(residual[base])
                        b_left = float(residual[base - 1]) if base > 0 else 0.0
                        b_right = float(residual[base + 1]) if base + 1 < NUM_GUITAR_PITCHES else 0.0
                        if (
                            b_val >= max(frame_thresh * 0.80, val * min_sal_frac)
                            and b_val >= b_left
                            and b_val >= b_right
                            and f0_norm[base, t] >= f0_norm[p_idx, t] * min_f0_frac
                        ):
                            chosen = base
                            val = b_val
                            break

                # Subharmonic ghost checks (+12 and +19)
                if (
                    chosen + 12 < NUM_GUITAR_PITCHES
                    and f0_norm[chosen, t] < 0.28 * f0_norm[chosen + 12, t]
                    and (chosen + 12) not in picked
                ):
                    residual[chosen] = 0.0
                    continue
                if (
                    chosen + 19 < NUM_GUITAR_PITCHES
                    and f0_norm[chosen, t] < 0.22 * f0_norm[chosen + 19, t]
                    and (chosen + 19) not in picked
                ):
                    residual[chosen] = 0.0
                    continue

                active[chosen, t] = val
                picked.add(chosen)

                # Suppress immediate semitone leakage (wider on low bass strings due to Hann main lobe)
                leak_span = (-2, -1, 0, 1, 2) if (GUITAR_MIN_MIDI + chosen) <= 47 else (-1, 0, 1)
                for d in leak_span:
                    j = chosen + d
                    if 0 <= j < NUM_GUITAR_PITCHES:
                        if abs(d) <= 1:
                            residual[j] = 0.0
                        else:
                            residual[j] = max(0.0, residual[j] - 0.55 * val)

                # Suppress upper harmonic ghost positions
                for offset, ratio, damp in upper_harmonics:
                    h_idx = chosen + offset
                    if h_idx < NUM_GUITAR_PITCHES:
                        residual[h_idx] = max(0.0, residual[h_idx] - val * ratio)
                        # Damp +-1 semitone inharmonicity skirts on 3rd+ harmonics
                        if offset >= 19:
                            for dh in (-1, 1):
                                hj = h_idx + dh
                                if 0 <= hj < NUM_GUITAR_PITCHES:
                                    residual[hj] = max(0.0, residual[hj] - val * ratio * 0.45)
                        f0_thresh = 0.90 if offset >= 19 else 0.48
                        if f0_norm[h_idx, t] < f0_thresh * f0_norm[chosen, t]:
                            residual[h_idx] *= damp

                # Power-chord sum ghost suppression: root and root+7 reinforce root+19
                if (chosen - 7) in picked:
                    sum_h = (chosen - 7) + 19
                    if sum_h < NUM_GUITAR_PITCHES:
                        residual[sum_h] *= 0.20
                if (chosen + 7) in picked:
                    sum_h = chosen + 19
                    if sum_h < NUM_GUITAR_PITCHES:
                        residual[sum_h] *= 0.20

        # Extract contiguous note segments per pitch with re-attack splitting
        raw_events: list[RawNoteEvent] = []
        min_frames = max(3, int(round(0.045 / frame_dt)))  # >= 45 ms

        for p_idx in range(NUM_GUITAR_PITCHES):
            env = active[p_idx]
            if float(np.max(env)) < abs_thresh:
                continue
            pitch_midi = GUITAR_MIN_MIDI + p_idx
            # Bridge tiny 1-2 frame dropouts
            is_on = env > 0.0
            is_on = ndimage.binary_closing(is_on, structure=np.ones(3))
            padded = np.concatenate([[False], is_on, [False]])
            starts = np.where(padded[1:] & ~padded[:-1])[0]
            ends = np.where(~padded[1:] & padded[:-1])[0]

            for s_frame, e_frame in zip(starts, ends):
                if e_frame - s_frame < min_frames:
                    continue
                # Split on strong re-attacks inside long sustained runs
                split_points = [int(s_frame)]
                seg_flux = np.diff(
                    salience_norm[p_idx, s_frame:e_frame],
                    prepend=salience_norm[p_idx, s_frame],
                )
                for k in range(s_frame + min_frames, e_frame - min_frames + 1):
                    local_rise = float(seg_flux[k - s_frame])
                    if local_rise > 0.16 and global_flux[k] > 0.25 and (k - split_points[-1]) >= min_frames:
                        split_points.append(int(k))
                split_points.append(int(e_frame))

                for a, b in zip(split_points[:-1], split_points[1:]):
                    if b - a < min_frames:
                        continue
                    seg_vals = salience_norm[p_idx, a:b]
                    peak_val = float(np.max(seg_vals))
                    # Trim quiet release tail below 18% of note peak
                    tail_end = b
                    while tail_end > a + min_frames and salience_norm[p_idx, tail_end - 1] < 0.18 * peak_val:
                        tail_end -= 1
                    onset_sec = float(times[a])
                    offset_sec = float(times[min(tail_end, n_frames - 1)])
                    if offset_sec - onset_sec < 0.045:
                        continue
                    conf = float(np.clip(0.45 + 0.50 * min(1.0, peak_val), 0.35, 0.98))
                    raw_events.append(
                        RawNoteEvent(
                            onset_sec=round(onset_sec, 4),
                            offset_sec=round(offset_sec, 4),
                            pitch_midi=pitch_midi,
                            confidence=round(conf, 3),
                        )
                    )

        raw_events = _suppress_harmonic_ghosts(
            raw_events,
            global_flux=global_flux,
            frame_dt=frame_dt,
            strict_dsp=True,
        )
        raw_events.sort(key=lambda e: (e.onset_sec, e.pitch_midi))

        # Articulation heuristics: legato hammer-on / pull-off / slide detection
        for i in range(1, len(raw_events)):
            prev = raw_events[i - 1]
            curr = raw_events[i]
            gap = curr.onset_sec - prev.offset_sec
            # Not part of the same chord strum (onset separated by > 65ms) and closely following prev
            if (curr.onset_sec - prev.onset_sec) > 0.065 and -0.025 <= gap <= 0.035:
                delta = curr.pitch_midi - prev.pitch_midi
                frame_i = min(n_frames - 1, max(0, int(round(curr.onset_sec / frame_dt))))
                # Soft pick transient indicates legato articulation
                is_soft_attack = float(global_flux[frame_i]) < 0.22
                if is_soft_attack and delta in (1, 2):
                    curr.articulation_hint = "hammer_on"
                elif is_soft_attack and delta in (-1, -2):
                    curr.articulation_hint = "pull_off"
                elif is_soft_attack and 3 <= abs(delta) <= 7:
                    curr.articulation_hint = "slide"

        return raw_events, "cpu"


class BasicPitchTranscriber:
    """Adapter for Spotify Basic Pitch using lightweight ONNX Runtime (no TensorFlow required)."""

    id: str = "basic_pitch"
    name: str = "Basic Pitch Polyphonic AMT (ONNX)"
    kind: str = "oss"
    description: str = (
        "Spotify Basic Pitch neural polyphonic pitch & bend transcription model via ONNX Runtime."
    )

    def _resolve_model_path(self) -> Path | None:
        try:
            import basic_pitch
            from basic_pitch import ICASSP_2022_MODEL_PATH
        except Exception:
            return None

        # Prefer ONNX model explicitly when onnxruntime is installed (avoids TF SavedModel dependency)
        if importlib.util.find_spec("onnxruntime") is not None:
            onnx_cand = Path(basic_pitch.__file__).parent / "saved_models" / "icassp_2022" / "nmp.onnx"
            if onnx_cand.is_file():
                return onnx_cand
        default_path = Path(ICASSP_2022_MODEL_PATH)
        return default_path if default_path.exists() else None

    def _get_cached_model(self) -> Any:
        from basic_pitch.inference import Model

        model_path = self._resolve_model_path()
        if model_path is None:
            raise FileNotFoundError("Basic Pitch ONNX/SavedModel checkpoint not found.")
        key = str(model_path)
        with _MODEL_CACHE_LOCK:
            model = _BASIC_PITCH_MODEL_CACHE.get(key)
            if model is None:
                model = Model(model_path)
                _BASIC_PITCH_MODEL_CACHE[key] = model
            return model

    def is_available(self) -> bool:
        if importlib.util.find_spec("basic_pitch") is None:
            return False
        has_runtime = any(
            importlib.util.find_spec(rt) is not None
            for rt in ("onnxruntime", "tensorflow", "tflite_runtime", "coremltools")
        )
        return has_runtime

    def preferred_device(self) -> str:
        # basic_pitch.inference.Model runs ONNX via CPUExecutionProvider
        return "cpu"

    def _align_posteriors_to_uniform_grid(
        self,
        model_output: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Extract (note, onset, contour) posteriors aligned to exact 256/22050s uniform spacing."""
        from basic_pitch.constants import ANNOT_N_FRAMES, AUDIO_SAMPLE_RATE, FFT_HOP
        from basic_pitch.note_creation import model_frames_to_time

        frame_dt = float(FFT_HOP) / float(AUDIO_SAMPLE_RATE)
        note_raw = np.asarray(model_output["note"], dtype=np.float32)
        onset_raw = np.asarray(model_output["onset"], dtype=np.float32)
        contour_raw = np.asarray(model_output["contour"], dtype=np.float32)

        n_raw = note_raw.shape[0]
        if n_raw <= ANNOT_N_FRAMES:
            return note_raw, onset_raw, contour_raw, frame_dt

        # Basic Pitch's unwrapped 2-second chunks introduce ~10.3ms drift per window relative to
        # k * (256 / 22050). Linearly resample onto an exact uniform k * frame_dt grid so lookups
        # stay sample-accurate across multi-minute songs.
        bp_times = np.asarray(model_frames_to_time(n_raw), dtype=np.float64)
        t_end = float(bp_times[-1])
        n_uni = max(1, int(np.floor(t_end / frame_dt)) + 1)
        uni_times = np.arange(n_uni, dtype=np.float64) * frame_dt
        idx_hi = np.clip(np.searchsorted(bp_times, uni_times, side="right"), 1, n_raw - 1)
        idx_lo = idx_hi - 1
        t_lo = bp_times[idx_lo]
        t_hi = bp_times[idx_hi]
        denom = np.maximum(t_hi - t_lo, 1e-9)
        w = np.clip((uni_times - t_lo) / denom, 0.0, 1.0).astype(np.float32)[:, None]

        note_uni = ((1.0 - w) * note_raw[idx_lo] + w * note_raw[idx_hi]).astype(np.float32)
        onset_uni = ((1.0 - w) * onset_raw[idx_lo] + w * onset_raw[idx_hi]).astype(np.float32)
        contour_uni = ((1.0 - w) * contour_raw[idx_lo] + w * contour_raw[idx_hi]).astype(np.float32)
        return note_uni, onset_uni, contour_uni, frame_dt

    def _note_events_to_raw_events(
        self,
        note_events: list[Any],
        *,
        min_duration_sec: float = 0.045,
    ) -> list[RawNoteEvent]:
        events: list[RawNoteEvent] = []
        for item in note_events:
            start_s = float(item[0])
            end_s = float(item[1])
            pitch = int(round(float(item[2])))
            amp = float(item[3])
            pitch_bends = item[4] if len(item) > 4 else None
            if not (GUITAR_MIN_MIDI <= pitch <= GUITAR_MAX_MIDI):
                continue
            if end_s - start_s < min_duration_sec:
                continue
            art_hint: str | None = None
            if pitch_bends:
                bend_span = max(pitch_bends) - min(pitch_bends)
                if bend_span >= 1.5:
                    art_hint = "bend"
            events.append(
                RawNoteEvent(
                    onset_sec=round(max(0.0, start_s), 4),
                    offset_sec=round(max(start_s + min_duration_sec, end_s), 4),
                    pitch_midi=pitch,
                    confidence=round(float(np.clip(amp, 0.1, 0.99)), 3),
                    articulation_hint=art_hint,
                )
            )
        events = _merge_sustain_fragments(events)
        events = _suppress_harmonic_ghosts(events, strict_dsp=False)
        events.sort(key=lambda e: (e.onset_sec, e.pitch_midi))
        return events

    def predict_posteriors(
        self,
        wav_path: Path | str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run bundled Basic Pitch ONNX model returning (note [T,88], onset [T,88], contour [T,264], frame_dt_sec)."""
        from basic_pitch.inference import run_inference

        model = self._get_cached_model()
        model_output = run_inference(str(wav_path), model)
        return self._align_posteriors_to_uniform_grid(model_output)

    def transcribe_with_posteriors(
        self,
        guitar_wav_path: Path | str,
        prefer_gpu: bool = True,
        *,
        onset_threshold: float = 0.52,
        frame_threshold: float = 0.35,
        minimum_note_length: float = 55.0,
    ) -> tuple[list[RawNoteEvent], tuple[np.ndarray, np.ndarray, np.ndarray, float] | None, str]:
        """Single-pass Basic Pitch inference returning both decoded notes and posterior tensors."""
        del prefer_gpu
        from basic_pitch.inference import predict

        model = self._get_cached_model()
        model_output, _, note_events = predict(
            str(guitar_wav_path),
            model_or_model_path=model,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=minimum_note_length,
            minimum_frequency=73.4,  # D2 (MIDI 38)
            maximum_frequency=1396.9,  # F6 (MIDI 89)
        )
        min_dur = max(0.035, min(0.045, minimum_note_length / 1000.0))
        events = self._note_events_to_raw_events(note_events, min_duration_sec=min_dur)
        posteriors = (
            self._align_posteriors_to_uniform_grid(model_output)
            if isinstance(model_output, dict) and "note" in model_output
            else None
        )
        return events, posteriors, self.preferred_device()

    def transcribe(
        self,
        guitar_wav_path: Path | str,
        prefer_gpu: bool = True,
    ) -> tuple[list[RawNoteEvent], str]:
        del prefer_gpu
        from basic_pitch.inference import predict

        model = self._get_cached_model()
        _, _, note_events = predict(
            str(guitar_wav_path),
            model_or_model_path=model,
            onset_threshold=0.52,
            frame_threshold=0.35,
            minimum_note_length=55.0,
            minimum_frequency=73.4,  # D2 (MIDI 38)
            maximum_frequency=1396.9,  # F6 (MIDI 89)
        )
        events = self._note_events_to_raw_events(note_events, min_duration_sec=0.045)
        return events, self.preferred_device()


def _t5_attention_tuple_kv_forward(
    self: Any,
    hidden_states: Any,
    mask: Any = None,
    key_value_states: Any = None,
    position_bias: Any = None,
    past_key_value: Any = None,
    layer_head_mask: Any = None,
    query_length: Any = None,
    use_cache: bool = False,
    output_attentions: bool = False,
    cache_position: Any = None,
) -> tuple[Any, ...]:
    """Compatibility forward for YourMT3's tuple-KV T5 decoder on transformers>=4.44."""
    del cache_position
    import torch

    batch_size, seq_length = hidden_states.shape[:2]
    real_seq_length = seq_length
    if past_key_value is not None:
        if len(past_key_value) != 2:
            raise ValueError(f"Expected 2 past states (key, value), got {len(past_key_value)}")
        real_seq_length += past_key_value[0].shape[2] if query_length is None else query_length

    key_length = real_seq_length if key_value_states is None else key_value_states.shape[1]

    def _shape(states: Any) -> Any:
        return states.view(batch_size, -1, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

    def _unshape(states: Any) -> Any:
        return states.transpose(1, 2).contiguous().view(batch_size, -1, self.inner_dim)

    def _project(states: Any, proj_layer: Any, kv_states: Any, past_kv: Any) -> Any:
        if kv_states is None:
            states = _shape(proj_layer(states))
        elif past_kv is None:
            states = _shape(proj_layer(kv_states))
        if past_kv is not None:
            if kv_states is None:
                states = torch.cat([past_kv, states], dim=2)
            elif past_kv.shape[2] != kv_states.shape[1]:
                states = _shape(proj_layer(kv_states))
            else:
                states = past_kv
        return states

    query_states = _shape(self.q(hidden_states))
    key_states = _project(
        hidden_states,
        self.k,
        key_value_states,
        past_key_value[0] if past_key_value is not None else None,
    )
    value_states = _project(
        hidden_states,
        self.v,
        key_value_states,
        past_key_value[1] if past_key_value is not None else None,
    )

    scores = torch.matmul(query_states, key_states.transpose(3, 2))
    if position_bias is None:
        if not self.has_relative_attention_bias:
            position_bias = torch.zeros(
                (1, self.n_heads, real_seq_length, key_length),
                device=scores.device,
                dtype=scores.dtype,
            )
        else:
            position_bias = self.compute_bias(real_seq_length, key_length, device=scores.device)
        if past_key_value is not None:
            position_bias = position_bias[:, :, -hidden_states.size(1) :, :]
        if mask is not None:
            causal_mask = mask[:, :, :, : key_states.shape[-2]]
            position_bias = position_bias + causal_mask

    if self.pruned_heads:
        head_mask = torch.ones(position_bias.shape[1], device=scores.device)
        head_mask[list(self.pruned_heads)] = 0
        position_bias_masked = position_bias[:, head_mask.bool()]
    else:
        position_bias_masked = position_bias

    scores += position_bias_masked
    attn_weights = torch.nn.functional.softmax(scores.float(), dim=-1).type_as(scores)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
    if layer_head_mask is not None:
        attn_weights = attn_weights * layer_head_mask

    attn_output = _unshape(torch.matmul(attn_weights, value_states))
    attn_output = self.o(attn_output)

    present_key_value_state = (key_states, value_states) if (self.is_decoder and use_cache) else None
    outputs: tuple[Any, ...] = (attn_output, present_key_value_state, position_bias)
    if output_attentions:
        outputs = outputs + (attn_weights,)
    return outputs


def _patch_yourmt3_t5_attention(adapter: Any) -> None:
    """Bind tuple-KV forward onto T5Attention modules inside a loaded YourMT3 adapter."""
    inner = getattr(adapter, "model", None)
    if inner is None or not hasattr(inner, "modules"):
        return
    try:
        from transformers.models.t5.modeling_t5 import T5Attention
    except Exception:
        return
    for mod in inner.modules():
        if isinstance(mod, T5Attention):
            mod.forward = types.MethodType(_t5_attention_tuple_kv_forward, mod)


class YourMT3Transcriber:
    """Adapter for YourMT3+ (YPTF.MoE+Multi) GPU transformer AMT via `mt3-infer`."""

    id: str = "yourmt3"
    name: str = "YourMT3+ Transformer AMT"
    kind: str = "oss"
    description: str = (
        "YourMT3+ (Perceiver-TF + MoE) multi-instrument PyTorch GPU transformer extracting "
        "polyphonic guitar notes (GM programs 24-31)."
    )
    supports_full_mix: bool = True
    supports_aux_stems: bool = True

    def _find_cache_root(self) -> Path | None:
        env_dir = os.environ.get("MT3_CHECKPOINT_DIR")
        if env_dir and Path(env_dir).is_dir():
            return Path(env_dir)
        here = Path(__file__).resolve()
        for parent in here.parents:
            cand = parent / "models" / "cache"
            if cand.is_dir():
                return cand
        return None

    def _find_checkpoint_dir(self) -> Path | None:
        env_dir = os.environ.get("TABSTUDIO_YOURMT3_DIR")
        if env_dir and Path(env_dir).is_dir():
            return Path(env_dir)
        cache_root = self._find_cache_root()
        if cache_root is not None:
            cand = cache_root / "yourmt3"
            if cand.is_dir():
                return cand
        return None

    def _find_checkpoint_file(self) -> Path | None:
        # 1. Explicit env var (can point to a .ckpt file or directory containing it)
        env_dir = os.environ.get("TABSTUDIO_YOURMT3_DIR")
        if env_dir:
            p = Path(env_dir)
            if p.is_file():
                return p
            if p.is_dir():
                found = sorted(p.rglob("*.ckpt"))
                if found:
                    return found[0]

        # 2. MT3_CHECKPOINT_DIR or <repo>/models/cache
        cache_root = self._find_cache_root()
        if cache_root is not None:
            direct = cache_root / _YOURMT3_DEFAULT_RELPATH
            if direct.is_file() and direct.stat().st_size > 1_000_000:
                return direct
            # Also handle MT3_CHECKPOINT_DIR pointing directly at models/cache/yourmt3
            alt = cache_root / _YOURMT3_DEFAULT_RELPATH.relative_to("yourmt3")
            if alt.is_file() and alt.stat().st_size > 1_000_000:
                return alt
            yourmt3_dir = cache_root / "yourmt3"
            if yourmt3_dir.is_dir():
                for ckpt in sorted(yourmt3_dir.rglob("*.ckpt")):
                    if ckpt.stat().st_size > 1_000_000:
                        return ckpt
        return None

    def is_available(self) -> bool:
        if importlib.util.find_spec("torch") is None:
            return False
        if importlib.util.find_spec("mt3_infer") is not None:
            # Require local cached checkpoint unless explicit auto-download is enabled
            auto_dl = os.environ.get("TABSTUDIO_YOURMT3_AUTODOWNLOAD", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            return auto_dl or self._find_checkpoint_file() is not None
        return importlib.util.find_spec("yourmt3") is not None

    def preferred_device(self) -> str:
        device, _ = get_torch_device()
        return device if self.is_available() else "cpu"

    def _get_mt3_model(self, device_str: str) -> Any:
        from mt3_infer import load_model

        ckpt_file = self._find_checkpoint_file()
        cache_root = self._find_cache_root()
        if cache_root is not None and not os.environ.get("MT3_CHECKPOINT_DIR"):
            os.environ["MT3_CHECKPOINT_DIR"] = str(cache_root)

        auto_dl = os.environ.get("TABSTUDIO_YOURMT3_AUTODOWNLOAD", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        ckpt_key = str(ckpt_file) if ckpt_file is not None else "default"
        cache_key = (ckpt_key, device_str)
        with _MODEL_CACHE_LOCK:
            model = _YOURMT3_MODEL_CACHE.get(cache_key)
            if model is None:
                model = load_model(
                    "yourmt3",
                    checkpoint_path=str(ckpt_file) if ckpt_file is not None else None,
                    device=device_str,
                    cache=True,
                    auto_download=auto_dl,
                )
                _patch_yourmt3_t5_attention(model)
                _YOURMT3_MODEL_CACHE[cache_key] = model
            return model

    def _extract_guitar_events_from_midi(
        self,
        midi_obj: Any,
        *,
        is_isolated_stem: bool,
        stem_envelopes: dict[str, np.ndarray] | None = None,
        include_bass_low: bool | None = None,
    ) -> list[RawNoteEvent]:
        import pretty_midi

        if isinstance(midi_obj, pretty_midi.PrettyMIDI):
            pm = midi_obj
        else:
            buf = io.BytesIO()
            midi_obj.save(file=buf)
            buf.seek(0)
            pm = pretty_midi.PrettyMIDI(buf)

        # When running with stem_envelopes or inside HybridEnsembleTranscriber (include_bass_low=True),
        # emit low 6th-string notes (MIDI 38..50, including Drop-D D2=38 and Eb2=39) that YourMT3+
        # classifies under GM Bass (32..39) alongside regular guitar notes.
        emit_bass_low_direct = (
            bool(include_bass_low)
            if include_bass_low is not None
            else (stem_envelopes is not None)
        )

        # Each tuple: (start_s, end_s, pitch, confidence, program_kind)
        selected: list[tuple[float, float, int, float, str]] = []
        bleed_candidates: list[tuple[float, float, int, float, str]] = []
        bass_fallback: list[tuple[float, float, int, float, str]] = []

        for inst in pm.instruments:
            if inst.is_drum:
                continue
            is_guitar = inst.program in GM_GUITAR_PROGRAMS
            is_bass = inst.program in GM_BASS_PROGRAMS
            is_vocal = inst.program in GM_VOCAL_PROGRAMS
            is_synth_lead = inst.program in GM_SYNTH_LEAD_PROGRAMS
            for note in inst.notes:
                pitch = int(note.pitch)
                start_s = float(note.start)
                end_s = float(note.end)
                vel = int(note.velocity)
                if not (GUITAR_MIN_MIDI <= pitch <= GUITAR_MAX_MIDI):
                    continue
                if end_s - start_s < 0.045:
                    continue

                if is_guitar:
                    conf = float(np.clip(0.68 + 0.28 * (vel / 127.0), 0.68, 0.98))
                    selected.append((start_s, end_s, pitch, conf, "guitar"))
                elif is_isolated_stem and is_synth_lead:
                    # High-gain distorted lead guitar phrases are often labeled GM Synth Lead (80..87).
                    if stem_envelopes is not None:
                        g_rms = stem_envelope_level(stem_envelopes, "guitar", start_s, end_s)
                        p_rms = stem_envelope_level(stem_envelopes, "piano", start_s, end_s)
                        v_rms = stem_envelope_level(stem_envelopes, "vocals", start_s, end_s)
                        if p_rms >= 0.55 * max(g_rms, 1e-6) or (
                            v_rms >= 0.85 * max(g_rms, 1e-6) and g_rms < 0.025
                        ):
                            continue
                    conf = float(np.clip(0.56 + 0.26 * (vel / 127.0), 0.56, 0.84))
                    selected.append((start_s, end_s, pitch, conf, "synth_lead"))
                elif is_isolated_stem and is_bass and (38 <= pitch <= 50):
                    # Low palm-muted 6th-string power-chord roots (D2=38, Eb2=39, E2=40..D3=50)
                    # on isolated guitar stems are frequently assigned to GM Bass 32..39.
                    if stem_envelopes is not None:
                        g_rms = stem_envelope_level(stem_envelopes, "guitar", start_s, end_s)
                        b_rms = stem_envelope_level(stem_envelopes, "bass", start_s, end_s)
                        g_mid_hi = stem_envelope_level(stem_envelopes, "guitar_mid_hi", start_s, end_s)
                        # Reject pure bass-stem bleed when guitar stem is inactive
                        if g_rms < 0.012 or (b_rms > 0.0 and g_rms < 0.30 * b_rms and g_mid_hi < 0.008):
                            continue
                    conf = float(np.clip(0.56 + 0.28 * (vel / 127.0), 0.56, 0.84))
                    if emit_bass_low_direct:
                        selected.append((start_s, end_s, pitch, conf, "bass_low"))
                    else:
                        bass_fallback.append((start_s, end_s, pitch, conf, "bass_low"))
                elif is_isolated_stem and not is_bass and not is_vocal:
                    # Piano/keys (0..23), strings (40..51), brass/reed/pads: tag as bleed_candidate
                    # with conservative base confidence (0.42..0.72) instead of high-confidence guitar.
                    conf = float(np.clip(0.42 + 0.28 * (vel / 127.0), 0.42, 0.72))
                    bleed_candidates.append((start_s, end_s, pitch, conf, "bleed_candidate"))

        # Standalone conservative piano-bleed filtering when stem_envelopes is available
        if bleed_candidates:
            if stem_envelopes is not None:
                # Count simultaneous bleed notes within +-50ms to identify keyboard chord spam
                bleed_onsets = np.array([c[0] for c in bleed_candidates], dtype=np.float64)
                for idx_c, item in enumerate(bleed_candidates):
                    start_s, end_s, _pitch, _conf, _kind = item
                    g_rms = stem_envelope_level(stem_envelopes, "guitar", start_s, end_s)
                    p_rms = stem_envelope_level(stem_envelopes, "piano", start_s, end_s)
                    v_rms = stem_envelope_level(stem_envelopes, "vocals", start_s, end_s)
                    if p_rms >= 0.55 * max(g_rms, 1e-6):
                        continue
                    if v_rms >= 0.90 * max(g_rms, 1e-6) and g_rms < 0.025:
                        continue
                    sim_count = int(np.sum(np.abs(bleed_onsets - start_s) <= 0.050))
                    if sim_count >= 3 and p_rms >= 0.35 * max(g_rms, 1e-6):
                        continue
                    selected.append(item)
            else:
                selected.extend(bleed_candidates)

        if is_isolated_stem and not selected and bass_fallback:
            selected = bass_fallback

        # Deduplicate near-identical overlapping notes of the same pitch (e.g. when YourMT3+
        # emits the same note on both prog=29 guitar and prog=48 strings within 45ms).
        # Prefer higher-priority program kinds (guitar > synth_lead > bass_low > bleed_candidate).
        selected.sort(
            key=lambda t: (t[2], t[0], -_PROGRAM_KIND_PRIORITY.get(t[4], 0), -t[3])
        )
        deduped: list[RawNoteEvent] = []
        for start_s, end_s, pitch, conf, kind in selected:
            if deduped and deduped[-1].pitch_midi == pitch and (start_s - deduped[-1].onset_sec) <= 0.045:
                deduped[-1].offset_sec = round(max(deduped[-1].offset_sec, end_s), 4)
                deduped[-1].confidence = round(max(deduped[-1].confidence, conf), 3)
                prev_prio = _PROGRAM_KIND_PRIORITY.get(deduped[-1].source_program_kind or "", -1)
                curr_prio = _PROGRAM_KIND_PRIORITY.get(kind, -1)
                if curr_prio > prev_prio:
                    deduped[-1].source_program_kind = kind
                continue
            deduped.append(
                RawNoteEvent(
                    onset_sec=round(max(0.0, start_s), 4),
                    offset_sec=round(max(start_s + 0.045, end_s), 4),
                    pitch_midi=pitch,
                    confidence=round(conf, 3),
                    source_program_kind=kind,
                )
            )
        deduped.sort(key=lambda e: (e.onset_sec, e.pitch_midi))
        return deduped

    def transcribe(
        self,
        guitar_wav_path: Path | str,
        prefer_gpu: bool = True,
        full_mix_path: Path | str | None = None,
        lead_aux_path: Path | str | None = None,
        stem_envelopes_path: Path | str | None = None,
        include_bass_low: bool | None = None,
    ) -> tuple[list[RawNoteEvent], str]:
        del lead_aux_path
        import torch

        device_str = "cuda:0" if (prefer_gpu and torch.cuda.is_available()) else "cpu"
        stem_envelopes = load_stem_envelopes(stem_envelopes_path)

        # Primary path: `mt3-infer` (YPTF.MoE+Multi PyTorch checkpoint)
        if importlib.util.find_spec("mt3_infer") is not None:
            model = self._get_mt3_model(device_str)
            target_path = Path(guitar_wav_path)
            is_isolated = True
            # Note: full_mix_path can be opted into via env var for A/B experiments;
            # default source will be validated empirically in benchmarks below.
            if (
                full_mix_path is not None
                and Path(full_mix_path).is_file()
                and os.environ.get("TABSTUDIO_YOURMT3_USE_FULL_MIX", "").strip().lower()
                in ("1", "true", "yes")
            ):
                target_path = Path(full_mix_path)
                is_isolated = False

            mono, sr = load_audio(target_path, target_sr=16000, mono=True)
            if mono.size < 512 or float(np.max(np.abs(mono))) < 1e-5:
                return [], device_str

            # Peak-normalize gently only if audio exceeds [-1, 1]
            peak = float(np.max(np.abs(mono)))
            if peak > 1.0:
                mono = (mono / peak).astype(np.float32)

            midi_obj = model.transcribe(mono.astype(np.float32), sr=sr)
            if device_str.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

            events = self._extract_guitar_events_from_midi(
                midi_obj,
                is_isolated_stem=is_isolated,
                stem_envelopes=stem_envelopes,
                include_bass_low=include_bass_low,
            )
            return events, device_str

        # Legacy fallback path: custom `yourmt3` package exposing `transcribe_file()`
        import yourmt3  # type: ignore[import-not-found]

        ckpt_dir = self._find_checkpoint_dir()
        if hasattr(yourmt3, "transcribe_file"):
            raw = yourmt3.transcribe_file(
                str(guitar_wav_path),
                device=device_str,
                checkpoint_dir=str(ckpt_dir) if ckpt_dir else None,
            )
        else:
            raise RuntimeError("Installed yourmt3 package does not expose transcribe_file().")

        events: list[RawNoteEvent] = []
        for item in raw:
            onset = float(item["onset_sec"])
            offset = float(item["offset_sec"])
            pitch = int(item["pitch_midi"])
            if not (GUITAR_MIN_MIDI <= pitch <= GUITAR_MAX_MIDI) or offset - onset < 0.045:
                continue
            events.append(
                RawNoteEvent(
                    onset_sec=round(max(0.0, onset), 4),
                    offset_sec=round(offset, 4),
                    pitch_midi=pitch,
                    confidence=round(float(np.clip(item.get("confidence", 0.85), 0.1, 0.99)), 3),
                    string_hint=item.get("string_hint"),
                    fret_hint=item.get("fret_hint"),
                )
            )
        events.sort(key=lambda e: (e.onset_sec, e.pitch_midi))
        return events, device_str
