"""Soft probabilistic music-theory priors for guitar transcription post-processing.

Design principles:
- NEVER hard-snap note pitches to a diatonic scale.
- High-confidence notes (`confidence >= high_conf_threshold`) are strictly
  preserved so blues notes, chromatic passing tones, jazz alterations, and
  borrowed chords are never deleted or altered.
- Local sliding-window + global Krumhansl-Schmuckler key estimation tracks
  modulations without overfitting to any single genre or song.
- Simultaneous overtone ghost suppression distinguishes balanced intentional
  guitar voicings (power chords, rock octave chords, fingerstyle voicings) from
  weaker harmonic bleed at +12, +19, and +24 semitones.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.domain.models import PPQ, BeatAnchor, ChordSymbol, RawNoteEvent
from app.domain.tunings import NOTE_NAMES_SHARP
from app.pipeline.rhythm_chords import CHORD_TEMPLATES, tick_to_ms

# Krumhansl-Kessler major and minor key profiles (pitch-class offsets 0..11 from tonic)
KRUMHANSL_MAJOR_PROFILE: tuple[float, ...] = (
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
)
KRUMHANSL_MINOR_PROFILE: tuple[float, ...] = (
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
)

_MAJOR_ARR = np.asarray(KRUMHANSL_MAJOR_PROFILE, dtype=np.float64)
_MINOR_ARR = np.asarray(KRUMHANSL_MINOR_PROFILE, dtype=np.float64)

# Precompute rotated, z-normalized templates for all 24 keys (12 major + 12 minor)
_KEY_CANDIDATES: list[tuple[int, str, np.ndarray, np.ndarray]] = []
for _mode, _base in (("major", _MAJOR_ARR), ("minor", _MINOR_ARR)):
    _lo, _hi = float(np.min(_base)), float(np.max(_base))
    # Map profile smoothly into [0.18, 0.96] (soft prior: never 0.0)
    _soft_base = 0.18 + 0.78 * ((_base - _lo) / max(1e-9, _hi - _lo))
    for _tonic in range(12):
        _rot = np.roll(_base, _tonic)
        _rot_centered = _rot - float(np.mean(_rot))
        _rot_norm = _rot_centered / max(1e-9, float(np.linalg.norm(_rot_centered)))
        _soft_rot = np.roll(_soft_base, _tonic)
        _KEY_CANDIDATES.append((_tonic, _mode, _rot_norm, _soft_rot))


@dataclass(frozen=True)
class KeyEstimate:
    """Probabilistic tonal center estimate with soft pitch-class prior weights."""

    tonic_pc: int
    mode: str
    confidence: float
    pc_weights: tuple[float, ...]

    @property
    def label(self) -> str:
        return f"{NOTE_NAMES_SHARP[self.tonic_pc % 12]} {self.mode}"


def _neutral_key() -> KeyEstimate:
    return KeyEstimate(
        tonic_pc=0,
        mode="major",
        confidence=0.0,
        pc_weights=(0.5,) * 12,
    )


def estimate_key_from_histogram(pc_hist: Sequence[float] | np.ndarray) -> KeyEstimate:
    """Estimate key and soft pitch-class prior weights from a 12-bin pitch-class histogram."""
    vec = np.asarray(pc_hist, dtype=np.float64).reshape(-1)
    if vec.size != 12 or float(np.sum(vec)) <= 1e-9:
        return _neutral_key()

    centered = vec - float(np.mean(vec))
    norm = float(np.linalg.norm(centered))
    if norm <= 1e-9:
        return _neutral_key()
    unit = centered / norm

    scored: list[tuple[float, int, str, np.ndarray]] = []
    for tonic, mode, tmpl_unit, soft_rot in _KEY_CANDIDATES:
        corr = float(np.dot(unit, tmpl_unit))
        scored.append((corr, tonic, mode, soft_rot))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_corr, best_tonic, best_mode, best_soft = scored[0]

    # Compare against strongest non-relative rival to gauge tonal ambiguity
    rel_tonic = (best_tonic + 9) % 12 if best_mode == "major" else (best_tonic + 3) % 12
    rel_mode = "minor" if best_mode == "major" else "major"
    rival_corr = 0.0
    for corr, tonic, mode, _ in scored[1:]:
        if tonic == rel_tonic and mode == rel_mode:
            continue
        rival_corr = corr
        break

    margin = max(0.0, best_corr - rival_corr)
    raw_conf = max(0.0, best_corr) * 0.78 + min(0.35, margin) * 0.65
    confidence = float(np.clip(raw_conf, 0.0, 1.0))

    # Blend soft key weights toward uniform 0.5 when tonal confidence is low
    alpha = float(np.clip(confidence, 0.0, 0.85))
    blended = (1.0 - alpha) * 0.5 + alpha * best_soft
    return KeyEstimate(
        tonic_pc=best_tonic,
        mode=best_mode,
        confidence=round(confidence, 3),
        pc_weights=tuple(round(float(x), 4) for x in blended),
    )


def _chord_time_sec(
    chord: ChordSymbol,
    beat_anchors: Sequence[BeatAnchor] | None,
    bpm: float,
    ppq: int,
) -> float:
    return tick_to_ms(chord.tick, beat_anchors or (), bpm=bpm, ppq=ppq) / 1000.0


def _accumulate_histogram(
    raw_notes: Sequence[RawNoteEvent],
    chords: Sequence[ChordSymbol] | None = None,
    beat_anchors: Sequence[BeatAnchor] | None = None,
    bpm: float = 120.0,
    ppq: int = PPQ,
    center_sec: float | None = None,
    half_window_sec: float | None = None,
) -> np.ndarray:
    """Build a 12-bin pitch-class distribution from notes and optional chords."""
    note_hist = np.zeros(12, dtype=np.float64)
    for note in raw_notes:
        if center_sec is not None and half_window_sec is not None:
            mid = 0.5 * (note.onset_sec + note.offset_sec)
            dist = abs(mid - center_sec)
            if dist > half_window_sec:
                continue
            temporal_w = max(0.15, 1.0 - (dist / max(1e-6, half_window_sec)))
        else:
            temporal_w = 1.0

        dur = float(np.clip(note.offset_sec - note.onset_sec, 0.06, 2.0))
        conf_w = float(max(0.05, note.confidence)) ** 1.5
        bass_w = 1.25 if note.pitch_midi < 55 else 1.0
        note_hist[note.pitch_midi % 12] += temporal_w * dur * conf_w * bass_w

    chord_hist = np.zeros(12, dtype=np.float64)
    if chords:
        for ch in chords:
            if center_sec is not None and half_window_sec is not None:
                t_ch = _chord_time_sec(ch, beat_anchors, bpm, ppq)
                dist = abs(t_ch - center_sec)
                if dist > half_window_sec:
                    continue
                temporal_w = max(0.15, 1.0 - (dist / max(1e-6, half_window_sec)))
            else:
                temporal_w = 1.0

            tmpl = CHORD_TEMPLATES.get(ch.quality, ((0, 1.0), (7, 0.9)))
            ch_w = temporal_w * max(0.2, float(ch.confidence))
            for iv, w in tmpl:
                chord_hist[(ch.root_pc + iv) % 12] += ch_w * w

    n_sum = float(np.sum(note_hist))
    c_sum = float(np.sum(chord_hist))
    if n_sum > 1e-9 and c_sum > 1e-9:
        return 0.72 * (note_hist / n_sum) + 0.28 * (chord_hist / c_sum)
    if n_sum > 1e-9:
        return note_hist / n_sum
    if c_sum > 1e-9:
        return chord_hist / c_sum
    return np.zeros(12, dtype=np.float64)


def estimate_global_key(
    raw_notes: Sequence[RawNoteEvent],
    chords: Sequence[ChordSymbol] | None = None,
    beat_anchors: Sequence[BeatAnchor] | None = None,
    bpm: float = 120.0,
    ppq: int = PPQ,
) -> KeyEstimate:
    """Estimate global tonal key from note and chord pitch-class distributions."""
    hist = _accumulate_histogram(
        raw_notes,
        chords=chords,
        beat_anchors=beat_anchors,
        bpm=bpm,
        ppq=ppq,
    )
    return estimate_key_from_histogram(hist)


def estimate_local_keys(
    raw_notes: Sequence[RawNoteEvent],
    chords: Sequence[ChordSymbol] | None = None,
    beat_anchors: Sequence[BeatAnchor] | None = None,
    bpm: float = 120.0,
    ppq: int = PPQ,
    window_sec: float = 12.0,
    hop_sec: float = 4.0,
) -> list[tuple[float, KeyEstimate]]:
    """Estimate local keys on a sliding window so modulations are tracked smoothly."""
    if not raw_notes and not chords:
        return []

    global_hist = _accumulate_histogram(
        raw_notes,
        chords=chords,
        beat_anchors=beat_anchors,
        bpm=bpm,
        ppq=ppq,
    )

    max_time = 0.0
    if raw_notes:
        max_time = max(max_time, max(n.offset_sec for n in raw_notes))
    if chords:
        max_time = max(
            max_time,
            max(_chord_time_sec(c, beat_anchors, bpm, ppq) for c in chords),
        )

    if max_time <= window_sec * 0.85:
        return [(0.5 * max_time, estimate_key_from_histogram(global_hist))]

    half_win = max(2.0, 0.5 * float(window_sec))
    step = max(1.0, float(hop_sec))
    centers = np.arange(half_win * 0.5, max_time + step * 0.5, step)

    local_keys: list[tuple[float, KeyEstimate]] = []
    for t_c in centers:
        local_hist = _accumulate_histogram(
            raw_notes,
            chords=chords,
            beat_anchors=beat_anchors,
            bpm=bpm,
            ppq=ppq,
            center_sec=float(t_c),
            half_window_sec=half_win,
        )
        if float(np.sum(local_hist)) <= 1e-9:
            blended_hist = global_hist
        else:
            # 82% local + 18% global keeps sparse windows stable while allowing modulations
            blended_hist = 0.82 * local_hist + 0.18 * global_hist
        local_keys.append((float(t_c), estimate_key_from_histogram(blended_hist)))

    return local_keys


def get_local_key_at(
    time_sec: float,
    local_keys: Sequence[tuple[float, KeyEstimate]],
    global_key: KeyEstimate,
) -> KeyEstimate:
    """Return the nearest local KeyEstimate for `time_sec`, falling back to `global_key`."""
    if not local_keys:
        return global_key
    best_key = local_keys[0][1]
    best_dist = abs(time_sec - local_keys[0][0])
    for t_c, key in local_keys[1:]:
        d = abs(time_sec - t_c)
        if d < best_dist:
            best_dist = d
            best_key = key
    return best_key


def chord_pitch_class_support(pitch_midi: int, chord: ChordSymbol | None) -> float:
    """Return a soft compatibility score in [0.0, 1.0] for `pitch_midi` against `chord`."""
    if chord is None:
        return 0.5

    interval = (pitch_midi - chord.root_pc) % 12
    tmpl = CHORD_TEMPLATES.get(chord.quality)
    if tmpl is None:
        return 0.5

    chord_tones = {iv: w for iv, w in tmpl}
    if interval in chord_tones:
        base_score = 0.85 + 0.12 * chord_tones[interval]
    else:
        # Consonant diatonic tensions relative to chord quality (2nd/9th, 4th/11th, 6th/13th, 7th)
        is_minor = chord.quality in ("m", "m7", "dim")
        tensions = {2, 5, 7, 10} if is_minor else {2, 5, 9, 11}
        if chord.quality == "5":
            tensions = {2, 3, 4, 5, 9, 10}
        base_score = 0.55 if interval in tensions else 0.20

    # Modulate strength by chord confidence so uncertain chords stay near neutral 0.5
    alpha = float(np.clip(chord.confidence, 0.0, 0.90))
    return float((1.0 - alpha) * 0.5 + alpha * base_score)


def _find_active_chord(
    time_sec: float,
    chord_timeline: Sequence[tuple[float, ChordSymbol]],
    max_lookback_sec: float = 8.0,
) -> ChordSymbol | None:
    """Return the active chord at `time_sec` from a sorted `(time_sec, ChordSymbol)` list."""
    if not chord_timeline:
        return None

    active: ChordSymbol | None = None
    active_t = -1e9
    for t_ch, ch in chord_timeline:
        if t_ch <= time_sec + 0.06:
            active = ch
            active_t = t_ch
        else:
            break

    if active is None:
        # If note is a tiny pre-attack before the very first chord, allow matching it
        if abs(chord_timeline[0][0] - time_sec) <= 0.15:
            return chord_timeline[0][1]
        return None

    if time_sec - active_t > max_lookback_sec:
        return None
    return active


def suppress_overtone_ghosts(
    events: Sequence[RawNoteEvent],
    window_sec: float = 0.045,
) -> list[RawNoteEvent]:
    """Suppress weak simultaneous harmonic overtone ghosts (+12, +19, +24 semitones).

    Carefully preserves intentional rock octave chords (balanced energy),
    3-note power chords (root + 5th + octave), open chord voicings, and strong
    independent treble melody notes.
    """
    if len(events) < 2:
        return list(events)

    ordered = sorted(events, key=lambda e: (e.onset_sec, e.pitch_midi))
    n = len(ordered)
    suppressed = [False] * n

    for i in range(n):
        cand = ordered[i]

        # Collect simultaneous lower neighbors within `window_sec`
        simultaneous_pitches: dict[int, float] = {}
        lower_neighbors: list[RawNoteEvent] = []
        for j in range(n):
            if j == i or suppressed[j]:
                continue
            other = ordered[j]
            if abs(other.onset_sec - cand.onset_sec) <= window_sec:
                prev_c = simultaneous_pitches.get(other.pitch_midi, -1.0)
                if other.confidence > prev_c:
                    simultaneous_pitches[other.pitch_midi] = other.confidence
                if other.pitch_midi < cand.pitch_midi:
                    lower_neighbors.append(other)

        if not lower_neighbors:
            continue

        is_ghost = False
        for fund in lower_neighbors:
            iv = cand.pitch_midi - fund.pitch_midi
            if iv not in (12, 19, 24):
                continue

            # Fundamental must be stronger than the candidate overtone
            if fund.confidence <= cand.confidence:
                continue

            ratio = cand.confidence / max(1e-6, fund.confidence)
            diff = fund.confidence - cand.confidence

            if iv == 12:
                # 2nd harmonic (octave): protect balanced rock octave chords and 3-note power chords
                has_fifth = (fund.pitch_midi + 7) in simultaneous_pitches
                if has_fifth:
                    # Power chord (root + 5th + octave): only prune extremely weak ghosts
                    if cand.confidence < 0.45 and diff >= 0.22 and ratio < 0.62:
                        is_ghost = True
                else:
                    if (
                        (cand.confidence < 0.62 and ratio < 0.68 and diff >= 0.16)
                        or (cand.pitch_midi >= 74 and cand.confidence < 0.55 and ratio < 0.78 and diff >= 0.12)
                    ):
                        is_ghost = True
            elif iv == 19:
                # 3rd harmonic (octave + 5th)
                has_stacked_oct = (fund.pitch_midi + 12) in simultaneous_pitches
                has_mid_chord_tone = any(
                    (fund.pitch_midi + d) in simultaneous_pitches for d in (3, 4, 7, 15, 16)
                )
                if not has_mid_chord_tone and cand.confidence < 0.65 and ratio < 0.78 and diff >= 0.12:
                    is_ghost = True
                elif (
                    has_stacked_oct
                    and cand.pitch_midi >= 74
                    and cand.confidence < 0.60
                    and ratio < 0.85
                    and diff >= 0.08
                ):
                    is_ghost = True
            elif iv == 24:
                # 4th harmonic (two octaves)
                has_stacked_oct = (fund.pitch_midi + 12) in simultaneous_pitches
                if cand.confidence < 0.68 and ratio < 0.82 and diff >= 0.10:
                    is_ghost = True
                elif (
                    has_stacked_oct
                    and cand.pitch_midi >= 74
                    and cand.confidence < 0.62
                    and ratio < 0.88
                    and diff >= 0.07
                ):
                    is_ghost = True

            if is_ghost:
                break

        if is_ghost:
            suppressed[i] = True

    return [ev for idx, ev in enumerate(ordered) if not suppressed[idx]]


def apply_soft_theory_priors(
    raw_notes: Sequence[RawNoteEvent],
    chords: Sequence[ChordSymbol] | None = None,
    beat_anchors: Sequence[BeatAnchor] | None = None,
    bpm: float = 120.0,
    ppq: int = PPQ,
    *,
    high_conf_threshold: float = 0.55,
    gray_keep_threshold: float = 0.20,
    theory_weight: float = 0.14,
    suppress_overtones: bool = True,
) -> list[RawNoteEvent]:
    """Apply soft music-theory evidence re-weighting and overtone ghost suppression.

    Guarantees:
    - Notes with `confidence >= high_conf_threshold` are NEVER deleted or pitch-snapped
      by key/chord priors (preserving blues notes, chromatic runs, jazz alterations).
    - Pitch values (`pitch_midi`) are NEVER modified.
    - Only uncertain gray-zone notes (`< high_conf_threshold`) receive soft confidence
      adjustment from local chord + local key consistency.
    """
    if not raw_notes:
        return []

    working = list(raw_notes)
    if suppress_overtones:
        working = suppress_overtone_ghosts(working)

    if not working:
        return []

    global_key = estimate_global_key(
        working,
        chords=chords,
        beat_anchors=beat_anchors,
        bpm=bpm,
        ppq=ppq,
    )
    local_keys = estimate_local_keys(
        working,
        chords=chords,
        beat_anchors=beat_anchors,
        bpm=bpm,
        ppq=ppq,
    )

    chord_timeline: list[tuple[float, ChordSymbol]] = []
    if chords:
        chord_timeline = sorted(
            ((_chord_time_sec(c, beat_anchors, bpm, ppq), c) for c in chords),
            key=lambda item: item[0],
        )

    result: list[RawNoteEvent] = []
    for note in working:
        # Ironclad high-confidence protection: never prune or pitch-snap confident notes
        if note.confidence >= high_conf_threshold:
            result.append(note)
            continue

        local_key = get_local_key_at(note.onset_sec, local_keys, global_key)
        key_score = local_key.pc_weights[note.pitch_midi % 12]
        active_chord = _find_active_chord(note.onset_sec, chord_timeline)

        if active_chord is not None:
            ch_score = chord_pitch_class_support(note.pitch_midi, active_chord)
            theory_score = 0.55 * ch_score + 0.45 * key_score
        else:
            theory_score = key_score

        delta = (theory_score - 0.5) * 2.0  # [-1.0, +1.0]
        adjusted_conf = float(np.clip(note.confidence + theory_weight * delta, 0.0, 1.0))

        dur = note.offset_sec - note.onset_sec
        keep_thresh = gray_keep_threshold
        if dur < 0.09 and theory_score < 0.34:
            keep_thresh = max(gray_keep_threshold, 0.27)

        if adjusted_conf < keep_thresh:
            continue

        if abs(adjusted_conf - note.confidence) >= 1e-3:
            result.append(note.model_copy(update={"confidence": round(adjusted_conf, 3)}))
        else:
            result.append(note)

    return result
