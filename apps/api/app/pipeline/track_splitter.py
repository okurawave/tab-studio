"""Adaptive Lead / Rhythm / Main統合 multi-guitar stream separation (Stage 5a).

Design principles (zero song overfitting):
- Strict solo-guitar protection: `mix_classification == "solo_guitar"` or tracks
  where fewer than 8% of active bars exhibit genuine multi-guitar overlap are NEVER
  split (single unified `main_notes` stream preserved for solo acoustic, fingerstyle,
  and single-guitar recordings).
- Universal biomechanical & acoustic cues: 1-hand fretboard playability, stereo pan
  clustering, polyphony texture (3-6 note chord strums vs monophonic/dyadic/octave
  lead lines), articulations (bend/vibrato/tap vs palm_mute/dead_note), register,
  and half-measure Viterbi continuity smoothing.
- `Main統合` builds a practical 1-guitar playable arrangement: takes Lead exclusively
  during active lead half-measures and seamlessly fills Rhythm during >= 2-beat lead
  rests.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.domain.models import PPQ, BeatAnchor, RawNoteEvent
from app.domain.tunings import playable_positions
from app.pipeline.rhythm_chords import ms_to_tick

_LEAD_ARTICULATIONS = frozenset({"bend", "vibrato", "tap"})
_MELODIC_ARTICULATIONS = frozenset({"bend", "vibrato", "tap", "slide", "hammer_on", "pull_off", "harmonic"})
_RHYTHM_ARTICULATIONS = frozenset({"palm_mute", "dead_note"})

_STANDARD_OPEN = (64, 59, 55, 50, 45, 40)
_ALT_LOW_OPENS = (
    (64, 59, 55, 50, 45, 38),  # Drop D
    (63, 58, 54, 49, 44, 39),  # Half-Step Down
    (62, 57, 53, 48, 43, 38),  # Whole-Step Down
)


@dataclass(frozen=True)
class SplitStreamsResult:
    """Output of multi-guitar stream separation."""

    is_multi_guitar: bool
    main_notes: list[RawNoteEvent]
    lead_notes: list[RawNoteEvent]
    rhythm_notes: list[RawNoteEvent]
    overlap_bar_ratio: float


@dataclass
class _VerticalCluster:
    onset_sec: float
    offset_sec: float
    tick: int
    bar_idx: int
    half_bar_idx: int
    events: list[RawNoteEvent]


@dataclass
class _StreamUnit:
    onset_sec: float
    tick: int
    bar_idx: int
    half_bar_idx: int
    events: list[RawNoteEvent]
    forced_role: str | None = None  # "lead" | "rhythm" | None
    lead_score: float = 0.0


def _event_arts(ev: RawNoteEvent) -> set[str]:
    arts = {a.value for a in (ev.articulations or ())}
    if ev.articulation_hint:
        arts.add(str(ev.articulation_hint))
    return arts


def _playable_on_tuning(
    pitches: list[int],
    open_strings: Sequence[int],
    max_span: int = 5,
) -> bool:
    if len(pitches) > 6:
        return False
    cand_lists: list[list[tuple[int, int]]] = []
    for p in pitches:
        pos = playable_positions(p, open_strings, capo_fret=0, max_fret=22)
        if not pos:
            return False
        cand_lists.append(pos)

    # Order most-constrained pitches first for fast pruning
    cand_lists.sort(key=len)
    used_strings: set[int] = set()
    fretted: list[int] = []

    def backtrack(idx: int) -> bool:
        if idx == len(cand_lists):
            return True
        for s, f in cand_lists[idx]:
            if s in used_strings:
                continue
            if f > 0:
                lo = min(min(fretted), f) if fretted else f
                hi = max(max(fretted), f) if fretted else f
                if hi - lo > max_span:
                    continue
                fretted.append(f)
            used_strings.add(s)
            if backtrack(idx + 1):
                return True
            used_strings.discard(s)
            if f > 0:
                fretted.pop()
        return False

    return backtrack(0)


def _is_playable_one_hand(pitches: Sequence[int], max_span: int = 5) -> bool:
    """Return True if all simultaneous pitches can be played cleanly with 1 hand on 1 guitar."""
    unique = sorted(set(int(p) for p in pitches))
    if len(unique) <= 1:
        return True
    if len(unique) > 6:
        return False
    if _playable_on_tuning(unique, _STANDARD_OPEN, max_span=max_span):
        return True
    if unique[0] < 40:
        for alt in _ALT_LOW_OPENS:
            if _playable_on_tuning(unique, alt, max_span=max_span):
                return True
    return False


def _is_power_chord(pitches: Sequence[int]) -> bool:
    u = sorted(set(int(p) for p in pitches))
    if len(u) == 2:
        return (u[1] - u[0] == 7) and u[0] <= 55
    if len(u) == 3:
        return (u[1] - u[0] == 7) and (u[2] - u[0] == 12) and u[0] <= 55
    return False


def _is_octave_dyad(pitches: Sequence[int]) -> bool:
    u = sorted(set(int(p) for p in pitches))
    return len(u) == 2 and (u[1] - u[0] == 12) and u[0] >= 46


def _is_double_stop(pitches: Sequence[int]) -> bool:
    u = sorted(set(int(p) for p in pitches))
    return len(u) == 2 and (u[1] - u[0] in (3, 4, 5, 8, 9)) and u[0] >= 53


def _cluster_vertical_events(
    sorted_notes: Sequence[RawNoteEvent],
    beat_anchors: Sequence[BeatAnchor],
    bpm: float,
    measure_ticks: int,
    half_bar_ticks: int,
    window_sec: float = 0.045,
) -> list[_VerticalCluster]:
    if not sorted_notes:
        return []

    clusters: list[_VerticalCluster] = []
    cur: list[RawNoteEvent] = [sorted_notes[0]]
    cur_start = sorted_notes[0].onset_sec

    def _finish(evs: list[RawNoteEvent]) -> _VerticalCluster:
        evs_sorted = sorted(evs, key=lambda e: (e.pitch_midi, -e.confidence))
        onset = min(e.onset_sec for e in evs_sorted)
        offset = max(e.offset_sec for e in evs_sorted)
        tick = max(0, ms_to_tick(onset * 1000.0, beat_anchors, bpm=bpm, ppq=PPQ))
        return _VerticalCluster(
            onset_sec=onset,
            offset_sec=offset,
            tick=tick,
            bar_idx=tick // measure_ticks,
            half_bar_idx=tick // half_bar_ticks,
            events=evs_sorted,
        )

    for ev in sorted_notes[1:]:
        if ev.onset_sec - cur_start <= window_sec:
            cur.append(ev)
        else:
            clusters.append(_finish(cur))
            cur = [ev]
            cur_start = ev.onset_sec
    clusters.append(_finish(cur))
    return clusters


def _has_bimodal_pan(notes: Sequence[RawNoteEvent], threshold: float = 0.28) -> bool:
    pans = sorted(float(e.pan) for e in notes if e.pan is not None)
    if len(pans) < 2:
        return False
    if pans[-1] - pans[0] < threshold:
        return False
    if len(pans) == 2:
        return (pans[1] - pans[0]) >= threshold
    # Find largest gap partition and verify cluster means separate by >= threshold
    best_gap = -1.0
    split_idx = 1
    for i in range(1, len(pans)):
        gap = pans[i] - pans[i - 1]
        if gap > best_gap:
            best_gap = gap
            split_idx = i
    lo_mean = float(np.mean(pans[:split_idx]))
    hi_mean = float(np.mean(pans[split_idx:]))
    return (hi_mean - lo_mean) >= threshold


def _detect_overlap_bars(
    clusters: Sequence[_VerticalCluster],
    all_notes: Sequence[RawNoteEvent],
) -> tuple[set[int], set[int]]:
    """Return `(overlap_bars, active_bars)` identifying bars with genuine multi-guitar overlap."""
    by_bar: dict[int, list[_VerticalCluster]] = {}
    for cl in clusters:
        by_bar.setdefault(cl.bar_idx, []).append(cl)

    active_bars = set(by_bar.keys())
    overlap_bars: set[int] = set()

    # Pre-sort all_notes by onset for efficient sustaining-overlap lookup
    for bar_idx, bar_clusters in by_bar.items():
        bar_notes = [e for cl in bar_clusters for e in cl.events]
        if len(bar_notes) < 2:
            continue

        # Precompute bar-level independent upper melodic motion
        # Never count 1-hand playable >=3-note chord strums (uniform pan, no lead art)
        # as an "independent upper voice" (protects single-guitar open G -> C strums!).
        upper_cluster_tops: list[int] = []
        upper_articulated_count = 0
        lower_chord_clusters = 0
        for cl in bar_clusters:
            pitches = sorted({e.pitch_midi for e in cl.events})
            if len(pitches) >= 3:
                lower_chord_clusters += 1
            top_ev = max(cl.events, key=lambda e: e.pitch_midi)
            top_arts = _event_arts(top_ev)
            has_lead_art = bool(top_arts & _LEAD_ARTICULATIONS)
            if has_lead_art:
                upper_articulated_count += 1
            if top_ev.pitch_midi >= 62 or has_lead_art:
                if (
                    len(pitches) <= 2
                    or has_lead_art
                    or not _is_playable_one_hand(pitches)
                    or _has_bimodal_pan(cl.events, threshold=0.25)
                ):
                    upper_cluster_tops.append(top_ev.pitch_midi)

        has_independent_upper_voice = (
            len(set(upper_cluster_tops)) >= 2 and len(upper_cluster_tops) >= 2
        ) or (upper_articulated_count >= 1 and len(upper_cluster_tops) >= 1)

        # Criterion (b): bar-level stereo pan separation
        if len(bar_notes) >= 3 and _has_bimodal_pan(bar_notes, threshold=0.28):
            pans = sorted(float(e.pan) for e in bar_notes if e.pan is not None)
            if len(pans) >= 4:
                best_i = max(range(1, len(pans)), key=lambda i: pans[i] - pans[i - 1])
                if best_i >= 2 and (len(pans) - best_i) >= 2:
                    if float(np.mean(pans[best_i:])) - float(np.mean(pans[:best_i])) >= 0.28:
                        overlap_bars.add(bar_idx)
                        continue

        bar_start_sec = bar_clusters[0].onset_sec
        bar_end_sec = bar_clusters[-1].onset_sec
        # Notes that could be sustaining into this bar
        candidate_sustain = [
            n
            for n in all_notes
            if n.onset_sec <= bar_end_sec and n.offset_sec >= bar_start_sec + 0.04 and n.confidence >= 0.35
        ]

        is_overlap = False
        for cl in bar_clusters:
            sim_events = list(cl.events)
            # Include notes already sounding from earlier beats that continue clearly through this onset
            for other in candidate_sustain:
                if other.onset_sec < cl.onset_sec - 0.045 and other.offset_sec >= cl.onset_sec + 0.060:
                    sim_events.append(other)

            sim_pitches = sorted({e.pitch_midi for e in sim_events})
            if len(sim_pitches) < 2:
                continue

            span = sim_pitches[-1] - sim_pitches[0]
            playable = _is_playable_one_hand(sim_pitches)

            # Criterion (a1): simultaneous polyphony spans >= 14 semitones with unplayable 1-hand stretch
            if span >= 14 and not playable:
                is_overlap = True
                break

            # Criterion (a2): >= 4 simultaneous notes while distinct melodic/articulated upper voice moves independently
            # (require either unplayable voicing OR a distinct 1-2 note melodic onset over sustaining chord)
            if len(sim_pitches) >= 4 and has_independent_upper_voice:
                if not playable or len({e.pitch_midi for e in cl.events}) <= 2:
                    is_overlap = True
                    break

            # Criterion (b): simultaneous pan clusters differ by >= 0.28
            if _has_bimodal_pan(sim_events, threshold=0.28):
                is_overlap = True
                break

            # Criterion (c): foreground lead voice overlaps simultaneous lower chord strums (3+ chord voices)
            if len(sim_pitches) >= 4:
                ordered_ev = sorted(sim_events, key=lambda e: e.pitch_midi)
                top_ev = ordered_ev[-1]
                lower_ev = [e for e in ordered_ev[:-1] if e.pitch_midi < top_ev.pitch_midi]
                lower_unique = sorted({e.pitch_midi for e in lower_ev})
                if len(lower_unique) >= 3:
                    top_arts = _event_arts(top_ev)
                    lower_mean_conf = float(np.mean([e.confidence for e in lower_ev]))
                    has_lead_art = bool(top_arts & _LEAD_ARTICULATIONS)
                    has_pan_sep = (
                        top_ev.pan is not None
                        and any(e.pan is not None and abs(top_ev.pan - e.pan) >= 0.25 for e in lower_ev)
                    )
                    is_foreground_high = (
                        top_ev.pitch_midi >= 64
                        and (top_ev.pitch_midi - lower_unique[-1] >= 4 or top_ev.confidence >= lower_mean_conf + 0.04)
                    )
                    is_melodic_onset_over_sustain = (
                        len({e.pitch_midi for e in cl.events}) <= 2 and has_independent_upper_voice
                    )
                    if has_lead_art or has_pan_sep or (
                        is_foreground_high and (not playable or is_melodic_onset_over_sustain)
                    ):
                        is_overlap = True
                        break

        if not is_overlap and lower_chord_clusters >= 1 and has_independent_upper_voice:
            # Also catch bars where a 3+ note rhythm chord sustains across rapid upper melody notes
            # even if short decay clipped exact offset overlap
            chord_bars_low = [
                e.pitch_midi for cl in bar_clusters if len({x.pitch_midi for x in cl.events}) >= 3 for e in cl.events
            ]
            if chord_bars_low and upper_cluster_tops:
                if min(upper_cluster_tops) >= max(64, int(np.median(chord_bars_low)) + 10):
                    # Verify not just a single playable chord + 1 single upper note
                    if len(upper_cluster_tops) >= 3 or upper_articulated_count >= 1:
                        is_overlap = True

        if is_overlap:
            overlap_bars.add(bar_idx)

    return overlap_bars, active_bars


def _try_split_cluster(
    cl: _VerticalCluster,
    overlap_bars: set[int],
    lead_pan_center: float | None,
    rhythm_pan_center: float | None,
) -> tuple[list[RawNoteEvent], list[RawNoteEvent]] | None:
    """Attempt intra-cluster split into `(rhythm_events, lead_events)` when a single onset mixes 2 guitars."""
    evs = sorted(cl.events, key=lambda e: (e.pitch_midi, -e.confidence))
    n = len(evs)
    if n < 2:
        return None

    # 1. Explicit stereo pan split inside simultaneous cluster
    pan_evs = [e for e in evs if e.pan is not None]
    if len(pan_evs) == n and _has_bimodal_pan(evs, threshold=0.26):
        by_pan = sorted(evs, key=lambda e: float(e.pan or 0.0))
        best_i = max(range(1, n), key=lambda i: float(by_pan[i].pan or 0.0) - float(by_pan[i - 1].pan or 0.0))
        grp_a = by_pan[:best_i]
        grp_b = by_pan[best_i:]
        pan_a = float(np.mean([float(e.pan or 0.0) for e in grp_a]))
        pan_b = float(np.mean([float(e.pan or 0.0) for e in grp_b]))
        if abs(pan_b - pan_a) >= 0.26:
            # Decide which pan group is Lead vs Rhythm
            if lead_pan_center is not None and rhythm_pan_center is not None and abs(lead_pan_center - rhythm_pan_center) >= 0.20:
                score_a_lead = abs(pan_a - rhythm_pan_center) - abs(pan_a - lead_pan_center)
                score_b_lead = abs(pan_b - rhythm_pan_center) - abs(pan_b - lead_pan_center)
                if score_a_lead > score_b_lead:
                    return sorted(grp_b, key=lambda e: e.pitch_midi), sorted(grp_a, key=lambda e: e.pitch_midi)
                return sorted(grp_a, key=lambda e: e.pitch_midi), sorted(grp_b, key=lambda e: e.pitch_midi)
            # Fallback: higher pitch / fewer voices / lead articulations = Lead
            a_lead = float(np.mean([e.pitch_midi for e in grp_a])) - 4.0 * len(grp_a)
            b_lead = float(np.mean([e.pitch_midi for e in grp_b])) - 4.0 * len(grp_b)
            if a_lead > b_lead:
                return sorted(grp_b, key=lambda e: e.pitch_midi), sorted(grp_a, key=lambda e: e.pitch_midi)
            return sorted(grp_a, key=lambda e: e.pitch_midi), sorted(grp_b, key=lambda e: e.pitch_midi)

    pitches = [e.pitch_midi for e in evs]
    playable = _is_playable_one_hand(pitches)
    in_overlap_zone = (
        cl.bar_idx in overlap_bars
        or (cl.bar_idx - 1) in overlap_bars
        or (cl.bar_idx + 1) in overlap_bars
    )

    # 2. 2-note cluster: only split if unplayable wide stretch (>= 14st) in an overlap context
    if n == 2:
        if (pitches[1] - pitches[0] >= 14) and not playable:
            return [evs[0]], [evs[1]]
        if (_event_arts(evs[1]) & _LEAD_ARTICULATIONS) and (pitches[1] - pitches[0] >= 10) and evs[0].pitch_midi <= 53:
            return [evs[0]], [evs[1]]
        return None

    # 3. >= 3-note cluster: check whether top 1 or top 2 notes are a lead voice above a rhythm chord
    # Candidate cut positions: top 1 note (cut = n - 1) or top 2 notes if octave/double-stop (cut = n - 2)
    candidates: list[int] = []
    if n >= 4:
        top2 = [evs[-2].pitch_midi, evs[-1].pitch_midi]
        if _is_octave_dyad(top2) or _is_double_stop(top2):
            candidates.append(n - 2)
    candidates.append(n - 1)

    for cut in candidates:
        lower = evs[:cut]
        upper = evs[cut:]
        if len(lower) < 2:
            continue
        gap = upper[0].pitch_midi - lower[-1].pitch_midi
        upper_has_lead_art = any(_event_arts(e) & _LEAD_ARTICULATIONS for e in upper)
        upper_conf = float(np.mean([e.confidence for e in upper]))
        lower_conf = float(np.mean([e.confidence for e in lower]))

        if upper_has_lead_art and (gap >= 3 or len(lower) >= 3 or not playable):
            return lower, upper
        if not playable and gap >= 5:
            return lower, upper
        if not playable and in_overlap_zone and len(lower) >= 3 and upper[0].pitch_midi >= 64:
            if gap >= 4 or upper_conf >= lower_conf - 0.04:
                return lower, upper

    # If unplayable with >= 3 notes and none of the top-1/top-2 cuts had gap >= 5, split at largest pitch gap
    if not playable and n >= 3:
        best_cut = max(range(1, n), key=lambda i: (evs[i].pitch_midi - evs[i - 1].pitch_midi, i))
        return evs[:best_cut], evs[best_cut:]

    return None


def _prelim_unit_lead_score(
    evs: Sequence[RawNoteEvent],
    song_mean_conf: float,
    lead_pan_center: float | None = None,
    rhythm_pan_center: float | None = None,
) -> float:
    """Compute Lead (+) vs Rhythm (-) affinity score from universal guitar texture & acoustic cues."""
    pitches = sorted({e.pitch_midi for e in evs})
    n = len(pitches)
    mean_pitch = float(np.mean(pitches))
    max_pitch = float(pitches[-1])
    mean_conf = float(np.mean([e.confidence for e in evs]))
    all_arts: set[str] = set()
    for e in evs:
        all_arts |= _event_arts(e)

    score = 0.0

    # 1. Polyphony & guitar voicing texture
    if n == 1:
        if mean_pitch >= 64:
            score += 1.25
        elif mean_pitch >= 60:
            score += 0.75
        elif mean_pitch >= 55:
            score += 0.25
        elif mean_pitch <= 46:
            score -= 1.05
        elif mean_pitch <= 52:
            score -= 0.60
    elif n == 2:
        if _is_octave_dyad(pitches):
            score += 1.25
        elif _is_double_stop(pitches):
            score += 1.15
        elif _is_power_chord(pitches):
            score -= 1.55
        elif mean_pitch <= 55:
            score -= 0.75
        elif mean_pitch >= 62:
            score += 0.65
    else:
        if _is_power_chord(pitches):
            score -= 2.35
        else:
            score -= 1.85 + 0.30 * min(3, n - 3)

    # 2. Articulations
    if all_arts & _LEAD_ARTICULATIONS:
        score += 2.40
    elif all_arts & _MELODIC_ARTICULATIONS:
        score += 0.90 if max_pitch >= 58 else 0.35

    if all_arts & _RHYTHM_ARTICULATIONS:
        score -= 1.65 if mean_pitch <= 58 else 0.65

    # 3. Register & prominence cues
    if max_pitch >= 68:
        score += 0.65
    elif max_pitch >= 64:
        score += 0.35
    elif max_pitch <= 50:
        score -= 0.65

    conf_delta = float(np.clip((mean_conf - song_mean_conf) * 1.4, -0.45, 0.45))
    score += conf_delta

    # 4. Spatial pan affinity (if stereo panning separates lead vs rhythm)
    pans = [float(e.pan) for e in evs if e.pan is not None]
    if pans:
        unit_pan = float(np.mean(pans))
        if (
            lead_pan_center is not None
            and rhythm_pan_center is not None
            and abs(lead_pan_center - rhythm_pan_center) >= 0.22
        ):
            pan_adv = abs(unit_pan - rhythm_pan_center) - abs(unit_pan - lead_pan_center)
            score += float(np.clip(pan_adv * 2.2, -1.25, 1.25))

    return score


def _estimate_pan_centers(
    clusters: Sequence[_VerticalCluster],
    song_mean_conf: float,
) -> tuple[float | None, float | None]:
    lead_pans: list[float] = []
    rhythm_pans: list[float] = []
    for cl in clusters:
        pans = [float(e.pan) for e in cl.events if e.pan is not None]
        if not pans:
            continue
        # Only use clear single-guitar clusters to estimate global pan centers
        if _has_bimodal_pan(cl.events, threshold=0.28):
            continue
        sc = _prelim_unit_lead_score(cl.events, song_mean_conf)
        mp = float(np.mean(pans))
        if sc >= 1.1:
            lead_pans.append(mp)
        elif sc <= -1.1:
            rhythm_pans.append(mp)

    if len(lead_pans) >= 2 and len(rhythm_pans) >= 2:
        lc = float(np.median(lead_pans))
        rc = float(np.median(rhythm_pans))
        if abs(lc - rc) >= 0.22:
            return lc, rc
    return None, None


def _viterbi_smooth_undivided_units(units: list[_StreamUnit]) -> list[str]:
    """2-state Viterbi smoothing (RHYTHM=0, LEAD=1) over undivided units for phrase continuity."""
    n = len(units)
    if n == 0:
        return []

    # Compute mild 0.5-bar window homogeneity bias so a single guitar riff isn't chopped every 16th note
    by_hb: dict[int, list[int]] = {}
    for idx, u in enumerate(units):
        by_hb.setdefault(u.half_bar_idx, []).append(idx)

    hb_bias: dict[int, float] = {}
    for hb, idxs in by_hb.items():
        if len(idxs) < 2:
            hb_bias[hb] = 0.0
            continue
        max_poly = max(len({e.pitch_midi for e in units[i].events}) for i in idxs)
        all_p = [e.pitch_midi for i in idxs for e in units[i].events]
        # Only add window-average bias when the half-bar looks like one coherent texture
        if max_poly <= 2 and (max(all_p) - min(all_p) <= 14):
            hb_bias[hb] = 0.35 * float(np.mean([units[i].lead_score for i in idxs]))
        else:
            hb_bias[hb] = 0.0

    # dp[i][s] = min cost ending at unit i in state s (0=rhythm, 1=lead)
    dp = np.zeros((n, 2), dtype=np.float64)
    back = np.zeros((n, 2), dtype=np.int32)

    s0 = units[0].lead_score + hb_bias.get(units[0].half_bar_idx, 0.0)
    dp[0, 0] = s0     # cost of choosing RHYTHM when lead_score is positive
    dp[0, 1] = -s0    # cost of choosing LEAD when lead_score is positive

    for i in range(1, n):
        prev_u = units[i - 1]
        curr_u = units[i]
        sc = curr_u.lead_score + hb_bias.get(curr_u.half_bar_idx, 0.0)
        emit = (sc, -sc)

        same_hb = prev_u.half_bar_idx == curr_u.half_bar_idx
        prev_poly = len({e.pitch_midi for e in prev_u.events})
        curr_poly = len({e.pitch_midi for e in curr_u.events})
        prev_pitch = float(np.mean([e.pitch_midi for e in prev_u.events]))
        curr_pitch = float(np.mean([e.pitch_midi for e in curr_u.events]))
        texture_jump = (prev_poly >= 3) != (curr_poly >= 3)
        pitch_jump = abs(curr_pitch - prev_pitch) >= 10.0

        if same_hb:
            switch_pen = 0.45 if (texture_jump or pitch_jump) else 1.65
        elif curr_u.half_bar_idx - prev_u.half_bar_idx == 1:
            switch_pen = 0.25 if (texture_jump or pitch_jump) else 0.75
        else:
            switch_pen = 0.15

        for s_curr in (0, 1):
            stay_cost = dp[i - 1, s_curr] + emit[s_curr]
            swap_cost = dp[i - 1, 1 - s_curr] + switch_pen + emit[s_curr]
            if stay_cost <= swap_cost:
                dp[i, s_curr] = stay_cost
                back[i, s_curr] = s_curr
            else:
                dp[i, s_curr] = swap_cost
                back[i, s_curr] = 1 - s_curr

    states = [0] * n
    states[-1] = 1 if dp[-1, 1] < dp[-1, 0] else 0
    for i in range(n - 2, -1, -1):
        states[i] = int(back[i + 1, states[i + 1]])

    return ["lead" if s == 1 else "rhythm" for s in states]


def split_guitar_streams(
    raw_notes: Sequence[RawNoteEvent],
    beat_anchors: Sequence[BeatAnchor],
    bpm: float = 120.0,
    *,
    mix_classification: str = "band_mix",
    time_signature: tuple[int, int] = (4, 4),
) -> SplitStreamsResult:
    """Detect multi-guitar overlap and separate into Lead, Rhythm, and 1-guitar Main統合 streams."""
    sorted_notes = sorted(raw_notes, key=lambda n: (n.onset_sec, n.pitch_midi))

    # Strict anti-overfitting solo protection
    if mix_classification == "solo_guitar" or len(sorted_notes) < 8:
        return SplitStreamsResult(
            is_multi_guitar=False,
            main_notes=list(sorted_notes),
            lead_notes=[],
            rhythm_notes=[],
            overlap_bar_ratio=0.0,
        )

    numerator, denominator = int(time_signature[0]), int(time_signature[1])
    measure_ticks = max(PPQ, int(round(numerator * (PPQ * 4 / denominator))))
    half_bar_ticks = max(PPQ, measure_ticks // 2)

    clusters = _cluster_vertical_events(
        sorted_notes,
        beat_anchors=beat_anchors,
        bpm=bpm,
        measure_ticks=measure_ticks,
        half_bar_ticks=half_bar_ticks,
        window_sec=0.045,
    )
    if not clusters:
        return SplitStreamsResult(
            is_multi_guitar=False,
            main_notes=list(sorted_notes),
            lead_notes=[],
            rhythm_notes=[],
            overlap_bar_ratio=0.0,
        )

    overlap_bars, active_bars = _detect_overlap_bars(clusters, sorted_notes)
    overlap_bar_ratio = len(overlap_bars) / max(1, len(active_bars))

    # Require >= 8% of active bars to show genuine multi-guitar overlap before splitting
    if overlap_bar_ratio < 0.08:
        return SplitStreamsResult(
            is_multi_guitar=False,
            main_notes=list(sorted_notes),
            lead_notes=[],
            rhythm_notes=[],
            overlap_bar_ratio=round(float(overlap_bar_ratio), 4),
        )

    song_mean_conf = float(np.mean([n.confidence for n in sorted_notes]))
    lead_pan_center, rhythm_pan_center = _estimate_pan_centers(clusters, song_mean_conf)

    # Split mixed simultaneous clusters and collect undivided units for Viterbi smoothing
    forced_lead_events: list[RawNoteEvent] = []
    forced_rhythm_events: list[RawNoteEvent] = []
    undivided_units: list[_StreamUnit] = []

    for cl in clusters:
        split_pair = _try_split_cluster(cl, overlap_bars, lead_pan_center, rhythm_pan_center)
        if split_pair is not None:
            r_evs, l_evs = split_pair
            forced_rhythm_events.extend(r_evs)
            forced_lead_events.extend(l_evs)
        else:
            score = _prelim_unit_lead_score(
                cl.events,
                song_mean_conf=song_mean_conf,
                lead_pan_center=lead_pan_center,
                rhythm_pan_center=rhythm_pan_center,
            )
            undivided_units.append(
                _StreamUnit(
                    onset_sec=cl.onset_sec,
                    tick=cl.tick,
                    bar_idx=cl.bar_idx,
                    half_bar_idx=cl.half_bar_idx,
                    events=list(cl.events),
                    forced_role=None,
                    lead_score=score,
                )
            )

    roles = _viterbi_smooth_undivided_units(undivided_units)

    lead_notes: list[RawNoteEvent] = list(forced_lead_events)
    rhythm_notes: list[RawNoteEvent] = list(forced_rhythm_events)
    for unit, role in zip(undivided_units, roles):
        if role == "lead":
            lead_notes.extend(unit.events)
        else:
            rhythm_notes.extend(unit.events)

    lead_notes.sort(key=lambda n: (n.onset_sec, n.pitch_midi))
    rhythm_notes.sort(key=lambda n: (n.onset_sec, n.pitch_midi))

    # Guard against degenerate one-sided split
    if not lead_notes or not rhythm_notes:
        return SplitStreamsResult(
            is_multi_guitar=False,
            main_notes=list(sorted_notes),
            lead_notes=[],
            rhythm_notes=[],
            overlap_bar_ratio=round(float(overlap_bar_ratio), 4),
        )

    # Build Main統合 (1-guitar playable arrangement) over half-measure (2-beat) windows:
    # - Active lead window -> take lead_notes exclusively
    # - Silent lead window (rest >= half-measure / 2 beats) -> seamlessly fill with rhythm_notes
    lead_by_win: dict[int, list[RawNoteEvent]] = {}
    rhythm_by_win: dict[int, list[RawNoteEvent]] = {}
    max_win = 0

    for ev in lead_notes:
        t = max(0, ms_to_tick(ev.onset_sec * 1000.0, beat_anchors, bpm=bpm, ppq=PPQ))
        w = t // half_bar_ticks
        lead_by_win.setdefault(w, []).append(ev)
        if w > max_win:
            max_win = w

    for ev in rhythm_notes:
        t = max(0, ms_to_tick(ev.onset_sec * 1000.0, beat_anchors, bpm=bpm, ppq=PPQ))
        w = t // half_bar_ticks
        rhythm_by_win.setdefault(w, []).append(ev)
        if w > max_win:
            max_win = w

    main_notes: list[RawNoteEvent] = []
    for w in range(max_win + 1):
        l_evs = lead_by_win.get(w, [])
        r_evs = rhythm_by_win.get(w, [])
        lead_active = bool(l_evs) and any(e.confidence >= 0.28 for e in l_evs)
        if lead_active:
            main_notes.extend(l_evs)
        elif r_evs:
            main_notes.extend(r_evs)
        elif l_evs:
            main_notes.extend(l_evs)

    main_notes.sort(key=lambda n: (n.onset_sec, n.pitch_midi))

    return SplitStreamsResult(
        is_multi_guitar=True,
        main_notes=main_notes,
        lead_notes=lead_notes,
        rhythm_notes=rhythm_notes,
        overlap_bar_ratio=round(float(overlap_bar_ratio), 4),
    )
