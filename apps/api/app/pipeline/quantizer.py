from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.domain.ids import new_id
from app.domain.models import (
    PPQ,
    ArticulationKind,
    BeatAnchor,
    ChordSymbol,
    GuitarScore,
    InstrumentSetup,
    RawNoteEvent,
    ScoreBeat,
    ScoreMeasure,
    TabNote,
)
from app.domain.tunings import playable_positions
from app.pipeline.music_theory import apply_soft_theory_priors
from app.pipeline.rhythm_chords import build_adjusted_beat_anchors, ms_to_tick

# Standard musical duration table: (duration_tick, dotted, tuplet)
# Ordered largest to smallest for greedy tiling
_STANDARD_DURATIONS: tuple[tuple[int, bool, tuple[int, int] | None], ...] = (
    (3840, False, None),      # whole
    (2880, True, None),       # dotted half
    (1920, False, None),      # half
    (1440, True, None),       # dotted quarter
    (960, False, None),       # quarter
    (720, True, None),        # dotted 8th
    (640, False, (3, 2)),     # quarter triplet
    (480, False, None),       # 8th
    (360, True, None),        # dotted 16th
    (320, False, (3, 2)),     # 8th triplet
    (240, False, None),       # 16th
    (160, False, (3, 2)),     # 16th triplet
    (120, False, None),       # 32nd
)

_DURATION_LOOKUP: dict[int, tuple[bool, tuple[int, int] | None]] = {
    dur: (dotted, tuplet) for dur, dotted, tuplet in _STANDARD_DURATIONS
}

_BINARY_DURATIONS: tuple[tuple[int, bool, tuple[int, int] | None], ...] = tuple(
    item for item in _STANDARD_DURATIONS if item[2] is None
)


@dataclass
class _NoteCluster:
    onset_sec: float
    offset_sec: float
    events: list[RawNoteEvent]
    strum_direction: str | None = None
    start_tick: int = 0
    end_tick: int = 0
    raw_onset_tick: int = 0
    grid_step: int = 240
    is_triplet: bool = False


def _parse_articulation(hint: str | None) -> list[ArticulationKind]:
    if not hint:
        return []
    try:
        return [ArticulationKind(hint)]
    except ValueError:
        return []


def _filter_ghost_notes(raw_notes: Sequence[RawNoteEvent]) -> list[RawNoteEvent]:
    """Filter out ultra-short and low-confidence harmonic ghost artifacts."""
    kept: list[RawNoteEvent] = []
    for note in raw_notes:
        dur = note.offset_sec - note.onset_sec
        if dur < 0.045:
            continue
        if dur < 0.075 and note.confidence < 0.35:
            continue
        if note.confidence < 0.12:
            continue
        kept.append(note)
    kept.sort(key=lambda n: (n.onset_sec, n.pitch_midi))
    return kept


def _cluster_strums(events: Sequence[RawNoteEvent], window_sec: float = 0.040) -> list[_NoteCluster]:
    """Cluster near-simultaneous chord strums within `window_sec` (40ms) into unified clusters."""
    if not events:
        return []
    clusters: list[_NoteCluster] = []
    cur: list[RawNoteEvent] = [events[0]]
    cur_start = events[0].onset_sec

    for ev in events[1:]:
        if ev.onset_sec - cur_start <= window_sec:
            cur.append(ev)
        else:
            clusters.append(_finalize_cluster(cur))
            cur = [ev]
            cur_start = ev.onset_sec
    clusters.append(_finalize_cluster(cur))
    return clusters


def _finalize_cluster(events: list[RawNoteEvent]) -> _NoteCluster:
    # Deduplicate same pitch inside a strum window (keep highest confidence / longest)
    by_pitch: dict[int, RawNoteEvent] = {}
    for ev in events:
        existing = by_pitch.get(ev.pitch_midi)
        if existing is None or (ev.confidence, ev.duration_sec) > (existing.confidence, existing.duration_sec):
            by_pitch[ev.pitch_midi] = ev

    # Cap to 6 simultaneous strings (highest confidence first, then keep sorted by pitch)
    unique = sorted(by_pitch.values(), key=lambda e: (-e.confidence, e.pitch_midi))[:6]
    unique.sort(key=lambda e: e.pitch_midi)

    # Estimate strum direction if >= 3 notes span >= 12ms
    strum_dir: str | None = None
    if len(unique) >= 3:
        by_time = sorted(unique, key=lambda e: e.onset_sec)
        spread = by_time[-1].onset_sec - by_time[0].onset_sec
        if spread >= 0.012:
            pitches_in_time = [e.pitch_midi for e in by_time]
            if pitches_in_time[-1] > pitches_in_time[0]:
                strum_dir = "down"
            elif pitches_in_time[-1] < pitches_in_time[0]:
                strum_dir = "up"

    onset_sec = min(e.onset_sec for e in unique)
    offset_sec = max(e.offset_sec for e in unique)
    return _NoteCluster(
        onset_sec=onset_sec,
        offset_sec=offset_sec,
        events=unique,
        strum_direction=strum_dir,
    )


def _snap_to_step(tick: int, beat_start: int, step: int) -> int:
    rel = tick - beat_start
    snapped_rel = int(round(rel / step)) * step
    return beat_start + snapped_rel


def _decompose_duration(
    duration_tick: int,
    prefer_triplet: bool = False,
) -> list[tuple[int, bool, tuple[int, int] | None]]:
    """Decompose any positive tick span into exact standard musical duration tokens."""
    if duration_tick <= 0:
        return []
    if duration_tick in _DURATION_LOOKUP:
        dotted, tuplet = _DURATION_LOOKUP[duration_tick]
        return [(duration_tick, dotted, tuplet)]

    table = _STANDARD_DURATIONS if prefer_triplet else _BINARY_DURATIONS
    parts: list[tuple[int, bool, tuple[int, int] | None]] = []
    remaining = int(duration_tick)

    while remaining > 0:
        matched = False
        for dur, dotted, tuplet in table:
            if dur <= remaining:
                parts.append((dur, dotted, tuplet))
                remaining -= dur
                matched = True
                break
        if not matched:
            # Fallback to full table if binary couldn't match a triplet remainder (e.g. 160/320/640)
            for dur, dotted, tuplet in _STANDARD_DURATIONS:
                if dur <= remaining:
                    parts.append((dur, dotted, tuplet))
                    remaining -= dur
                    matched = True
                    break
        if not matched:
            # Final safeguard for tiny sub-32nd remainder
            parts.append((remaining, False, None))
            remaining = 0

    return parts


def _initial_tab_note(
    ev: RawNoteEvent,
    setup: InstrumentSetup,
    tied_from_prev: bool = False,
) -> TabNote:
    """Create a TabNote with a valid provisional string/fret (later optimized by solve_fingering)."""
    string_num = ev.string_hint
    fret = ev.fret_hint
    if string_num is None or fret is None:
        positions = playable_positions(ev.pitch_midi, setup.open_strings_midi, setup.capo_fret)
        if positions:
            # Pick lowest-fret valid position provisionally
            string_num, fret = min(positions, key=lambda p: (p[1], p[0]))
        else:
            string_num, fret = 6, 0

    vel = int(min(127, max(40, round(55 + 65 * ev.confidence))))
    return TabNote(
        note_id=new_id("note"),
        pitch_midi=ev.pitch_midi,
        string_number=string_num,
        fret=fret,
        velocity=vel,
        confidence=round(float(ev.confidence), 3),
        tied_from_prev=tied_from_prev,
        articulations=[] if tied_from_prev else _parse_articulation(ev.articulation_hint),
        user_locked=False,
    )


def _emit_rest_beats(start_tick: int, end_tick: int, prefer_triplet: bool = False) -> list[ScoreBeat]:
    """Emit explicit rest beats covering `[start_tick, end_tick)` cleanly."""
    beats: list[ScoreBeat] = []
    cursor = start_tick
    # Split rests at quarter-note boundaries first if not a clean multi-beat span
    total = end_tick - start_tick
    if total <= 0:
        return beats

    if total in _DURATION_LOOKUP and (start_tick % PPQ == 0 or total < PPQ):
        dotted, tuplet = _DURATION_LOOKUP[total]
        return [
            ScoreBeat(
                beat_id=new_id("beat"),
                start_tick=start_tick,
                duration_tick=total,
                tuplet=tuplet,
                dotted=dotted,
                is_rest=True,
                notes=[],
            )
        ]

    while cursor < end_tick:
        next_beat = ((cursor // PPQ) + 1) * PPQ
        if cursor % PPQ == 0:
            # Consume as much full-beat span as fits cleanly
            span = end_tick - cursor
        else:
            span = min(end_tick, next_beat) - cursor
        for dur, dotted, tuplet in _decompose_duration(span, prefer_triplet=prefer_triplet or (span % 160 == 0 and span % 240 != 0)):
            beats.append(
                ScoreBeat(
                    beat_id=new_id("beat"),
                    start_tick=cursor,
                    duration_tick=dur,
                    tuplet=tuplet,
                    dotted=dotted,
                    is_rest=True,
                    notes=[],
                )
            )
            cursor += dur
    return beats


def quantize_raw_notes(
    raw_notes: Sequence[RawNoteEvent],
    beat_anchors: Sequence[BeatAnchor],
    bpm: float = 120.0,
    chords: Sequence[ChordSymbol] | None = None,
    setup: InstrumentSetup | None = None,
    time_signature: tuple[int, int] = (4, 4),
    tempo_multiplier: float = 1.0,
    beat_offset: int = 0,
    ppq: int = PPQ,
    *,
    apply_theory_priors: bool = True,
    high_conf_threshold: float = 0.55,
) -> GuitarScore:
    """Stage 5: Quantize RawNoteEvents onto BeatAnchor grid with soft theory priors, 16th/triplet selection, ties, and rests."""
    active_setup = setup.model_copy(deep=True) if setup is not None else InstrumentSetup()
    numerator, denominator = int(time_signature[0]), int(time_signature[1])
    measure_ticks = max(ppq, int(round(numerator * (ppq * 4 / denominator))))

    adj_anchors, eff_bpm = build_adjusted_beat_anchors(
        beat_anchors,
        base_bpm=bpm,
        tempo_multiplier=tempo_multiplier,
        beat_offset=beat_offset,
        ppq=ppq,
    )

    # Scale chord ticks for tempo_multiplier & beat_offset before applying theory priors
    scaled_chords: list[ChordSymbol] = []
    for ch in chords or []:
        new_tick = int(round(ch.tick * tempo_multiplier)) + int(beat_offset) * ppq
        if new_tick >= 0:
            scaled_chords.append(
                ChordSymbol(
                    tick=new_tick,
                    label=ch.label,
                    root_pc=ch.root_pc,
                    quality=ch.quality,
                    confidence=ch.confidence,
                )
            )
    scaled_chords.sort(key=lambda c: c.tick)

    filtered = _filter_ghost_notes(raw_notes)
    if apply_theory_priors and filtered:
        filtered = apply_soft_theory_priors(
            filtered,
            chords=scaled_chords,
            beat_anchors=adj_anchors,
            bpm=eff_bpm,
            ppq=ppq,
            high_conf_threshold=high_conf_threshold,
        )

    # Tempo-adaptive strum window: up to 40ms at moderate tempos, tightened at fast
    # tempos so rapid 16th-note runs are not collapsed into simultaneous chords.
    sixteenth_sec = (60.0 / max(40.0, eff_bpm)) / 4.0
    strum_window_sec = min(0.040, max(0.022, 0.38 * sixteenth_sec))
    clusters = _cluster_strums(filtered, window_sec=strum_window_sec)

    # Convert cluster onsets/offsets to raw continuous ticks
    raw_onsets: list[int] = []
    raw_offsets: list[int] = []
    for cl in clusters:
        t_on = ms_to_tick(cl.onset_sec * 1000.0, adj_anchors, bpm=eff_bpm, ppq=ppq)
        t_off = ms_to_tick(cl.offset_sec * 1000.0, adj_anchors, bpm=eff_bpm, ppq=ppq)
        raw_onsets.append(max(0, t_on))
        raw_offsets.append(max(t_on + 120, t_off))

    # Group clusters by quarter-note beat index to decide 16th (240) vs 8th-triplet (320) grid per beat
    by_beat: dict[int, list[int]] = {}
    for idx, t_on in enumerate(raw_onsets):
        beat_idx = t_on // ppq
        by_beat.setdefault(beat_idx, []).append(idx)

    triplet_beats: set[int] = set()
    for beat_idx, indices in by_beat.items():
        beat_start = beat_idx * ppq
        # Only consider triplet subdivision if at least 2 notes fall in the beat
        if len(indices) >= 2:
            err_16 = sum(abs(raw_onsets[i] - _snap_to_step(raw_onsets[i], beat_start, 240)) for i in indices) / len(indices)
            err_3 = sum(abs(raw_onsets[i] - _snap_to_step(raw_onsets[i], beat_start, 320)) for i in indices) / len(indices)
            # Check that at least one note actually lands on a triplet off-beat (320 or 640)
            has_inner_triplet = any(
                (_snap_to_step(raw_onsets[i], beat_start, 320) - beat_start) in (320, 640)
                for i in indices
            )
            if has_inner_triplet and (err_3 + 22.0 < err_16):
                triplet_beats.add(beat_idx)

    # Snap each cluster's start_tick & end_tick to its beat's selected grid
    for idx, cl in enumerate(clusters):
        beat_idx = raw_onsets[idx] // ppq
        beat_start = beat_idx * ppq
        use_triplet = beat_idx in triplet_beats
        step = 320 if use_triplet else 240
        snapped_on = _snap_to_step(raw_onsets[idx], beat_start, step)
        # If onset snapped forward onto the next beat, adopt that beat's subdivision
        eff_beat_idx = snapped_on // ppq
        if eff_beat_idx != beat_idx:
            use_triplet = eff_beat_idx in triplet_beats
            step = 320 if use_triplet else 240
        off_beat_idx = raw_offsets[idx] // ppq
        off_step = 320 if off_beat_idx in triplet_beats else 240
        snapped_off = _snap_to_step(raw_offsets[idx], off_beat_idx * ppq, off_step)
        if snapped_off <= snapped_on:
            snapped_off = snapped_on + step
        cl.raw_onset_tick = raw_onsets[idx]
        cl.grid_step = step
        cl.start_tick = max(0, snapped_on)
        cl.end_tick = max(cl.start_tick + step, snapped_off)
        cl.is_triplet = use_triplet

    # Resolve collisions at identical start_tick:
    # - Truly simultaneous clusters merge into one chord beat.
    # - Distinct sequentially picked notes (> strum_window_sec apart) prefer an adjacent
    #   free grid slot so fast 16th-note runs and repeated alternate-picked notes are preserved.
    ordered_clusters = sorted(clusters, key=lambda c: (c.start_tick, c.onset_sec))
    merged: list[_NoteCluster] = []
    for idx, cl in enumerate(ordered_clusters):
        if merged and merged[-1].start_tick == cl.start_tick:
            prev = merged[-1]
            is_distinct_pick = (cl.onset_sec - prev.onset_sec) > strum_window_sec
            if is_distinct_pick:
                # Option 1: advance current cluster to next grid slot if open and reasonably close
                next_raw_start = ordered_clusters[idx + 1].start_tick if idx + 1 < len(ordered_clusters) else None
                cand_next = cl.start_tick + cl.grid_step
                if (
                    abs(cl.raw_onset_tick - cand_next) <= cl.grid_step * 0.95
                    and (next_raw_start is None or cand_next < next_raw_start)
                ):
                    cl.start_tick = cand_next
                    cl.end_tick = max(cl.end_tick, cand_next + cl.grid_step)
                    merged.append(cl)
                    continue
                # Option 2: nudge previous cluster back one grid slot if free and closer to its raw onset
                prev_prev_start = merged[-2].start_tick if len(merged) >= 2 else -1
                cand_prev = prev.start_tick - prev.grid_step
                if (
                    cand_prev >= 0
                    and cand_prev > prev_prev_start
                    and abs(prev.raw_onset_tick - cand_prev) <= prev.grid_step * 0.95
                ):
                    prev.start_tick = cand_prev
                    prev.end_tick = max(prev.end_tick, cand_prev + prev.grid_step)
                    merged.append(cl)
                    continue

            combined_events = prev.events + cl.events
            new_cl = _finalize_cluster(combined_events)
            new_cl.start_tick = prev.start_tick
            new_cl.end_tick = max(prev.end_tick, cl.end_tick)
            new_cl.raw_onset_tick = min(prev.raw_onset_tick, cl.raw_onset_tick)
            new_cl.grid_step = prev.grid_step
            new_cl.is_triplet = prev.is_triplet or cl.is_triplet
            merged[-1] = new_cl
        else:
            merged.append(cl)

    # Trim overlaps and bridge tiny spurious micro-rests between legato notes
    for i in range(len(merged) - 1):
        cur = merged[i]
        nxt = merged[i + 1]
        nxt_start = nxt.start_tick
        if cur.end_tick > nxt_start:
            cur.end_tick = nxt_start
        elif cur.end_tick < nxt_start:
            gap_ticks = nxt_start - cur.end_tick
            cur_measure_end = ((cur.start_tick // measure_ticks) + 1) * measure_ticks
            is_dead_note = any(ev.articulation_hint == "dead_note" for ev in cur.events)
            if not is_dead_note and gap_ticks <= cur.grid_step and nxt_start <= cur_measure_end:
                raw_gap_sec = nxt.onset_sec - cur.offset_sec
                ioi_sec = max(1e-3, nxt.onset_sec - cur.onset_sec)
                if raw_gap_sec <= 0.12 or raw_gap_sec <= 0.35 * ioi_sec:
                    cur.end_tick = nxt_start

    # Determine total measure count covering anchors & notes
    last_tick = 0
    if adj_anchors:
        last_tick = max(last_tick, adj_anchors[-1].tick)
    if merged:
        last_tick = max(last_tick, merged[-1].end_tick)
    num_measures = max(1, (last_tick + measure_ticks - 1) // measure_ticks)
    if last_tick == 0:
        num_measures = 1

    # Split clusters across barlines into per-measure segments with tie tracking
    # Each segment: (start_tick, end_tick, cluster, tied_from_prev)
    measure_segments: list[list[tuple[int, int, _NoteCluster, bool]]] = [[] for _ in range(num_measures)]
    for cl in merged:
        seg_start = cl.start_tick
        seg_end = min(cl.end_tick, num_measures * measure_ticks)
        is_tied = False
        while seg_start < seg_end:
            m_idx = seg_start // measure_ticks
            if m_idx >= num_measures:
                break
            m_end = (m_idx + 1) * measure_ticks
            piece_end = min(seg_end, m_end)
            if piece_end > seg_start:
                measure_segments[m_idx].append((seg_start, piece_end, cl, is_tied))
            seg_start = piece_end
            is_tied = True

    # Build ScoreMeasure objects ensuring exact measure tiling
    measures: list[ScoreMeasure] = []
    for m_idx in range(num_measures):
        m_start = m_idx * measure_ticks
        m_end = m_start + measure_ticks
        segs = sorted(measure_segments[m_idx], key=lambda s: s[0])

        beats: list[ScoreBeat] = []
        cursor = m_start
        for seg_start, seg_end, cl, seg_tied in segs:
            if seg_start > cursor:
                beats.extend(_emit_rest_beats(cursor, seg_start))
                cursor = seg_start
            elif seg_start < cursor:
                seg_start = cursor
            if seg_end <= seg_start:
                continue

            dur_total = seg_end - seg_start
            parts = _decompose_duration(dur_total, prefer_triplet=cl.is_triplet)
            part_cursor = seg_start
            for p_idx, (dur, dotted, tuplet) in enumerate(parts):
                tied_flag = seg_tied or (p_idx > 0)
                notes = [
                    _initial_tab_note(ev, active_setup, tied_from_prev=tied_flag)
                    for ev in cl.events
                ]
                beats.append(
                    ScoreBeat(
                        beat_id=new_id("beat"),
                        start_tick=part_cursor,
                        duration_tick=dur,
                        tuplet=tuplet,
                        dotted=dotted,
                        is_rest=False,
                        strum_direction=None if tied_flag else cl.strum_direction,
                        notes=notes,
                    )
                )
                part_cursor += dur
            cursor = part_cursor

        if cursor < m_end:
            beats.extend(_emit_rest_beats(cursor, m_end))

        m_chords = [c for c in scaled_chords if m_start <= c.tick < m_end]
        measures.append(
            ScoreMeasure(
                index=m_idx,
                start_tick=m_start,
                numerator=numerator,
                denominator=denominator,
                bpm=eff_bpm,
                chords=m_chords,
                beats=beats,
            )
        )

    return GuitarScore(
        ppq=ppq,
        bpm=eff_bpm,
        time_signature=(numerator, denominator),
        tempo_multiplier=tempo_multiplier,
        beat_offset=beat_offset,
        setup=active_setup,
        beat_anchors=adj_anchors,
        measures=measures,
    )
