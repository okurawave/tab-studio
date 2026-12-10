from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.domain.models import (
    ArticulationKind,
    CapoCandidate,
    ChordSymbol,
    FingeringMode,
    GuitarScore,
    InstrumentSetup,
    RawNoteEvent,
    ScoreBeat,
    TabNote,
)
from app.domain.tunings import (
    MAX_FRET,
    OPEN_CHORD_SHAPES,
    OPEN_FRIENDLY_MAJOR_PCS,
    OPEN_FRIENDLY_MINOR_PCS,
    TUNING_PRESETS,
    effective_open_midi,
    fret_for_pitch,
    playable_positions,
)

BEAM_WIDTH = 28

_NATURAL_HARMONIC_FRETS = frozenset({12, 7, 5, 9, 4, 19})
_PRIMARY_HARMONIC_FRETS = frozenset({12, 7, 5})

_MODE_WEIGHTS: dict[FingeringMode, dict[str, float]] = {
    FingeringMode.STANDARD: {
        "move": 0.95,
        "string_cross": 0.25,
        "stretch": 1.15,
        "open_bonus": 0.95,
        "high_fret": 0.14,
        "chord_match": 1.60,
        "max_span": 5.0,
    },
    FingeringMode.ERGONOMIC: {
        "move": 1.65,
        "string_cross": 0.35,
        "stretch": 1.55,
        "open_bonus": 0.55,
        "high_fret": 0.08,
        "chord_match": 1.25,
        "max_span": 4.0,
    },
    FingeringMode.EASY: {
        "move": 0.65,
        "string_cross": 0.18,
        "stretch": 1.35,
        "open_bonus": 1.75,
        "high_fret": 0.42,
        "chord_match": 2.10,
        "max_span": 4.0,
    },
}


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    total = float(cum[-1])
    if total <= 0.0:
        return float(np.median(v))
    idx = int(np.searchsorted(cum, q * total, side="left"))
    return float(v[min(idx, len(v) - 1)])


def rank_capo_and_tunings(
    raw_notes: Sequence[RawNoteEvent],
    chords: Sequence[ChordSymbol] = (),
    is_acoustic: bool = False,
) -> list[CapoCandidate]:
    """Rank Standard (Capo 0..7) and alternate tunings by reachability, open resonance & chord shapes."""
    pitches = [int(n.pitch_midi) for n in raw_notes]
    confs = [float(n.confidence) for n in raw_notes]
    note_weights = np.array([max(0.05, c) ** 1.5 for c in confs], dtype=float) if confs else np.empty(0, dtype=float)
    total_weight = float(np.sum(note_weights)) if len(note_weights) else 1.0

    # Confident-note threshold prevents 1-2 low-confidence bass-bleed / subharmonic ghosts
    # from falsely triggering alternate detuned tunings or disqualifying valid Capo positions.
    if confs:
        median_conf = float(np.median(confs))
        low_conf_thresh = min(max(0.45, 0.72 * median_conf), median_conf * 0.95)
    else:
        low_conf_thresh = 0.45

    confident_low_indices = [
        i for i, (p, c) in enumerate(zip(pitches, confs)) if c >= low_conf_thresh and 36 <= p < 40
    ]
    confident_low_total_w = float(sum(note_weights[i] for i in confident_low_indices))
    robust_low_pitch = min((pitches[i] for i in confident_low_indices), default=None)

    candidate_specs: list[tuple[str, list[int], int]] = [
        ("Standard", list(TUNING_PRESETS["Standard"]), capo) for capo in range(0, 8)
    ]
    for alt_name in ("Half-Step Down", "Drop D", "Whole-Step Down", "DADGAD"):
        candidate_specs.append((alt_name, list(TUNING_PRESETS[alt_name]), 0))

    scored_results: list[tuple[float, CapoCandidate]] = []
    for tuning_name, open_midi, capo in candidate_specs:
        eff_open = [m + capo for m in open_midi]
        lowest_open = min(eff_open)
        highest_playable = max(eff_open) + MAX_FRET
        eff_open_set = set(eff_open)
        eff_open_pcs = {m % 12 for m in eff_open}

        # 1. Confidence-weighted reachability, low-note coverage & robust neck position
        below_count = 0
        if pitches:
            reach_w = 0.0
            below_w = 0.0
            open_exact_w = 0.0
            open_pc_w = 0.0
            mf_vals: list[float] = []
            mf_wts: list[float] = []

            for p, c, w in zip(pitches, confs, note_weights):
                if lowest_open <= p <= highest_playable:
                    reach_w += float(w)
                    pos = playable_positions(p, open_midi, capo)
                    if pos:
                        mf_vals.append(float(min(f for _, f in pos)))
                        mf_wts.append(float(w))
                elif p < lowest_open:
                    below_count += 1
                    # Down-weight low-confidence ghost notes below lowest_open
                    ghost_scale = 1.0 if c >= low_conf_thresh else 0.25
                    below_w += float(w) * ghost_scale

                if p in eff_open_set:
                    open_exact_w += float(w)
                if (p % 12) in eff_open_pcs:
                    open_pc_w += float(w)

            reach_ratio = reach_w / total_weight
            below_ratio = below_w / total_weight
            open_exact = open_exact_w / total_weight
            open_pc_ratio = open_pc_w / total_weight

            # Robust weighted Tukey trimean of minimum playable frets (immune to high-overtone outliers)
            if mf_vals:
                mf_arr = np.asarray(mf_vals, dtype=float)
                mw_arr = np.asarray(mf_wts, dtype=float)
                q25 = _weighted_quantile(mf_arr, mw_arr, 0.25)
                q50 = _weighted_quantile(mf_arr, mw_arr, 0.50)
                q75 = _weighted_quantile(mf_arr, mw_arr, 0.75)
                robust_min_fret = 0.25 * q25 + 0.50 * q50 + 0.25 * q75
            else:
                robust_min_fret = 12.0
            low_neck_score = float(np.clip(1.0 - (robust_min_fret / 12.0), 0.0, 1.0))
        else:
            reach_ratio = 1.0
            below_ratio = 0.0
            open_exact = 0.0
            open_pc_ratio = 0.0
            low_neck_score = 0.5

        # 2. Open chord-shape compatibility (relative to capo + tuning transposition)
        transpose_shift = (
            (open_midi[5] - 40) + capo
            if tuning_name in ("Standard", "Half-Step Down", "Whole-Step Down")
            else capo
        )
        chord_match_ratio = 0.0
        if chords:
            matched_w = 0.0
            chord_total_w = 0.0
            for ch in chords:
                cw = max(0.1, float(ch.confidence))
                chord_total_w += cw
                written_root = (ch.root_pc - transpose_shift) % 12
                if (written_root, ch.quality) in OPEN_CHORD_SHAPES:
                    matched_w += 1.0 * cw
                elif ch.quality in ("Maj", "7", "maj7", "add9", "sus4", "5") and written_root in OPEN_FRIENDLY_MAJOR_PCS:
                    matched_w += 0.7 * cw
                elif ch.quality in ("m", "m7") and written_root in OPEN_FRIENDLY_MINOR_PCS:
                    matched_w += 0.7 * cw
            chord_match_ratio = matched_w / max(1e-9, chord_total_w)

        # 3. Combine into playability score (0..100 without early saturation)
        acoustic_mult = 1.40 if is_acoustic else 1.0
        raw_score = (
            42.0 * reach_ratio
            - 52.0 * below_ratio
            + 16.5 * acoustic_mult * open_exact
            + 5.0 * open_pc_ratio
            + 18.0 * acoustic_mult * chord_match_ratio
            + 10.0 * low_neck_score
        )

        # Mild parsimony priors: avoid high capo or exotic tunings unless justified by reachability/chords
        unlocked_low_w = 0.0
        if tuning_name == "Standard" and capo == 0:
            raw_score += 3.2 if not is_acoustic else 1.8
        elif tuning_name == "Standard" and capo > 0:
            raw_score -= 0.70 * capo
        else:
            # Bonus if alternate tuning genuinely unlocks confident low notes (<40)
            if confident_low_indices and confident_low_total_w > 0.0:
                unlocked_low_w = float(
                    sum(note_weights[i] for i in confident_low_indices if pitches[i] >= lowest_open)
                )
            if unlocked_low_w > 0.0:
                unlock_cov = unlocked_low_w / max(1e-9, confident_low_total_w)
                low_share = unlocked_low_w / total_weight
                evidence_scale = min(1.0, 0.65 + 0.35 * min(1.0, low_share / 0.015))
                raw_score += 11.5 * unlock_cov * evidence_scale
                # Prefer exact lowest-string match (e.g. Half-Step Down for Eb2 over Whole-Step Down)
                if robust_low_pitch is not None and lowest_open == robust_low_pitch:
                    raw_score += 2.0
            else:
                raw_score -= 2.5

        # Build concise human-readable reason
        reasons: list[str] = []
        if unlocked_low_w > 0.0 and robust_low_pitch is not None:
            reasons.append(f"reaches low notes down to MIDI {max(lowest_open, robust_low_pitch)}")
        elif below_count > 0:
            reasons.append(f"{below_count} note(s) below lowest open string")
        else:
            reasons.append("100% pitch reachability")

        if chord_match_ratio >= 0.6 and chords:
            reasons.append(f"{int(round(chord_match_ratio * 100))}% open chord shapes")
        if open_exact >= 0.15:
            reasons.append(f"{int(round(open_exact * 100))}% open-string resonance")
        if capo > 0:
            reasons.insert(0, f"Capo {capo}")

        scored_results.append(
            (
                raw_score,
                CapoCandidate(
                    tuning_name=tuning_name,
                    open_strings_midi=open_midi,
                    capo_fret=capo,
                    playability_score=round(float(np.clip(raw_score, 0.0, 100.0)), 2),
                    reason="; ".join(reasons),
                ),
            )
        )

    scored_results.sort(key=lambda item: (-item[0], item[1].capo_fret, item[1].tuning_name != "Standard"))
    return [cand for _, cand in scored_results]


@dataclass(frozen=True)
class _Placement:
    note_id: str
    pitch_midi: int
    string_number: int
    fret: int
    locked: bool = False
    tied_from_prev: bool = False
    legato: bool = False
    articulations: tuple[str, ...] = ()
    timbre_brightness: float | None = None


def _active_chord_shapes(
    chord: ChordSymbol | None,
    setup: InstrumentSetup,
) -> list[dict[int, int]]:
    if chord is None:
        return []
    shift = (setup.open_strings_midi[5] - 40) + setup.capo_fret
    written_root = (chord.root_pc - shift) % 12
    shapes = list(OPEN_CHORD_SHAPES.get((written_root, chord.quality), []))
    if not shapes and chord.quality in ("7", "maj7", "add9", "sus4"):
        shapes = list(OPEN_CHORD_SHAPES.get((written_root, "Maj"), []))
    elif not shapes and chord.quality == "m7":
        shapes = list(OPEN_CHORD_SHAPES.get((written_root, "m"), []))
    return shapes


def _candidates_for_note(
    note: TabNote,
    setup: InstrumentSetup,
    locked_override: tuple[int, int] | None,
    timbre_brightness: float | None = None,
) -> list[_Placement]:
    art_vals = tuple(art.value for art in note.articulations)
    is_legato = any(
        art in (ArticulationKind.HAMMER_ON, ArticulationKind.PULL_OFF, ArticulationKind.SLIDE, ArticulationKind.TAP)
        for art in note.articulations
    )
    if locked_override is not None:
        s, f = locked_override
        return [
            _Placement(
                note_id=note.note_id,
                pitch_midi=note.pitch_midi,
                string_number=int(s),
                fret=int(f),
                locked=True,
                tied_from_prev=note.tied_from_prev,
                legato=is_legato,
                articulations=art_vals,
                timbre_brightness=timbre_brightness,
            )
        ]
    if note.user_locked:
        re_fret = fret_for_pitch(
            setup.open_strings_midi,
            note.string_number,
            note.pitch_midi,
            setup.capo_fret,
            max_fret=MAX_FRET,
        )
        if re_fret is not None:
            return [
                _Placement(
                    note_id=note.note_id,
                    pitch_midi=note.pitch_midi,
                    string_number=note.string_number,
                    fret=re_fret,
                    locked=True,
                    tied_from_prev=note.tied_from_prev,
                    legato=is_legato,
                    articulations=art_vals,
                    timbre_brightness=timbre_brightness,
                )
            ]

    positions = playable_positions(note.pitch_midi, setup.open_strings_midi, setup.capo_fret, max_fret=MAX_FRET)
    if not positions:
        # Fallback if pitch is below capo/tuning floor: fold up by octaves to find closest playable fret
        adjusted = note.pitch_midi
        while adjusted < min(setup.open_strings_midi) + setup.capo_fret and adjusted < 108:
            adjusted += 12
        positions = playable_positions(adjusted, setup.open_strings_midi, setup.capo_fret, max_fret=MAX_FRET)
    if not positions:
        positions = [(6, 0)]

    return [
        _Placement(
            note_id=note.note_id,
            pitch_midi=note.pitch_midi,
            string_number=s,
            fret=f,
            locked=False,
            tied_from_prev=note.tied_from_prev,
            legato=is_legato,
            articulations=art_vals,
            timbre_brightness=timbre_brightness,
        )
        for s, f in positions
    ]


def _fret_cost(
    string_number: int,
    fret: int,
    setup: InstrumentSetup,
    weights: dict[str, float],
) -> float:
    """Universal string-dependent fret cost reflecting wound-string acoustics & neck ergonomics."""
    if fret <= 0:
        return 0.0

    if setup.is_acoustic:
        cost = weights["high_fret"] * fret
        if setup.fingering_mode == FingeringMode.EASY and fret > 7:
            cost += 0.55 * (fret - 7)
        # Acoustic guitars join the body around fret 12-14: shift high-fret penalties lower.
        if string_number == 6:
            if fret > 5:
                cost += 0.30 * (fret - 5)
            if fret > 9:
                over = fret - 9
                cost += 2.20 * over + 0.35 * (over ** 2)
            if fret > 12:
                cost += 4.50 * (fret - 12)
        elif string_number == 5:
            if fret > 6:
                cost += 0.22 * (fret - 6)
            if fret > 9:
                over = fret - 9
                cost += 1.65 * over + 0.28 * (over ** 2)
            if fret > 12:
                cost += 3.50 * (fret - 12)
        elif string_number == 4:
            if fret > 7:
                cost += 0.16 * (fret - 7)
            if fret > 9:
                over = fret - 9
                cost += 1.20 * over + 0.22 * (over ** 2)
            if fret > 12:
                cost += 2.60 * (fret - 12)
        else:
            if fret > 12:
                over = fret - 12
                cost += 0.65 * over + 0.12 * (over ** 2)
    else:
        # Electric guitar:
        # - Plain treble strings (1, 2, 3) taper gently above fret 7 so high-neck lead solos
        #   (frets 12-22) stay naturally in a high box instead of being dragged down to low frets.
        # - Thick wound strings (6, 5, 4) get mild penalty above 7-9, strong escalating penalty
        #   above 12, and very steep penalty above 15.
        if string_number <= 3:
            if fret <= 7:
                cost = weights["high_fret"] * fret
            else:
                cost = weights["high_fret"] * (7.0 + 0.40 * (fret - 7))
            if setup.fingering_mode == FingeringMode.EASY and fret > 7:
                cost += 0.55 * (fret - 7)
            if string_number == 3 and fret > 17:
                cost += 0.35 * (fret - 17)
            elif string_number == 2 and fret > 20:
                cost += 0.35 * (fret - 20)
        else:
            cost = weights["high_fret"] * fret
            if setup.fingering_mode == FingeringMode.EASY and fret > 7:
                cost += 0.55 * (fret - 7)
            if string_number == 6:
                if fret > 7:
                    cost += 0.28 * (fret - 7)
                if fret > 12:
                    over = fret - 12
                    cost += 2.20 * over + 0.35 * (over ** 2)
                if fret > 15:
                    cost += 4.50 * (fret - 15)
            elif string_number == 5:
                if fret > 8:
                    cost += 0.20 * (fret - 8)
                if fret > 12:
                    over = fret - 12
                    cost += 1.65 * over + 0.28 * (over ** 2)
                if fret > 15:
                    cost += 3.50 * (fret - 15)
            elif string_number == 4:
                if fret > 9:
                    cost += 0.15 * (fret - 9)
                if fret > 12:
                    over = fret - 12
                    cost += 1.20 * over + 0.22 * (over ** 2)
                if fret > 15:
                    cost += 2.60 * (fret - 15)

    return cost


def _idiom_voicing_bonus(
    combo: tuple[_Placement, ...],
    setup: InstrumentSetup,
) -> float:
    """Negative cost adjustments rewarding universal idiomatic guitar chord & interval shapes."""
    n = len(combo)
    if n < 2 or n > 3:
        return 0.0

    wound_cap = 11 if setup.is_acoustic else 14
    if any(p.string_number >= 4 and p.fret > wound_cap for p in combo):
        return 0.0

    ordered = sorted(combo, key=lambda p: p.pitch_midi)
    electric = not setup.is_acoustic

    if n == 3:
        a, b, c = ordered
        # 3-note power chord (root + 5th + octave) on 3 adjacent strings (s, s-1, s-2)
        if (
            b.pitch_midi - a.pitch_midi == 7
            and c.pitch_midi - a.pitch_midi == 12
            and a.string_number - b.string_number == 1
            and b.string_number - c.string_number == 1
        ):
            df1 = b.fret - a.fret
            df2 = c.fret - a.fret
            if 0 <= df1 <= 3 and 0 <= df2 <= 3:
                drop_barre_bonus = -0.55 if (df1 == 0 and df2 == 0) else 0.0
                return (-4.60 if electric else -2.20) + drop_barre_bonus
        return 0.0

    a, b = ordered
    pitch_iv = b.pitch_midi - a.pitch_midi
    str_gap = a.string_number - b.string_number
    fret_delta = b.fret - a.fret

    # Octave chord (1-string skip): (6,4), (5,3), (4,2), (3,1) with +0..+3 fret offset
    if pitch_iv == 12 and str_gap == 2 and 0 <= fret_delta <= 3:
        return -3.80 if electric else -2.20

    # 2-note power chord (perfect 5th on adjacent strings)
    if pitch_iv == 7 and str_gap == 1 and 0 <= fret_delta <= 3:
        if a.string_number >= 4 and fret_delta <= 2:
            drop_barre_bonus = -0.25 if fret_delta == 0 else 0.0
            return (-2.40 if electric else -1.60) + drop_barre_bonus
        if abs(fret_delta) <= 2:
            return -1.35

    # Adjacent-string double-stops (3rds, 4ths, 6ths) with compact fret delta (0..2)
    if str_gap == 1 and pitch_iv in (3, 4, 5, 8, 9) and abs(fret_delta) <= 2:
        if abs(fret_delta) <= 1:
            base = (-1.45 if electric else -1.10) if a.string_number <= 4 else (-0.90 if electric else -0.75)
        else:
            # 2-fret diagonal double-stops are playable but less compact than 0-1 fret shapes
            base = (-0.95 if electric else -0.80) if a.string_number <= 4 else (-0.65 if electric else -0.55)
        # Compact 1-finger same-fret adjacent double-stop barre (e.g. 7/7, 9/9 on strings 3-2 or 4-3)
        if (
            electric
            and fret_delta == 0
            and (a.string_number, b.string_number) in ((3, 2), (4, 3))
            and 3 <= a.fret <= 15
        ):
            base -= 0.85
        return base

    # 1-string-skip 6ths on mid/treble strings: e.g. (3,1) or (4,2) with small fret delta
    if str_gap == 2 and pitch_iv in (8, 9) and a.string_number <= 4 and abs(fret_delta) <= 2:
        return -0.95 if electric else -0.80

    return 0.0


def _local_combo_cost(
    combo: tuple[_Placement, ...],
    setup: InstrumentSetup,
    weights: dict[str, float],
    chord_shapes: list[dict[int, int]],
) -> float:
    cost = 0.0
    acoustic_open_mult = 1.8 if setup.is_acoustic else 1.0
    fretted = [p.fret for p in combo if p.fret > 0]

    for p in combo:
        if p.fret == 0:
            cost -= weights["open_bonus"] * acoustic_open_mult
        else:
            cost += _fret_cost(p.string_number, p.fret, setup, weights)

        # Soft acoustic timbre string-gauge prior (strictly <= +/-0.45, weaker than biomechanics/idioms)
        if p.timbre_brightness is not None and not p.locked:
            tb = float(np.clip(p.timbre_brightness, 0.0, 1.0))
            if tb < 0.38:
                strength = (0.38 - tb) / 0.38
                if p.string_number in (3, 4) and 3 <= p.fret <= 14:
                    cost -= 0.35 * strength
                elif p.string_number in (1, 2) and p.fret <= 4:
                    cost += 0.30 * strength
            elif tb > 0.65:
                strength = (tb - 0.65) / 0.35
                if p.string_number in (1, 2) and p.fret <= 7:
                    cost -= 0.35 * strength
                elif p.string_number in (3, 4) and p.fret >= 7:
                    cost += 0.25 * strength

        # Physical articulation local constraints (bends cannot use open strings; harmonics favor node frets)
        if "bend" in p.articulations:
            if p.fret == 0:
                cost += 6.0 + weights["open_bonus"] * acoustic_open_mult
            elif p.fret == 1 and not setup.is_acoustic:
                cost += 1.8
            elif p.fret >= 2 and p.string_number <= 3:
                cost -= 0.45
        if "harmonic" in p.articulations:
            if p.fret in _NATURAL_HARMONIC_FRETS:
                cost -= 2.5
                if p.fret in _PRIMARY_HARMONIC_FRETS:
                    cost -= 0.35

    # Biomechanical fret span cost (saturates beyond impossible >6-fret spans so
    # an unplayable wide interval never drags bass notes onto 6th-string high frets)
    if len(fretted) >= 2:
        span = max(fretted) - min(fretted)
        if span <= 3:
            cost += 0.25 * span
        elif span == 4:
            cost += weights["stretch"] * 1.15
        elif span <= 6:
            cost += weights["stretch"] * (2.6 + 2.0 * (span - 4))
        else:
            cost += weights["stretch"] * (6.6 + 0.35 * min(span - 6, 10))

    # Natural pitch-to-string ordering (lower pitch on thicker/higher-numbered strings)
    if len(combo) >= 2:
        ordered_by_pitch = sorted(combo, key=lambda x: x.pitch_midi)
        for a, b in zip(ordered_by_pitch[:-1], ordered_by_pitch[1:]):
            if a.string_number < b.string_number:
                # Higher pitch on thicker string than lower pitch -> awkward crossing
                cost += 1.2

    # Universal guitar idiom voicing bonuses (power chords, octaves, double-stops)
    cost += _idiom_voicing_bonus(combo, setup)

    # On electric guitar, strumming 3+ notes with an unplayed interior string gap is awkward
    # unless matched by an explicit open chord shape below.
    if not setup.is_acoustic and len(combo) >= 3:
        strs = sorted(p.string_number for p in combo)
        interior_gaps = (strs[-1] - strs[0] + 1) - len(strs)
        if interior_gaps > 0:
            cost += 0.45 * interior_gaps

    # Open chord-shape alignment bonus
    if chord_shapes:
        best_match = 0.0
        for shape in chord_shapes:
            hits = sum(1 for p in combo if shape.get(p.string_number) == p.fret)
            ratio = hits / max(1, len(combo))
            if ratio > best_match:
                best_match = ratio
        cost -= weights["chord_match"] * best_match * (1.25 if setup.is_acoustic else 1.0)

    return cost


def _enumerate_beat_states(
    beat: ScoreBeat,
    setup: InstrumentSetup,
    weights: dict[str, float],
    chord_shapes: list[dict[int, int]],
    locked_notes: dict[str, tuple[int, int]],
    note_timbre: dict[str, float] | None = None,
) -> list[tuple[_Placement, ...]]:
    notes = list(beat.notes)
    if not notes:
        return []

    max_span = int(weights["max_span"])

    def _search(
        cand_lists: list[list[_Placement]],
        limit_span: int,
    ) -> list[tuple[_Placement, ...]]:
        results: list[tuple[_Placement, ...]] = []
        used_strings: set[int] = set()
        chosen: list[_Placement] = []

        def backtrack(idx: int) -> None:
            if len(results) >= 128:
                return
            if idx == len(cand_lists):
                fretted = [p.fret for p in chosen if p.fret > 0 and not p.locked]
                if len(fretted) >= 2 and (max(fretted) - min(fretted)) > limit_span:
                    return
                results.append(tuple(chosen))
                return

            for cand in cand_lists[idx]:
                if cand.string_number in used_strings:
                    continue
                # Early span pruning for unlocked notes
                if not cand.locked and cand.fret > 0:
                    existing_frets = [p.fret for p in chosen if p.fret > 0 and not p.locked]
                    if existing_frets:
                        lo = min(min(existing_frets), cand.fret)
                        hi = max(max(existing_frets), cand.fret)
                        if hi - lo > limit_span:
                            continue
                chosen.append(cand)
                used_strings.add(cand.string_number)
                backtrack(idx + 1)
                chosen.pop()
                used_strings.discard(cand.string_number)

        backtrack(0)
        return results

    def _find_combos(subset: list[TabNote]) -> list[tuple[_Placement, ...]]:
        per_note_cands = []
        for n in subset:
            tb = note_timbre.get(n.note_id) if note_timbre else None
            cands = _candidates_for_note(n, setup, locked_notes.get(n.note_id), timbre_brightness=tb)

            def _cand_sort_key(p: _Placement) -> tuple[float, int, int]:
                base = -1.0 if p.fret == 0 else _fret_cost(p.string_number, p.fret, setup, weights)
                if "bend" in p.articulations and p.fret == 0:
                    base += 8.0
                if "harmonic" in p.articulations and p.fret in _NATURAL_HARMONIC_FRETS:
                    base -= 3.0
                return (base, p.fret, p.string_number)

            cands.sort(key=_cand_sort_key)
            per_note_cands.append(cands)

        wound_limit = 9 if setup.is_acoustic else 12
        collected: list[tuple[_Placement, ...]] = []
        seen: set[tuple[tuple[int, int], ...]] = set()
        for span_lim in (max_span, max_span + 2, MAX_FRET):
            found = _search(per_note_cands, span_lim)
            for combo in found:
                key = tuple((p.string_number, p.fret) for p in combo)
                if key not in seen:
                    seen.add(key)
                    collected.append(combo)
            # Stop widening as soon as we have at least one clean voicing without >wound_limit on wound strings
            if any(
                all(p.locked or p.string_number <= 3 or p.fret <= wound_limit for p in c)
                for c in collected
            ):
                break
        return collected

    combos = _find_combos(notes)

    # Physical 6-string guitar invariant: if two notes physically collide on the same sole string
    # (e.g. a noisy ghost note < A2 colliding with the true low-E bass note), drop the lowest-confidence
    # unlocked colliding note until a collision-free voicing exists.
    working = list(notes)
    while not combos and len(working) > 1:
        unlocked_indices = [i for i, n in enumerate(working) if not n.user_locked and n.note_id not in locked_notes]
        if not unlocked_indices:
            drop_idx = min(range(len(working)), key=lambda i: (working[i].confidence, i))
        else:
            # Prefer dropping lowest-confidence unlocked note with the fewest string choices
            drop_idx = min(
                unlocked_indices,
                key=lambda i: (
                    working[i].confidence,
                    len(_candidates_for_note(working[i], setup, None)),
                ),
            )
        working.pop(drop_idx)
        combos = _find_combos(working)

    combos.sort(key=lambda c: _local_combo_cost(c, setup, weights, chord_shapes))
    return combos[:BEAM_WIDTH]


def _hand_position(combo: tuple[_Placement, ...]) -> float | None:
    frets = [p.fret for p in combo if p.fret > 0]
    if not frets:
        return None
    return float(min(frets))


def _shift_cost_units(delta: float) -> float:
    """Concave hand-shift distance: smooth within a neck position, resistant to single-note outliers."""
    if delta <= 4.0:
        return delta
    if delta <= 8.0:
        return 4.0 + 0.65 * (delta - 4.0)
    return 6.6 + 0.25 * (delta - 8.0)


def _is_double_stop_or_octave(combo: tuple[_Placement, ...]) -> bool:
    if len(combo) != 2:
        return False
    a, b = sorted(combo, key=lambda p: p.pitch_midi)
    iv = b.pitch_midi - a.pitch_midi
    str_gap = a.string_number - b.string_number
    fret_delta = b.fret - a.fret
    if iv == 12 and str_gap == 2 and 0 <= fret_delta <= 3:
        return True
    if str_gap == 1 and iv in (3, 4, 5, 8, 9) and abs(fret_delta) <= 2:
        return True
    if str_gap == 2 and iv in (8, 9) and a.string_number <= 4 and abs(fret_delta) <= 2:
        return True
    return False


def _transition_cost(
    prev: tuple[_Placement, ...],
    curr: tuple[_Placement, ...],
    weights: dict[str, float],
    prev_anchor: float | None = None,
    gap_ticks: int = 0,
) -> float:
    prev_pos = _hand_position(prev)
    curr_pos = _hand_position(curr)
    eff_prev_pos = prev_anchor if prev_anchor is not None else prev_pos
    curr_fretted = [p.fret for p in curr if p.fret > 0]

    if gap_ticks >= 1920:
        gap_scale = 0.35
    elif gap_ticks >= 960:
        gap_scale = 0.55
    else:
        gap_scale = 1.0

    if curr_pos is None:
        move = 0.15 if eff_prev_pos is not None and eff_prev_pos > 5.0 else 0.0
    elif eff_prev_pos is None:
        move = 0.15 if curr_pos <= 5.0 else 0.15 + 0.45 * _shift_cost_units(curr_pos - 5.0)
    else:
        # 4-fret hand-box model (1 finger per fret: [box_lo, box_lo + 3]):
        # Single-note melodies staying inside the current 4-fret box need zero wrist shift,
        # whereas multi-note chords shift the index-finger base directly.
        if len(curr) == 1 and len(curr_fretted) == 1:
            box_lo = eff_prev_pos
            box_hi = eff_prev_pos + 3.0
            if box_lo <= curr_pos <= box_hi:
                finger_delta = abs(curr_pos - prev_pos) if prev_pos is not None else 0.0
                move = 0.18 * finger_delta
            elif curr_pos < box_lo:
                move = _shift_cost_units(box_lo - curr_pos)
            else:
                move = _shift_cost_units(curr_pos - box_hi)
        else:
            delta = abs(curr_pos - eff_prev_pos)
            move = _shift_cost_units(delta)

        if prev_pos is None:
            move *= 0.60
            if curr_pos > 5.0 and eff_prev_pos <= 5.0:
                move += 0.25 * min(curr_pos - 5.0, 10.0)

    prev_str = float(np.mean([p.string_number for p in prev])) if prev else 3.0
    curr_str = float(np.mean([p.string_number for p in curr])) if curr else 3.0
    cost = weights["move"] * gap_scale * move + weights["string_cross"] * abs(curr_str - prev_str)

    # Phrase continuity for consecutive double-stops or octave runs on the exact same string pair
    if (
        gap_ticks <= 1920
        and _is_double_stop_or_octave(prev)
        and _is_double_stop_or_octave(curr)
        and {p.string_number for p in prev} == {p.string_number for p in curr}
    ):
        cost -= 1.35

    # Strong continuity for tied notes, legato/articulations, and repeated pitches across consecutive beats
    prev_by_pitch = {p.pitch_midi: p for p in prev}
    for p in curr:
        match = prev_by_pitch.get(p.pitch_midi)
        if p.tied_from_prev:
            if match is not None:
                if match.string_number == p.string_number and match.fret == p.fret:
                    cost -= 8.0
                else:
                    cost += 12.0
        elif p.legato:
            same_str_prev = [pn for pn in prev if pn.string_number == p.string_number]
            if "hammer_on" in p.articulations:
                if any(p.fret > pn.fret for pn in same_str_prev):
                    cost -= 5.0
                else:
                    cost += 6.5
            if "pull_off" in p.articulations:
                if any(p.fret < pn.fret for pn in same_str_prev):
                    cost -= 5.0
                else:
                    cost += 6.5
            if "tap" in p.articulations:
                if any(p.fret >= pn.fret + 4 for pn in same_str_prev):
                    cost -= 5.0
                elif any(p.fret > pn.fret for pn in same_str_prev):
                    cost -= 1.0
                else:
                    cost += 6.5
            if "slide" in p.articulations:
                if any(p.fret != pn.fret for pn in same_str_prev):
                    cost -= 4.5
                else:
                    cost += 5.0
        elif match is not None and gap_ticks <= 960:
            if match.string_number == p.string_number and match.fret == p.fret:
                cost -= 0.35

    return cost


def solve_fingering(
    score: GuitarScore,
    setup: InstrumentSetup | None = None,
    locked_notes: dict[str, tuple[int, int]] | None = None,
    note_timbre: dict[str, float] | None = None,
) -> GuitarScore:
    """Stage 6: Viterbi biomechanical guitar fretboard solver preserving 100% of user_locked notes."""
    out = score.model_copy(deep=True)
    active_setup = setup.model_copy(deep=True) if setup is not None else out.setup.model_copy(deep=True)
    out.setup = active_setup
    locks = dict(locked_notes or {})
    weights = _MODE_WEIGHTS.get(active_setup.fingering_mode, _MODE_WEIGHTS[FingeringMode.STANDARD])

    # Collect non-rest beats paired with their active ChordSymbol
    beat_entries: list[tuple[ScoreBeat, ChordSymbol | None]] = []
    last_chord: ChordSymbol | None = None
    for measure in out.measures:
        m_chords = sorted(measure.chords, key=lambda c: c.tick)
        for beat in measure.beats:
            for ch in m_chords:
                if ch.tick <= beat.start_tick:
                    last_chord = ch
            if not beat.is_rest and beat.notes:
                beat_entries.append((beat, last_chord))

    if not beat_entries:
        return out

    # Enumerate candidate voicings & local costs per beat
    all_states: list[list[tuple[_Placement, ...]]] = []
    all_local: list[list[float]] = []
    for beat, chord in beat_entries:
        shapes = _active_chord_shapes(chord, active_setup)
        states = _enumerate_beat_states(beat, active_setup, weights, shapes, locks, note_timbre=note_timbre)
        local_costs = [_local_combo_cost(st, active_setup, weights, shapes) for st in states]
        all_states.append(states)
        all_local.append(local_costs)

    # Viterbi dynamic programming forward pass with carried 4-fret hand-box anchor (index-finger base)
    n_steps = len(all_states)
    dp: list[list[float]] = [list(all_local[0])]
    back: list[list[int]] = [[-1] * len(all_states[0])]
    anchors: list[list[float]] = [
        [pos if (pos := _hand_position(st)) is not None else 1.0 for st in all_states[0]]
    ]

    for t in range(1, n_steps):
        prev_states = all_states[t - 1]
        curr_states = all_states[t]
        prev_dp = dp[t - 1]
        prev_anchors = anchors[t - 1]
        prev_beat = beat_entries[t - 1][0]
        curr_beat = beat_entries[t][0]
        gap_ticks = max(0, curr_beat.start_tick - (prev_beat.start_tick + prev_beat.duration_tick))

        curr_dp: list[float] = []
        curr_back: list[int] = []
        curr_anchors: list[float] = []
        for j, c_st in enumerate(curr_states):
            best_cost = float("inf")
            best_i = 0
            local_c = all_local[t][j]
            for i, p_st in enumerate(prev_states):
                total = (
                    prev_dp[i]
                    + _transition_cost(
                        p_st,
                        c_st,
                        weights,
                        prev_anchor=prev_anchors[i],
                        gap_ticks=gap_ticks,
                    )
                    + local_c
                )
                if total < best_cost:
                    best_cost = total
                    best_i = i
            curr_dp.append(best_cost)
            curr_back.append(best_i)
            c_fretted = [p.fret for p in c_st if p.fret > 0]
            if not c_fretted:
                # Open-string beat preserves carried hand box on a single open pull-off,
                # while consecutive open strings (open-string arpeggio) or rests settle cleanly
                # back into first/open position (box base 1.0 -> frets 1..4).
                prev_was_open = _hand_position(prev_states[best_i]) is None
                if prev_was_open:
                    decay = 0.20
                elif gap_ticks >= 960:
                    decay = 0.40
                else:
                    decay = 0.72
                curr_anchors.append(decay * prev_anchors[best_i] + (1.0 - decay) * 1.0)
            elif len(c_st) == 1 and len(c_fretted) == 1:
                c_fret = float(c_fretted[0])
                p_box = prev_anchors[best_i]
                if p_box <= c_fret <= p_box + 3.0:
                    curr_anchors.append(p_box)
                elif c_fret < p_box:
                    curr_anchors.append(c_fret)
                else:
                    curr_anchors.append(max(1.0, c_fret - 3.0))
            else:
                curr_anchors.append(float(min(c_fretted)))
        dp.append(curr_dp)
        back.append(curr_back)
        anchors.append(curr_anchors)

    # Backtrack optimal path
    best_path: list[tuple[_Placement, ...]] = [()] * n_steps
    idx = int(np.argmin(dp[-1]))
    for t in range(n_steps - 1, -1, -1):
        best_path[t] = all_states[t][idx]
        idx = back[t][idx]

    # Apply chosen placements to score notes (dropping any pruned physically-colliding duplicates)
    for (beat, _), combo in zip(beat_entries, best_path):
        by_id = {p.note_id: p for p in combo}
        surviving: list[TabNote] = []
        for note in beat.notes:
            p = by_id.get(note.note_id)
            if p is None:
                continue
            note.string_number = p.string_number
            note.fret = p.fret
            note.user_locked = p.locked
            surviving.append(note)
        beat.notes = surviving

    # Post-Viterbi physical consistency cleansing pass: strip impossible cross-string or
    # wrong-direction hammer_on / pull_off / tap tags on unlocked notes.
    for t, (beat, _) in enumerate(beat_entries):
        prev_notes = beat_entries[t - 1][0].notes if t > 0 else []
        for note in beat.notes:
            if note.user_locked or not note.articulations:
                continue
            same_str_prev = [pn for pn in prev_notes if pn.string_number == note.string_number]
            cleaned: list[ArticulationKind] = []
            for art in note.articulations:
                if art == ArticulationKind.HAMMER_ON:
                    if t > 0 and any(note.fret > pn.fret for pn in same_str_prev):
                        cleaned.append(art)
                elif art == ArticulationKind.PULL_OFF:
                    if t > 0 and any(note.fret < pn.fret for pn in same_str_prev):
                        cleaned.append(art)
                elif art == ArticulationKind.TAP:
                    if t > 0 and any(note.fret >= pn.fret + 4 for pn in same_str_prev):
                        cleaned.append(art)
                else:
                    cleaned.append(art)
            note.articulations = cleaned

    return out


def shift_note_string(
    score: GuitarScore,
    note_id: str,
    target_string: int | None = None,
    delta_string: int | None = None,
) -> tuple[GuitarScore, TabNote]:
    """Shift a single note to another string preserving exact `pitch_midi` and setting `user_locked=True`."""
    out = score.model_copy(deep=True)
    setup = out.setup

    for measure in out.measures:
        for beat in measure.beats:
            for note in beat.notes:
                if note.note_id != note_id:
                    continue
                occupied = {n.string_number for n in beat.notes if n.note_id != note_id}

                if target_string is not None:
                    if not (1 <= target_string <= 6):
                        raise ValueError(f"target_string must be 1..6, got {target_string}")
                    if target_string in occupied:
                        raise ValueError(f"String {target_string} is already used by another note in this beat.")
                    new_fret = fret_for_pitch(
                        setup.open_strings_midi,
                        target_string,
                        note.pitch_midi,
                        setup.capo_fret,
                        max_fret=MAX_FRET,
                    )
                    if new_fret is None:
                        raise ValueError(
                            f"MIDI pitch {note.pitch_midi} is not playable on string {target_string} "
                            f"with {setup.tuning_name} (capo {setup.capo_fret})."
                        )
                    note.string_number = target_string
                    note.fret = new_fret
                    note.user_locked = True
                    return out, note

                step = int(delta_string) if delta_string else 1
                direction = 1 if step > 0 else -1
                cand_s = note.string_number + direction
                while 1 <= cand_s <= 6:
                    if cand_s not in occupied:
                        new_fret = fret_for_pitch(
                            setup.open_strings_midi,
                            cand_s,
                            note.pitch_midi,
                            setup.capo_fret,
                            max_fret=MAX_FRET,
                        )
                        if new_fret is not None:
                            note.string_number = cand_s
                            note.fret = new_fret
                            note.user_locked = True
                            return out, note
                    cand_s += direction

                raise ValueError(
                    f"No valid string available in direction {direction:+d} for MIDI pitch {note.pitch_midi}."
                )

    raise ValueError(f"Note '{note_id}' not found in score.")


def get_effective_open_strings(setup: InstrumentSetup) -> list[int]:
    """Convenience helper returning sounding open-string MIDI pitches with capo applied."""
    return [effective_open_midi(setup.open_strings_midi, s, setup.capo_fret) for s in range(1, 7)]
