from __future__ import annotations

from collections.abc import Sequence

from app.domain.models import FingeringMode, InstrumentSetup

MAX_FRET = 24
NUM_STRINGS = 6

# Index 0 = string 1 (highest pitch, high E4=64), index 5 = string 6 (lowest pitch, low E2=40)
STANDARD_TUNING_MIDI: list[int] = [64, 59, 55, 50, 45, 40]

TUNING_PRESETS: dict[str, list[int]] = {
    "Standard": [64, 59, 55, 50, 45, 40],
    "Half-Step Down": [63, 58, 54, 49, 44, 39],
    "Drop D": [64, 59, 55, 50, 45, 38],
    "Whole-Step Down": [62, 57, 53, 48, 43, 38],
    "DADGAD": [62, 57, 55, 50, 45, 38],
    "Open G": [62, 59, 55, 50, 43, 38],
    "Open D": [62, 57, 54, 50, 45, 38],
}

NOTE_NAMES_SHARP: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "D#",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "A#",
    "B",
)

# Standard open guitar chord shapes in written (relative-to-capo) pitch classes.
# Each entry maps (root_pc, quality) -> list of dicts {string_number: relative_fret}
# where fret=0 is an open string. Used for capo ranking and chord-shape alignment.
OPEN_CHORD_SHAPES: dict[tuple[int, str], list[dict[int, int]]] = {
    # C major (root_pc=0)
    (0, "Maj"): [{5: 3, 4: 2, 3: 0, 2: 1, 1: 0}],
    (0, "add9"): [{5: 3, 4: 2, 3: 0, 2: 3, 1: 0}, {5: 3, 4: 2, 3: 0, 2: 3, 1: 3}],
    (0, "maj7"): [{5: 3, 4: 2, 3: 0, 2: 0, 1: 0}],
    (0, "7"): [{5: 3, 4: 2, 3: 3, 2: 1, 1: 0}],
    # D (root_pc=2)
    (2, "Maj"): [{4: 0, 3: 2, 2: 3, 1: 2}],
    (2, "m"): [{4: 0, 3: 2, 2: 3, 1: 1}],
    (2, "7"): [{4: 0, 3: 2, 2: 1, 1: 2}],
    (2, "m7"): [{4: 0, 3: 2, 2: 1, 1: 1}],
    (2, "maj7"): [{4: 0, 3: 2, 2: 2, 1: 2}],
    (2, "sus4"): [{4: 0, 3: 2, 2: 3, 1: 3}],
    # E (root_pc=4)
    (4, "Maj"): [{6: 0, 5: 2, 4: 2, 3: 1, 2: 0, 1: 0}],
    (4, "m"): [{6: 0, 5: 2, 4: 2, 3: 0, 2: 0, 1: 0}],
    (4, "7"): [{6: 0, 5: 2, 4: 0, 3: 1, 2: 0, 1: 0}],
    (4, "m7"): [{6: 0, 5: 2, 4: 0, 3: 0, 2: 0, 1: 0}, {6: 0, 5: 2, 4: 2, 3: 0, 2: 3, 1: 0}],
    (4, "5"): [{6: 0, 5: 2, 4: 2}],
    # F (root_pc=5) - partial open / easy shape
    (5, "maj7"): [{4: 3, 3: 2, 2: 1, 1: 0}],
    # G (root_pc=7)
    (7, "Maj"): [{6: 3, 5: 2, 4: 0, 3: 0, 2: 0, 1: 3}, {6: 3, 5: 2, 4: 0, 3: 0, 2: 3, 1: 3}],
    (7, "7"): [{6: 3, 5: 2, 4: 0, 3: 0, 2: 0, 1: 1}],
    (7, "5"): [{6: 3, 5: 5, 4: 5}],
    # A (root_pc=9)
    (9, "Maj"): [{5: 0, 4: 2, 3: 2, 2: 2, 1: 0}],
    (9, "m"): [{5: 0, 4: 2, 3: 2, 2: 1, 1: 0}],
    (9, "7"): [{5: 0, 4: 2, 3: 0, 2: 2, 1: 0}],
    (9, "m7"): [{5: 0, 4: 2, 3: 0, 2: 1, 1: 0}],
    (9, "maj7"): [{5: 0, 4: 2, 3: 1, 2: 2, 1: 0}],
    (9, "sus4"): [{5: 0, 4: 2, 3: 2, 2: 3, 1: 0}],
    (9, "5"): [{5: 0, 4: 2, 3: 2}],
    # B (root_pc=11)
    (11, "7"): [{5: 2, 4: 1, 3: 2, 2: 0, 1: 2}],
}

# Friendly open-key root pitch classes for standard-tuned guitar (C, D, E, G, A)
OPEN_FRIENDLY_MAJOR_PCS: frozenset[int] = frozenset({0, 2, 4, 7, 9})
OPEN_FRIENDLY_MINOR_PCS: frozenset[int] = frozenset({2, 4, 9})


def get_tuning_midi(tuning_name: str) -> list[int]:
    """Return a copy of the 6-string MIDI tuning for a named preset."""
    if tuning_name in TUNING_PRESETS:
        return list(TUNING_PRESETS[tuning_name])
    lowered = tuning_name.strip().lower()
    for name, midi in TUNING_PRESETS.items():
        if name.lower() == lowered:
            return list(midi)
    return list(STANDARD_TUNING_MIDI)


def setup_from_preset(
    tuning_name: str = "Standard",
    capo_fret: int = 0,
    is_acoustic: bool = False,
    fingering_mode: FingeringMode = FingeringMode.STANDARD,
) -> InstrumentSetup:
    """Create an InstrumentSetup from a named tuning preset."""
    return InstrumentSetup(
        tuning_name=tuning_name,
        open_strings_midi=get_tuning_midi(tuning_name),
        capo_fret=capo_fret,
        is_acoustic=is_acoustic,
        fingering_mode=fingering_mode,
    )


def effective_open_midi(
    open_strings_midi: Sequence[int],
    string_number: int,
    capo_fret: int = 0,
) -> int:
    """Sounding MIDI pitch of an open string (string_number 1..6, 1=high E) with capo."""
    if not (1 <= string_number <= len(open_strings_midi)):
        raise ValueError(f"string_number must be 1..{len(open_strings_midi)}, got {string_number}")
    return int(open_strings_midi[string_number - 1]) + int(capo_fret)


def midi_for_position(
    open_strings_midi: Sequence[int],
    string_number: int,
    fret: int,
    capo_fret: int = 0,
) -> int:
    """Sounding MIDI pitch for (string_number, relative fret) with capo."""
    return effective_open_midi(open_strings_midi, string_number, capo_fret) + int(fret)


def fret_for_pitch(
    open_strings_midi: Sequence[int],
    string_number: int,
    pitch_midi: int,
    capo_fret: int = 0,
    max_fret: int = MAX_FRET,
) -> int | None:
    """Return relative fret (0..max_fret) for pitch_midi on string_number, or None if unplayable."""
    fret = int(pitch_midi) - effective_open_midi(open_strings_midi, string_number, capo_fret)
    if 0 <= fret <= max_fret:
        return fret
    return None


def playable_positions(
    pitch_midi: int,
    open_strings_midi: Sequence[int],
    capo_fret: int = 0,
    max_fret: int = MAX_FRET,
) -> list[tuple[int, int]]:
    """Return all valid (string_number, relative_fret) placements for a sounding MIDI pitch."""
    positions: list[tuple[int, int]] = []
    for string_number in range(1, len(open_strings_midi) + 1):
        fret = fret_for_pitch(open_strings_midi, string_number, pitch_midi, capo_fret, max_fret)
        if fret is not None:
            positions.append((string_number, fret))
    return positions


def midi_to_note_name(pitch_midi: int) -> str:
    """Convert a MIDI pitch number to scientific pitch notation (e.g. 64 -> 'E4')."""
    pc = int(pitch_midi) % 12
    octave = (int(pitch_midi) // 12) - 1
    return f"{NOTE_NAMES_SHARP[pc]}{octave}"
