import type { InstrumentSetup, TabNote } from '../types/api';

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;

export function midiToNoteName(midi: number): string {
  const clamped = Math.max(0, Math.min(127, Math.round(midi)));
  const pc = clamped % 12;
  const octave = Math.floor(clamped / 12) - 1;
  return `${NOTE_NAMES[pc]}${octave}`;
}

export function midiToAlphaTexPitch(midi: number): string {
  const clamped = Math.max(0, Math.min(127, Math.round(midi)));
  const pc = clamped % 12;
  const octave = Math.floor(clamped / 12) - 1;
  return `${NOTE_NAMES[pc]}${octave}`;
}

export interface StringShiftCandidate {
  string_number: number; // 1..6
  fret: number; // 0..24 relative to capo
  isCurrent: boolean;
  label: string;
}

/**
 * Computes all valid fret/string positions on the guitar neck that produce the
 * exact same sounding MIDI pitch under the current tuning + capo setup.
 */
export function getSamePitchPositions(
  note: Pick<TabNote, 'pitch_midi' | 'string_number'>,
  setup: Pick<InstrumentSetup, 'open_strings_midi' | 'capo_fret'>,
  maxFret = 24
): StringShiftCandidate[] {
  const candidates: StringShiftCandidate[] = [];
  const capo = setup.capo_fret ?? 0;

  for (let idx = 0; idx < setup.open_strings_midi.length; idx += 1) {
    const stringNumber = idx + 1;
    const openPitch = setup.open_strings_midi[idx] + capo;
    const fret = note.pitch_midi - openPitch;
    if (fret >= 0 && fret <= maxFret) {
      candidates.push({
        string_number: stringNumber,
        fret,
        isCurrent: stringNumber === note.string_number,
        label: `${stringNumber}弦 ${fret}f`,
      });
    }
  }

  return candidates;
}

/**
 * Given a string_number (1..6) and fret relative to capo, computes sounding MIDI pitch.
 */
export function computePitchMidi(
  stringNumber: number,
  fret: number,
  setup: Pick<InstrumentSetup, 'open_strings_midi' | 'capo_fret'>
): number {
  const idx = Math.max(0, Math.min(setup.open_strings_midi.length - 1, stringNumber - 1));
  const openMidi = setup.open_strings_midi[idx] ?? 64;
  return openMidi + (setup.capo_fret ?? 0) + fret;
}
