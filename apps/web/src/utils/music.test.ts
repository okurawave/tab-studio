import { describe, expect, it } from 'vitest';
import {
  chordSymbolFromPitches,
  createInstrumentProfile,
  midiToNoteName,
  msToTick,
  noteNameToMidi,
  openPitch,
  pitchAtFret,
  positionsForPitch,
  shiftStringPosition,
  tickToMs,
  ticksForDuration,
} from './music';
import type { TimelineSync } from '../types/domain';

const standard = createInstrumentProfile('Guitar', 6);
const dropD = createInstrumentProfile('Guitar', 6, { tuningPitches: [38, 45, 50, 55, 59, 64] });
const capo2 = createInstrumentProfile('Guitar', 6, { capoFret: 2 });

function timeline(bpm = 120): TimelineSync {
  return {
    ppq: 480,
    tempoMap: [{ realTimeMs: 0, musicalTick: 0, bpm }],
    timeSignatureMap: [{ measureIndex: 0, numerator: 4, denominator: 4 }],
    beatMarkers: [],
    sections: [],
    chords: [],
  };
}

describe('music', () => {
  it('converts MIDI note numbers and names', () => {
    expect(midiToNoteName(40)).toBe('E2');
    expect(midiToNoteName(60)).toBe('C4');
    expect(noteNameToMidi('E2')).toBe(40);
    expect(noteNameToMidi('Bb3')).toBe(58);
    expect(noteNameToMidi('F#3')).toBe(54);
    expect(noteNameToMidi('nope')).toBeNull();
  });

  it('maps strings from low to high with string 1 as the highest', () => {
    expect(openPitch(standard, 1)).toBe(64);
    expect(openPitch(standard, 6)).toBe(40);
    expect(pitchAtFret(standard, 6, 0)).toBe(40);
    expect(pitchAtFret(standard, 1, 5)).toBe(69);
  });

  it('finds frets for standard, drop D, and capo tunings', () => {
    expect(positionsForPitch(40, standard)).toContainEqual({ stringIndex: 6, fret: 0, relativeFret: 0 });
    expect(positionsForPitch(38, dropD)).toEqual([{ stringIndex: 6, fret: 0, relativeFret: 0 }]);
    expect(positionsForPitch(40, dropD)).toContainEqual({ stringIndex: 6, fret: 2, relativeFret: 2 });
    expect(positionsForPitch(66, capo2)).toContainEqual({ stringIndex: 1, fret: 2, relativeFret: 0 });
    expect(positionsForPitch(64, capo2).some((position) => position.stringIndex === 1)).toBe(false);
    expect(pitchAtFret(capo2, 1, 0)).toBeNull();
  });

  it('shifts a pitch onto an adjacent string', () => {
    expect(shiftStringPosition(64, 1, 'down', standard)).toEqual({ stringIndex: 2, fret: 5, relativeFret: 5 });
    expect(shiftStringPosition(40, 6, 'down', standard)).toBeNull();
    expect(shiftStringPosition(62, 3, 'up', standard)).toEqual({ stringIndex: 2, fret: 3, relativeFret: 3 });
    expect(shiftStringPosition(62, 3, 'down', standard)).toEqual({ stringIndex: 4, fret: 12, relativeFret: 12 });
  });

  it('names common chords from pitch sets', () => {
    expect(chordSymbolFromPitches([40, 43, 47])).toBe('Em');
    expect(chordSymbolFromPitches([43, 47, 50])).toBe('G');
    expect(chordSymbolFromPitches([40, 47])).toBe('E5');
    expect(chordSymbolFromPitches([])).toBe('N.C.');
  });

  it('round-trips musical time and builds durations', () => {
    const sync = timeline();
    expect(msToTick(500, sync)).toBe(480);
    expect(tickToMs(480, sync)).toBeCloseTo(500, 5);
    expect(msToTick(2000, sync)).toBe(1920);
    expect(ticksForDuration('quarter', 480)).toBe(480);
    expect(ticksForDuration('quarter', 480, { dotted: true })).toBe(720);
    expect(ticksForDuration('eighth', 480, { triplet: true })).toBe(160);
  });
});
