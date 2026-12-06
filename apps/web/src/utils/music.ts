import type { InstrumentKind, InstrumentProfile, TimelineSync } from '../types/domain';

export type DurationKind = 'whole' | 'half' | 'quarter' | 'eighth' | 'sixteenth' | 'thirtySecond';

export type StringCount = 4 | 5 | 6 | 7 | 8;

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;

const LETTER_PITCH: Record<string, number> = {
  C: 0,
  D: 2,
  E: 4,
  F: 5,
  G: 7,
  A: 9,
  B: 11,
};

export interface StringFretPosition {
  stringIndex: number;
  fret: number;
  relativeFret: number;
}

export type StringShiftDirection = 'up' | 'down';

export interface TuningPreset {
  id: string;
  label: string;
  instrumentKind: InstrumentKind;
  tuningPitches: number[];
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function midiToNoteName(midi: number): string {
  const rounded = Math.round(midi);
  const pitchClass = ((rounded % 12) + 12) % 12;
  const octave = Math.floor(rounded / 12) - 1;
  return `${NOTE_NAMES[pitchClass]}${octave}`;
}

export function noteNameToMidi(input: string): number | null {
  const match = /^([A-Ga-g])([#b]?)(-?\d+)$/.exec(input.trim());
  if (!match) {
    return null;
  }
  const letter = match[1]?.toUpperCase() ?? '';
  const accidental = match[2] ?? '';
  const octave = Number(match[3]);
  const base = LETTER_PITCH[letter];
  if (base === undefined || !Number.isFinite(octave)) {
    return null;
  }
  let pitchClass = base;
  if (accidental === '#') {
    pitchClass += 1;
  } else if (accidental === 'b') {
    pitchClass -= 1;
  }
  pitchClass = ((pitchClass % 12) + 12) % 12;
  return (octave + 1) * 12 + pitchClass;
}

export function midiToFrequency(midi: number): number {
  return 440 * 2 ** ((midi - 69) / 12);
}

export function normalizeStringCount(count: number): StringCount {
  if (count <= 4) {
    return 4;
  }
  if (count === 5) {
    return 5;
  }
  if (count === 6) {
    return 6;
  }
  if (count === 7) {
    return 7;
  }
  return 8;
}

export function defaultTuning(kind: InstrumentKind, stringCount: number): number[] {
  const count = normalizeStringCount(stringCount);
  if (kind === 'Bass') {
    switch (count) {
      case 4:
        return [28, 33, 38, 43];
      case 5:
        return [23, 28, 33, 38, 43];
      case 6:
        return [23, 28, 33, 38, 43, 48];
      case 7:
        return [23, 28, 33, 38, 43, 48, 53];
      case 8:
        return [18, 23, 28, 33, 38, 43, 48, 53];
      default: {
        const _exhaustive: never = count;
        return _exhaustive;
      }
    }
  }
  switch (count) {
    case 4:
      return [50, 55, 59, 64];
    case 5:
      return [45, 50, 55, 59, 64];
    case 6:
      return [40, 45, 50, 55, 59, 64];
    case 7:
      return [35, 40, 45, 50, 55, 59, 64];
    case 8:
      return [30, 35, 40, 45, 50, 55, 59, 64];
    default: {
      const _exhaustive: never = count;
      return _exhaustive;
    }
  }
}

export function defaultFretCount(kind: InstrumentKind): number {
  switch (kind) {
    case 'Guitar':
      return 22;
    case 'Bass':
      return 20;
    default: {
      const _exhaustive: never = kind;
      return _exhaustive;
    }
  }
}

export const TUNING_PRESETS: readonly TuningPreset[] = [
  { id: 'guitar-standard', label: 'レギュラー', instrumentKind: 'Guitar', tuningPitches: [40, 45, 50, 55, 59, 64] },
  { id: 'guitar-half', label: '半音下げ', instrumentKind: 'Guitar', tuningPitches: [39, 44, 49, 54, 58, 63] },
  { id: 'guitar-drop-d', label: 'Drop D', instrumentKind: 'Guitar', tuningPitches: [38, 45, 50, 55, 59, 64] },
  { id: 'guitar-open-g', label: 'Open G', instrumentKind: 'Guitar', tuningPitches: [38, 43, 50, 55, 59, 62] },
  { id: 'guitar-dadgad', label: 'DADGAD', instrumentKind: 'Guitar', tuningPitches: [38, 45, 50, 55, 57, 62] },
  { id: 'bass-standard', label: 'ベースレギュラー', instrumentKind: 'Bass', tuningPitches: [28, 33, 38, 43] },
  { id: 'bass-drop-d', label: 'ベース Drop D', instrumentKind: 'Bass', tuningPitches: [26, 33, 38, 43] },
  { id: 'bass-5', label: '5弦ベース', instrumentKind: 'Bass', tuningPitches: [23, 28, 33, 38, 43] },
];

export function tuningLabel(pitches: readonly number[]): string {
  const match = TUNING_PRESETS.find(
    (preset) =>
      preset.tuningPitches.length === pitches.length &&
      preset.tuningPitches.every((pitch, index) => pitch === pitches[index]),
  );
  if (match) {
    return match.label;
  }
  return pitches.map((pitch) => midiToNoteName(pitch)).join(' ');
}

export function createInstrumentProfile(
  kind: InstrumentKind,
  stringCount: number,
  overrides: Partial<InstrumentProfile> = {},
): InstrumentProfile {
  const count = normalizeStringCount(overrides.stringCount ?? stringCount);
  return {
    instrumentKind: kind,
    stringCount: count,
    fretCount: overrides.fretCount ?? defaultFretCount(kind),
    tuningPitches: overrides.tuningPitches ?? defaultTuning(kind, count),
    capoFret: overrides.capoFret ?? 0,
    preferredPositionRange: overrides.preferredPositionRange ?? (kind === 'Bass' ? [0, 7] : [0, 12]),
    openStringPreference: overrides.openStringPreference ?? (kind === 'Bass' ? 0.55 : 0.35),
  };
}

export function openPitch(profile: InstrumentProfile, stringIndex: number): number | null {
  const index = profile.tuningPitches.length - stringIndex;
  if (index < 0 || index >= profile.tuningPitches.length) {
    return null;
  }
  return profile.tuningPitches[index] ?? null;
}

export function stringLabel(profile: InstrumentProfile, stringIndex: number): string {
  const pitch = openPitch(profile, stringIndex);
  if (pitch === null) {
    return String(stringIndex);
  }
  return midiToNoteName(pitch).replace(/-?\d+$/, '');
}

export function relativeFret(fret: number, capoFret: number): number {
  return fret - capoFret;
}

export function absoluteFret(displayedFret: number, capoFret: number): number {
  return displayedFret + capoFret;
}

export function positionsForPitch(pitchMidi: number, profile: InstrumentProfile): StringFretPosition[] {
  const positions: StringFretPosition[] = [];
  const pitch = Math.round(pitchMidi);
  for (let stringIndex = 1; stringIndex <= profile.stringCount; stringIndex += 1) {
    const open = openPitch(profile, stringIndex);
    if (open === null) {
      continue;
    }
    const fret = pitch - open;
    if (fret < profile.capoFret || fret > profile.fretCount) {
      continue;
    }
    positions.push({
      stringIndex,
      fret,
      relativeFret: relativeFret(fret, profile.capoFret),
    });
  }
  return positions;
}

export function pitchAtFret(
  profile: InstrumentProfile,
  stringIndex: number,
  fret: number,
): number | null {
  const open = openPitch(profile, stringIndex);
  if (open === null) {
    return null;
  }
  if (fret < 0 || fret > profile.fretCount) {
    return null;
  }
  if (profile.capoFret > 0 && fret < profile.capoFret) {
    return null;
  }
  return open + fret;
}

export function shiftStringPosition(
  pitchMidi: number,
  stringIndex: number,
  direction: StringShiftDirection,
  profile: InstrumentProfile,
): StringFretPosition | null {
  const nextIndex = direction === 'up' ? stringIndex - 1 : stringIndex + 1;
  if (nextIndex < 1 || nextIndex > profile.stringCount) {
    return null;
  }
  return positionsForPitch(pitchMidi, profile).find((position) => position.stringIndex === nextIndex) ?? null;
}

export function ticksForDuration(
  kind: DurationKind,
  ppq: number,
  options?: { dotted?: boolean; triplet?: boolean },
): number {
  let ticks: number;
  switch (kind) {
    case 'whole':
      ticks = ppq * 4;
      break;
    case 'half':
      ticks = ppq * 2;
      break;
    case 'quarter':
      ticks = ppq;
      break;
    case 'eighth':
      ticks = ppq / 2;
      break;
    case 'sixteenth':
      ticks = ppq / 4;
      break;
    case 'thirtySecond':
      ticks = ppq / 8;
      break;
    default: {
      const _exhaustive: never = kind;
      return _exhaustive;
    }
  }
  if (options?.triplet) {
    ticks = (ticks * 2) / 3;
  }
  if (options?.dotted) {
    ticks *= 1.5;
  }
  return Math.max(1, Math.round(ticks));
}

export function bpmAtMs(sync: TimelineSync, ms: number): number {
  const map = sync.tempoMap;
  if (map.length === 0) {
    return 120;
  }
  let point = map[0];
  if (!point) {
    return 120;
  }
  for (const candidate of map) {
    if (candidate.realTimeMs <= ms) {
      point = candidate;
    }
  }
  return point.bpm > 0 ? point.bpm : 120;
}

export function msToTick(ms: number, sync: TimelineSync): number {
  const map = sync.tempoMap;
  if (map.length === 0) {
    return 0;
  }
  let index = 0;
  while (index < map.length - 1) {
    const next = map[index + 1];
    if (!next || next.realTimeMs > ms) {
      break;
    }
    index += 1;
  }
  const point = map[index];
  if (!point || point.bpm <= 0 || sync.ppq <= 0) {
    return 0;
  }
  const delta = ms - point.realTimeMs;
  return Math.round(point.musicalTick + (delta * point.bpm * sync.ppq) / 60000);
}

export function tickToMs(tick: number, sync: TimelineSync): number {
  const map = sync.tempoMap;
  if (map.length === 0) {
    return 0;
  }
  let index = 0;
  while (index < map.length - 1) {
    const next = map[index + 1];
    if (!next || next.musicalTick > tick) {
      break;
    }
    index += 1;
  }
  const point = map[index];
  if (!point || point.bpm <= 0 || sync.ppq <= 0) {
    return point?.realTimeMs ?? 0;
  }
  const deltaTicks = tick - point.musicalTick;
  return point.realTimeMs + (deltaTicks * 60000) / (point.bpm * sync.ppq);
}

export function signatureAtMeasure(sync: TimelineSync, measureIndex: number): { numerator: number; denominator: number } {
  const map = sync.timeSignatureMap;
  let current = map[0] ?? { measureIndex: 0, numerator: 4, denominator: 4 };
  for (const point of map) {
    if (point.measureIndex <= measureIndex) {
      current = point;
    }
  }
  return { numerator: current.numerator, denominator: current.denominator };
}

export function ticksPerMeasure(sync: TimelineSync, measureIndex: number): number {
  const signature = signatureAtMeasure(sync, measureIndex);
  const quarterTicks = sync.ppq * (4 / signature.denominator);
  return quarterTicks * signature.numerator;
}

export interface MeasureLayout {
  measureIndex: number;
  startTick: number;
  endTick: number;
  startMs: number;
  endMs: number;
  numerator: number;
  denominator: number;
}

export function layoutMeasures(sync: TimelineSync, durationMs: number): MeasureLayout[] {
  const measures: MeasureLayout[] = [];
  let tick = 0;
  let measureIndex = 0;
  const safeDuration = Math.max(durationMs, 1);
  const limit = 512;
  while (measureIndex < limit) {
    const signature = signatureAtMeasure(sync, measureIndex);
    const length = Math.max(1, ticksPerMeasure(sync, measureIndex));
    const startMs = tickToMs(tick, sync);
    const endTick = tick + length;
    const endMs = tickToMs(endTick, sync);
    measures.push({
      measureIndex,
      startTick: tick,
      endTick,
      startMs,
      endMs,
      numerator: signature.numerator,
      denominator: signature.denominator,
    });
    tick = endTick;
    measureIndex += 1;
    if (endMs >= safeDuration && measureIndex > 0) {
      break;
    }
  }
  return measures;
}

export function measureBeatAtMs(ms: number, sync: TimelineSync): { measure: number; beat: number } {
  const tick = msToTick(ms, sync);
  const measures = layoutMeasures(sync, Math.max(ms, tickToMs(tick, sync)) + 1);
  const found = [...measures].reverse().find((measure) => tick >= measure.startTick) ?? measures[0];
  if (!found) {
    return { measure: 1, beat: 1 };
  }
  const beatTicks = sync.ppq * (4 / found.denominator);
  const beat = Math.floor((tick - found.startTick) / Math.max(1, beatTicks)) + 1;
  return { measure: found.measureIndex + 1, beat: Math.max(1, beat) };
}

export function formatClock(ms: number): string {
  const safe = Math.max(0, ms);
  const totalSeconds = Math.floor(safe / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  const tenths = Math.floor((safe % 1000) / 100);
  return `${minutes}:${seconds.toString().padStart(2, '0')}.${tenths}`;
}

export function formatMeasureBeat(ms: number, sync: TimelineSync): string {
  const position = measureBeatAtMs(ms, sync);
  return `${position.measure}:${position.beat}`;
}

interface ChordTemplate {
  suffix: string;
  intervals: number[];
}

const CHORD_TEMPLATES: readonly ChordTemplate[] = [
  { suffix: 'maj7', intervals: [0, 4, 7, 11] },
  { suffix: 'm7', intervals: [0, 3, 7, 10] },
  { suffix: '7', intervals: [0, 4, 7, 10] },
  { suffix: 'dim', intervals: [0, 3, 6] },
  { suffix: 'aug', intervals: [0, 4, 8] },
  { suffix: 'm', intervals: [0, 3, 7] },
  { suffix: '', intervals: [0, 4, 7] },
  { suffix: 'sus4', intervals: [0, 5, 7] },
  { suffix: 'sus2', intervals: [0, 2, 7] },
  { suffix: '5', intervals: [0, 7] },
];

function pitchClassSet(pitches: readonly number[]): number[] {
  return [...new Set(pitches.map((pitch) => ((Math.round(pitch) % 12) + 12) % 12))];
}

function templateScore(root: number, template: readonly number[], pitchClasses: readonly number[]): number | null {
  const needed = template.map((interval) => (root + interval) % 12);
  if (!needed.every((note) => pitchClasses.includes(note))) {
    return null;
  }
  const extras = pitchClasses.filter((note) => !needed.includes(note)).length;
  return template.length * 10 - extras * 4;
}

export function chordSymbolFromPitches(pitches: readonly number[]): string {
  const unique = [...new Set(pitches.map((pitch) => Math.round(pitch)))].sort((a, b) => a - b);
  if (unique.length === 0) {
    return 'N.C.';
  }
  const pitchClasses = pitchClassSet(unique);
  if (pitchClasses.length === 1) {
    const only = pitchClasses[0] ?? 0;
    return NOTE_NAMES[only] ?? 'N.C.';
  }
  const bassClass = ((unique[0] ?? 0) % 12 + 12) % 12;
  let best: { root: number; suffix: string; score: number } | null = null;
  const roots = [bassClass, ...pitchClasses.filter((pitchClass) => pitchClass !== bassClass)];
  for (const root of roots) {
    for (const template of CHORD_TEMPLATES) {
      const score = templateScore(root, template.intervals, pitchClasses);
      if (score === null) {
        continue;
      }
      const rootedBonus = root === bassClass ? 3 : 0;
      const total = score + rootedBonus;
      if (!best || total > best.score) {
        best = { root, suffix: template.suffix, score: total };
      }
    }
  }
  if (!best) {
    return midiToNoteName(unique[0] ?? 0).replace(/-?\d+$/, '');
  }
  return `${NOTE_NAMES[best.root]}${best.suffix}`;
}

export function resolveDisplayPosition(
  pitchMidi: number | null,
  assignment: { stringIndex: number; fret: number } | undefined,
  profile: InstrumentProfile,
  transposeSemitones: number,
): StringFretPosition | null {
  if (transposeSemitones === 0) {
    if (!assignment) {
      if (pitchMidi === null) {
        return null;
      }
      return positionsForPitch(pitchMidi, profile)[0] ?? null;
    }
    return {
      stringIndex: assignment.stringIndex,
      fret: assignment.fret,
      relativeFret: relativeFret(assignment.fret, profile.capoFret),
    };
  }
  if (pitchMidi === null) {
    return assignment
      ? {
          stringIndex: assignment.stringIndex,
          fret: assignment.fret,
          relativeFret: relativeFret(assignment.fret, profile.capoFret),
        }
      : null;
  }
  const shifted = pitchMidi + transposeSemitones;
  if (assignment) {
    const sameString = pitchAtFret(profile, assignment.stringIndex, assignment.fret + transposeSemitones);
    if (sameString === shifted) {
      const fret = assignment.fret + transposeSemitones;
      return { stringIndex: assignment.stringIndex, fret, relativeFret: relativeFret(fret, profile.capoFret) };
    }
  }
  const match =
    (assignment && positionsForPitch(shifted, profile).find((position) => position.stringIndex === assignment.stringIndex)) ??
    positionsForPitch(shifted, profile)[0];
  return match ?? null;
}

export function isGuitarRole(role: string): boolean {
  return role === 'Guitar' || role === 'GuitarLead' || role === 'GuitarRhythm';
}

export function clampPlaybackRate(rate: number): number {
  return clamp(Math.round(rate * 100) / 100, 0.25, 1.5);
}

export function clampTranspose(semitones: number): number {
  return clamp(Math.round(semitones), -12, 12);
}
