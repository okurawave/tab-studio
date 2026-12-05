import { ARTICULATIONS, type Articulation } from '../types/domain';

export interface CandidateMusicalPayload {
  pitchMidi?: number;
  stringIndex?: number;
  fret?: number;
  capoFret?: number;
  bpm?: number;
  tempoMultiplier?: number;
  tuningPitches?: number[];
  articulations?: Articulation[];
}

function isArticulation(value: string): value is Articulation {
  return (ARTICULATIONS as readonly string[]).includes(value);
}

export function readCandidatePayload(payload: Record<string, unknown>): CandidateMusicalPayload {
  const result: CandidateMusicalPayload = {};
  if (typeof payload.pitchMidi === 'number') {
    result.pitchMidi = payload.pitchMidi;
  }
  if (typeof payload.stringIndex === 'number') {
    result.stringIndex = payload.stringIndex;
  }
  if (typeof payload.fret === 'number') {
    result.fret = payload.fret;
  }
  if (typeof payload.capoFret === 'number') {
    result.capoFret = payload.capoFret;
  }
  if (typeof payload.bpm === 'number') {
    result.bpm = payload.bpm;
  }
  if (typeof payload.tempoMultiplier === 'number') {
    result.tempoMultiplier = payload.tempoMultiplier;
  }
  if (Array.isArray(payload.tuningPitches) && payload.tuningPitches.every((pitch) => typeof pitch === 'number')) {
    result.tuningPitches = payload.tuningPitches;
  }
  if (Array.isArray(payload.articulations)) {
    const articulations = payload.articulations.filter(
      (item): item is Articulation => typeof item === 'string' && isArticulation(item),
    );
    if (articulations.length > 0) {
      result.articulations = articulations;
    }
  }
  return result;
}
