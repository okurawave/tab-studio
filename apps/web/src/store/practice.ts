import type { AudioStem, PracticeState, StemMixState, StemRole } from '../types/domain';

export function defaultStemGain(role: StemRole): number {
  switch (role) {
    case 'FullMix':
      return 0.72;
    case 'Guitar':
    case 'GuitarLead':
    case 'GuitarRhythm':
      return 0.84;
    case 'Bass':
      return 0.8;
    case 'Drums':
      return 0.78;
    case 'Vocals':
      return 0.7;
    case 'Other':
      return 0.6;
    case 'BackingNoGuitar':
      return 0.86;
    default: {
      const _exhaustive: never = role;
      return _exhaustive;
    }
  }
}

export function createPracticeState(stems: readonly AudioStem[], durationMs: number): PracticeState {
  const stemMix: Record<string, StemMixState> = {};
  for (const stem of stems) {
    stemMix[stem.stemId] = { gain: defaultStemGain(stem.role), muted: false, solo: false };
  }
  return {
    loopEnabled: false,
    loopStartMs: 0,
    loopEndMs: Math.min(Math.max(durationMs, 500), 4000),
    playbackRate: 1,
    transposeSemitones: 0,
    metronomeEnabled: false,
    countInBeats: 0,
    tabSynthGain: 0.8,
    tabSynthMuted: false,
    stemMix,
  };
}

export function ensureStemMix(state: PracticeState, stems: readonly AudioStem[]): PracticeState {
  const stemMix = { ...state.stemMix };
  let changed = false;
  for (const stem of stems) {
    if (!stemMix[stem.stemId]) {
      stemMix[stem.stemId] = { gain: defaultStemGain(stem.role), muted: false, solo: false };
      changed = true;
    }
  }
  return changed ? { ...state, stemMix } : state;
}
