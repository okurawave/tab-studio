import type { PracticeState, Project } from '../types/domain';

const audibleFallback = { gain: 1, muted: false, solo: false };

export function stemIsAudible(stemId: string, practice: PracticeState): boolean {
  const entry = practice.stemMix[stemId] ?? audibleFallback;
  if (entry.muted) {
    return false;
  }
  const anySolo = Object.values(practice.stemMix).some((item) => item.solo);
  return !anySolo || entry.solo;
}

export function audibleStemGain(stemId: string, practice: PracticeState): number {
  if (!stemIsAudible(stemId, practice)) {
    return 0;
  }
  return practice.stemMix[stemId]?.gain ?? audibleFallback.gain;
}

export function audibleStemGains(project: Project): Record<string, number> {
  const gains: Record<string, number> = {};
  for (const stem of project.stems) {
    gains[stem.stemId] = audibleStemGain(stem.stemId, project.practiceState);
  }
  return gains;
}
