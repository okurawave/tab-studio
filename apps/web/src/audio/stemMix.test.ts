import { describe, expect, it } from 'vitest';
import { buildDemoProject } from '../store/demoProject';
import { audibleStemGains } from './stemMix';

describe('audibleStemGains', () => {
  it('returns stored gains when nothing is muted or solo', () => {
    const project = buildDemoProject();
    const gains = audibleStemGains(project);
    expect(gains.stem_guitar).toBe(project.practiceState.stemMix.stem_guitar?.gain);
    expect(gains.stem_full).toBe(project.practiceState.stemMix.stem_full?.gain);
    expect(gains.stem_backing).toBe(project.practiceState.stemMix.stem_backing?.gain);
    expect(Object.values(gains).every((gain) => gain > 0)).toBe(true);
  });

  it('zeros a muted stem and leaves the others', () => {
    const project = buildDemoProject();
    const before = audibleStemGains(project);
    const guitar = project.practiceState.stemMix.stem_guitar;
    if (!guitar) {
      throw new Error('guitar mix missing');
    }
    project.practiceState.stemMix.stem_guitar = { ...guitar, muted: true };
    const gains = audibleStemGains(project);
    expect(gains.stem_guitar).toBe(0);
    expect(gains.stem_bass).toBe(before.stem_bass);
    expect(gains.stem_full).toBe(before.stem_full);
  });

  it('keeps only soloed stems', () => {
    const project = buildDemoProject();
    const guitar = project.practiceState.stemMix.stem_guitar;
    const bass = project.practiceState.stemMix.stem_bass;
    if (!guitar || !bass) {
      throw new Error('mix missing');
    }
    project.practiceState.stemMix.stem_guitar = { ...guitar, solo: true };
    project.practiceState.stemMix.stem_bass = { ...bass, solo: true };
    const gains = audibleStemGains(project);
    expect(gains.stem_guitar).toBe(guitar.gain);
    expect(gains.stem_bass).toBe(bass.gain);
    expect(gains.stem_full).toBe(0);
    expect(gains.stem_drums).toBe(0);
    expect(gains.stem_backing).toBe(0);
  });

  it('lets mute win over solo and silences the unsoloed stems', () => {
    const project = buildDemoProject();
    const drums = project.practiceState.stemMix.stem_drums;
    if (!drums) {
      throw new Error('drums mix missing');
    }
    project.practiceState.stemMix.stem_drums = { ...drums, solo: true, muted: true };
    const gains = audibleStemGains(project);
    expect(Object.values(gains).every((gain) => gain === 0)).toBe(true);
  });

  it('matches the guitar-out backing preset', () => {
    const project = buildDemoProject();
    for (const stem of project.stems) {
      const entry = project.practiceState.stemMix[stem.stemId];
      if (!entry) {
        continue;
      }
      project.practiceState.stemMix[stem.stemId] = {
        ...entry,
        muted: stem.stemId !== 'stem_backing',
        solo: false,
      };
    }
    const gains = audibleStemGains(project);
    for (const stem of project.stems) {
      const stored = project.practiceState.stemMix[stem.stemId]?.gain ?? 1;
      expect(gains[stem.stemId]).toBe(stem.stemId === 'stem_backing' ? stored : 0);
    }
  });
});
