import { afterEach, describe, expect, it, vi } from 'vitest';
import { buildDemoProject } from '../store/demoProject';
import { AudioEngine } from './AudioEngine';

describe('AudioEngine', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('continues from the current playhead when the playback rate changes', async () => {
    vi.useFakeTimers();
    let now = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => now);
    const project = buildDemoProject();
    const engine = new AudioEngine();
    const seen: number[] = [];
    engine.bind({
      getProject: () => project,
      getPlayhead: () => seen.at(-1) ?? 0,
      onTime: (ms) => {
        seen.push(ms);
      },
      onPlaying: () => undefined,
    });
    engine.play();
    now = 5000;
    await vi.advanceTimersByTimeAsync(32);
    const atFiveSeconds = seen.at(-1) ?? 0;
    expect(atFiveSeconds).toBeGreaterThan(4500);
    project.practiceState = { ...project.practiceState, playbackRate: 0.5 };
    now = 7000;
    await vi.advanceTimersByTimeAsync(32);
    const later = seen.at(-1) ?? 0;
    expect(later).toBeGreaterThan(atFiveSeconds);
    expect(later).toBeLessThan(atFiveSeconds + 3000);
    engine.dispose();
  });
});