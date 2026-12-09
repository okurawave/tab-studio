import { afterEach, describe, expect, it, vi } from 'vitest';
import { SyncPlayerEngine } from '../SyncPlayerEngine';

describe('SyncPlayerEngine', () => {
  const originalAudioContext = window.AudioContext;

  afterEach(() => {
    window.AudioContext = originalAudioContext;
  });

  it('routes previewNote directly to masterGain even when tabSynthMix is 0 in full_mix mode', () => {
    const createdGains: Array<{
      id: number;
      gain: {
        value: number;
        setValueAtTime: ReturnType<typeof vi.fn>;
        linearRampToValueAtTime: ReturnType<typeof vi.fn>;
        exponentialRampToValueAtTime: ReturnType<typeof vi.fn>;
        setTargetAtTime: ReturnType<typeof vi.fn>;
      };
      connectedTo: unknown[];
      connect: (dest: unknown) => void;
    }> = [];

    class FakeAudioContext {
      currentTime = 1.0;
      state = 'running';
      destination = { name: 'destination' };

      createGain() {
        const node = {
          id: createdGains.length,
          gain: {
            value: 1,
            setValueAtTime: vi.fn(),
            linearRampToValueAtTime: vi.fn(),
            exponentialRampToValueAtTime: vi.fn(),
            setTargetAtTime: vi.fn(),
          },
          connectedTo: [] as unknown[],
          connect(dest: unknown) {
            this.connectedTo.push(dest);
          },
        };
        createdGains.push(node);
        return node;
      }

      createOscillator() {
        return {
          type: 'sine',
          frequency: {
            setValueAtTime: vi.fn(),
            exponentialRampToValueAtTime: vi.fn(),
          },
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
        };
      }

      createBiquadFilter() {
        return {
          type: 'lowpass',
          Q: { value: 1 },
          frequency: {
            setValueAtTime: vi.fn(),
            exponentialRampToValueAtTime: vi.fn(),
          },
          connect: vi.fn(),
        };
      }

      resume = vi.fn().mockResolvedValue(undefined);
      close = vi.fn().mockResolvedValue(undefined);
    }

    window.AudioContext = FakeAudioContext as unknown as typeof AudioContext;

    const engine = new SyncPlayerEngine();
    // Trigger context creation + mute synthGain via default full_mix + tabSynthMix=0
    engine.previewNote(64, false);
    const masterGain = createdGains[0];
    const synthGain = createdGains[1];

    engine.setSourceMode('full_mix');
    engine.setTabSynthMix(0);
    expect(synthGain.gain.setTargetAtTime).toHaveBeenLastCalledWith(0, 1.0, 0.015);

    const beforeCount = createdGains.length;
    engine.previewNote(64, false);
    // Plucked voice creates envGain (beforeCount) and harmGain (beforeCount + 1)
    const envGain = createdGains[beforeCount];
    expect(envGain.connectedTo).toContain(masterGain);
    expect(envGain.connectedTo).not.toContain(synthGain);

    engine.dispose();
  });
});
