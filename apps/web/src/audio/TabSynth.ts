export interface PluckOptions {
  frequency: number;
  sampleRate: number;
  durationSec: number;
  velocity: number;
  brightness: number;
  seed: number;
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashSeed(text: string): number {
  let hash = 2166136261;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

export function renderPluck(options: PluckOptions): Float32Array {
  const sampleRate = options.sampleRate;
  const frequency = Math.max(32, options.frequency);
  const durationSec = Math.min(4, Math.max(0.05, options.durationSec));
  const period = Math.max(2, Math.round(sampleRate / frequency));
  const total = Math.max(period + 1, Math.floor(sampleRate * durationSec));
  const random = mulberry32(options.seed || 1);
  const delay = new Float32Array(period);
  const brightness = Math.max(0, Math.min(1, options.brightness));
  for (let index = 0; index < period; index += 1) {
    const noise = random() * 2 - 1;
    const burst = index < 8 ? index / 8 : 1;
    delay[index] = noise * burst * (0.55 + brightness * 0.45);
  }
  const output = new Float32Array(total);
  const decay = 0.988 + brightness * 0.009;
  let previous = 0;
  const releaseStart = Math.max(0, total - Math.floor(sampleRate * 0.03));
  for (let index = 0; index < total; index += 1) {
    const slot = index % period;
    const current = delay[slot] ?? 0;
    const filtered = (current + previous) * 0.5;
    delay[slot] = filtered * decay;
    previous = filtered;
    const release = index > releaseStart ? (total - index) / Math.max(1, total - releaseStart) : 1;
    output[index] = current * (options.velocity / 127) * release * 0.55;
  }
  return output;
}

export function createPluckBuffer(context: AudioContext, options: PluckOptions): AudioBuffer {
  const rendered = renderPluck({ ...options, sampleRate: context.sampleRate });
  const buffer = context.createBuffer(1, rendered.length, context.sampleRate);
  buffer.getChannelData(0).set(rendered);
  return buffer;
}
