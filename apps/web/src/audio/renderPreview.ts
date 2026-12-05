import type { Project } from '../types/domain';
import { midiToFrequency } from '../utils/music';
import { encodeWav } from '../utils/wav';
import { hashSeed, renderPluck } from './TabSynth';

export function renderTabPreviewWav(project: Project): Blob {
  const sampleRate = 22050;
  const durationMs = Math.min(project.mediaAsset.durationMs, 20000);
  const length = Math.max(1, Math.ceil((durationMs / 1000) * sampleRate));
  const mix = new Float32Array(length);
  const transpose = project.practiceState.transposeSemitones;
  for (const track of project.tracks) {
    const brightness = track.instrumentProfile.instrumentKind === 'Bass' ? 0.25 : 0.72;
    for (const event of track.events) {
      if (event.pitchMidi === null || event.onsetMs >= durationMs) {
        continue;
      }
      const note = renderPluck({
        frequency: midiToFrequency(event.pitchMidi + transpose),
        sampleRate,
        durationSec: Math.min(1.8, event.durationMs / 1000),
        velocity: event.velocity,
        brightness,
        seed: hashSeed(event.eventId),
      });
      const offset = Math.floor((event.onsetMs / 1000) * sampleRate);
      const gain = track.instrumentProfile.instrumentKind === 'Bass' ? 0.55 : 0.38;
      for (let index = 0; index < note.length && offset + index < mix.length; index += 1) {
        mix[offset + index] = (mix[offset + index] ?? 0) + (note[index] ?? 0) * gain;
      }
    }
  }
  let peak = 0.001;
  for (const sample of mix) {
    peak = Math.max(peak, Math.abs(sample));
  }
  const scale = 0.9 / peak;
  for (let index = 0; index < mix.length; index += 1) {
    mix[index] = Math.max(-1, Math.min(1, (mix[index] ?? 0) * scale));
  }
  return encodeWav([mix], sampleRate);
}
