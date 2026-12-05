import type { AudioStem, MusicalEvent, PeaksResponse, Project, SpectrogramResponse, StemRole } from '../types/domain';
import { midiToFrequency } from '../utils/music';

const MIN_HZ = 55;
const MAX_HZ = 2400;

function eventsForRole(project: Project, role: StemRole): MusicalEvent[] {
  if (role === 'Drums' || role === 'Vocals') {
    return [];
  }
  if (role === 'Guitar' || role === 'GuitarLead' || role === 'GuitarRhythm') {
    return project.tracks
      .filter((track) => track.instrumentProfile.instrumentKind === 'Guitar')
      .flatMap((track) => track.events);
  }
  if (role === 'Bass') {
    return project.tracks
      .filter((track) => track.instrumentProfile.instrumentKind === 'Bass')
      .flatMap((track) => track.events);
  }
  if (role === 'BackingNoGuitar') {
    return project.tracks
      .filter((track) => track.instrumentProfile.instrumentKind !== 'Guitar')
      .flatMap((track) => track.events);
  }
  return project.tracks.flatMap((track) => track.events);
}

function drumHits(durationMs: number): { onsetMs: number; durationMs: number; velocity: number }[] {
  const hits: { onsetMs: number; durationMs: number; velocity: number }[] = [];
  for (let time = 0; time < durationMs; time += 250) {
    const beat = Math.round(time / 500);
    const onDownbeat = time % 1000 === 0;
    const onBeat = time % 500 === 0;
    hits.push({
      onsetMs: time,
      durationMs: onBeat ? 180 : 90,
      velocity: onDownbeat ? 120 : onBeat ? 100 : 64,
    });
    if (onBeat) {
      hits.push({ onsetMs: time, durationMs: 120, velocity: beat % 2 === 0 ? 90 : 76 });
    }
  }
  return hits;
}

export function synthesizePeaks(durationMs: number, buckets: number, hits: { onsetMs: number; durationMs: number; velocity: number }[]): number[] {
  const peaks = new Array<number>(Math.max(1, buckets)).fill(0.035);
  const safeDuration = Math.max(durationMs, 1);
  for (const hit of hits) {
    const start = clampIndex((hit.onsetMs / safeDuration) * peaks.length, peaks.length);
    const end = clampIndex(((hit.onsetMs + hit.durationMs) / safeDuration) * peaks.length, peaks.length);
    for (let index = start; index <= end; index += 1) {
      const progress = (index - start) / Math.max(1, end - start);
      const envelope = Math.exp(-3 * progress);
      const value = (hit.velocity / 127) * envelope;
      peaks[index] = Math.min(1, (peaks[index] ?? 0) + value);
    }
  }
  return peaks;
}

function clampIndex(value: number, length: number): number {
  return Math.max(0, Math.min(length - 1, Math.floor(value)));
}

export function peaksForStem(project: Project, stem: AudioStem, buckets = 960): PeaksResponse {
  const durationMs = project.mediaAsset.durationMs;
  const notes = eventsForRole(project, stem.role).map((event) => ({
    onsetMs: event.onsetMs,
    durationMs: event.durationMs,
    velocity: event.velocity,
  }));
  const hits = stem.role === 'Drums' || stem.role === 'FullMix' || stem.role === 'BackingNoGuitar'
    ? [...notes, ...drumHits(durationMs)]
    : notes;
  return {
    stemId: stem.stemId,
    durationMs,
    buckets,
    peaks: synthesizePeaks(durationMs, buckets, hits),
  };
}

function binForFrequency(frequency: number, bins: number): number {
  const ratio = (Math.log(frequency) - Math.log(MIN_HZ)) / (Math.log(MAX_HZ) - Math.log(MIN_HZ));
  return Math.max(0, Math.min(bins - 1, Math.round(ratio * (bins - 1))));
}

export function spectrogramForStem(project: Project, stem: AudioStem, frames = 180, bins = 64): SpectrogramResponse {
  const magnitudes = Array.from({ length: frames }, () => new Array<number>(bins).fill(0.02));
  const durationMs = Math.max(project.mediaAsset.durationMs, 1);
  const paint = (onsetMs: number, durationMsNote: number, frequency: number, weight: number) => {
    if (frequency < MIN_HZ || frequency > MAX_HZ) {
      return;
    }
    const start = clampIndex((onsetMs / durationMs) * frames, frames);
    const end = clampIndex(((onsetMs + durationMsNote) / durationMs) * frames, frames);
    const bin = binForFrequency(frequency, bins);
    for (let frame = start; frame <= end; frame += 1) {
      const row = magnitudes[frame];
      if (!row) {
        continue;
      }
      const progress = (frame - start) / Math.max(1, end - start);
      const level = weight * Math.exp(-2.2 * progress);
      row[bin] = Math.min(1, (row[bin] ?? 0) + level);
      if (bin > 0) {
        row[bin - 1] = Math.min(1, (row[bin - 1] ?? 0) + level * 0.45);
      }
      if (bin + 1 < bins) {
        row[bin + 1] = Math.min(1, (row[bin + 1] ?? 0) + level * 0.45);
      }
    }
  };
  for (const event of eventsForRole(project, stem.role)) {
    if (event.pitchMidi === null) {
      continue;
    }
    const frequency = midiToFrequency(event.pitchMidi);
    paint(event.onsetMs, event.durationMs, frequency, 0.55 + event.velocity / 300);
    paint(event.onsetMs, event.durationMs * 0.7, frequency * 2, 0.18);
  }
  if (stem.role === 'Drums' || stem.role === 'FullMix' || stem.role === 'BackingNoGuitar') {
    for (const hit of drumHits(durationMs)) {
      paint(hit.onsetMs, 80, hit.velocity > 100 ? 70 : 180, 0.35);
    }
  }
  return {
    stemId: stem.stemId,
    durationMs: project.mediaAsset.durationMs,
    minFreqHz: MIN_HZ,
    maxFreqHz: MAX_HZ,
    frames,
    bins,
    magnitudes,
  };
}

export function buildPeaksMap(project: Project): Record<string, PeaksResponse> {
  const map: Record<string, PeaksResponse> = {};
  for (const stem of project.stems) {
    map[stem.stemId] = peaksForStem(project, stem);
  }
  return map;
}

export function buildSpectrogramMap(project: Project): Record<string, SpectrogramResponse> {
  const map: Record<string, SpectrogramResponse> = {};
  for (const stem of project.stems) {
    map[stem.stemId] = spectrogramForStem(project, stem);
  }
  return map;
}
