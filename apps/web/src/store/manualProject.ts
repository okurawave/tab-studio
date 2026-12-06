import type { InstrumentKind, Project, SourceType, VideoMeta } from '../types/domain';
import { createId } from '../utils/ids';
import { createInstrumentProfile, msToTick } from '../utils/music';
import { emptyFingeringLayers } from './fingering';
import { createPracticeState } from './practice';

export interface ManualProjectInput {
  title: string;
  artist: string;
  filename: string;
  sourceType: SourceType;
  sourceUriOrPath: string;
  durationMs: number;
  sampleRate: number;
  hasVideoTrack: boolean;
  videoMeta: VideoMeta | null;
  instrumentKind: InstrumentKind;
  stringCount: number;
}

export function buildManualProject(input: ManualProjectInput): Project {
  const now = new Date().toISOString();
  const projectId = createId('proj');
  const assetId = createId('asset');
  const stemId = createId('stem');
  const trackId = createId('track');
  const durationMs = Math.max(1000, input.durationMs);
  const profile = createInstrumentProfile(input.instrumentKind, input.stringCount);
  const stems = [
    {
      stemId,
      assetId,
      role: 'FullMix' as const,
      label: '原曲',
      timeOffsetMs: 0,
      ready: true,
    },
  ];
  const timelineSync = {
    ppq: 480,
    tempoMap: [{ realTimeMs: 0, musicalTick: 0, bpm: 120 }],
    timeSignatureMap: [{ measureIndex: 0, numerator: 4, denominator: 4 }],
    beatMarkers: Array.from({ length: Math.min(512, Math.ceil(durationMs / 500)) }, (_, index) => ({
      realTimeMs: index * 500,
      beatIndex: index,
      isUserLocked: false,
    })).filter((marker) => marker.realTimeMs <= durationMs),
    sections: [],
    chords: [],
  };
  return {
    projectId,
    schemaVersion: 1,
    title: input.title.trim() || input.filename.replace(/\.[^.]+$/, '') || '無題',
    artist: input.artist.trim(),
    notes: '',
    createdAt: now,
    updatedAt: now,
    trainingDataConsent: false,
    mediaAsset: {
      assetId,
      sourceType: input.sourceType,
      sourceUriOrPath: input.sourceUriOrPath,
      originalFilename: input.filename,
      durationMs,
      sampleRate: input.sampleRate,
      hasVideoTrack: input.hasVideoTrack,
      videoMeta: input.videoMeta,
    },
    stems,
    timelineSync: {
      ...timelineSync,
      beatMarkers: timelineSync.beatMarkers.map((marker) => ({
        ...marker,
        beatIndex: Math.max(0, msToTick(marker.realTimeMs, timelineSync) / timelineSync.ppq),
      })),
    },
    tracks: [
      {
        trackId,
        name: input.instrumentKind === 'Bass' ? 'ベース' : 'ギター',
        linkedStemId: stemId,
        instrumentProfile: profile,
        activeGenerationMode: 'OriginalReproduction',
        events: [],
        fingeringLayers: emptyFingeringLayers(trackId),
      },
    ],
    hypotheses: [],
    constraints: [],
    editHistory: [],
    practiceState: createPracticeState(stems, durationMs),
  };
}
