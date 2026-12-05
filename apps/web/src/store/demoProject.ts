import type {
  AnalysisStage,
  Articulation,
  AudioStem,
  FingeringAssignment,
  InstrumentKind,
  MusicalEvent,
  Project,
  ReviewStatus,
  Section,
  StemRole,
  Track,
} from '../types/domain';
import { createInstrumentProfile, openPitch } from '../utils/music';
import { createFingeringLayers, emptyFingeringLayers } from './fingering';
import { createPracticeState } from './practice';

const BPM = 120;
const PPQ = 480;
const BEAT_MS = 60000 / BPM;
export const DEMO_DURATION_MS = 32 * BEAT_MS;
export const DEMO_PROJECT_ID = 'proj_demo_night_signal';

interface NoteSeed {
  id: string;
  stringIndex: number;
  fret: number;
  beat: number;
  beats: number;
  velocity?: number;
  confidence?: number;
  reviewStatus?: ReviewStatus;
  articulations?: Articulation[];
}

function materialize(trackId: string, tuning: readonly number[], stringCount: number, seeds: readonly NoteSeed[]): MusicalEvent[] {
  const profile = createInstrumentProfile('Guitar', stringCount, { tuningPitches: [...tuning] });
  return seeds.map((seed) => {
    const open = openPitch({ ...profile, stringCount: tuning.length, tuningPitches: [...tuning] }, seed.stringIndex) ?? 0;
    return {
      eventId: seed.id,
      trackId,
      onsetMs: seed.beat * BEAT_MS,
      durationMs: seed.beats * BEAT_MS,
      onsetTick: Math.round(seed.beat * PPQ),
      durationTick: Math.max(1, Math.round(seed.beats * PPQ)),
      pitchMidi: open + seed.fret,
      pitchContour: [],
      velocity: seed.velocity ?? 102,
      articulations: seed.articulations ?? [],
      reviewStatus: seed.reviewStatus ?? 'AutoEstimated',
      confidence: seed.confidence ?? 0.86,
    };
  });
}

function seedAssignments(seeds: readonly NoteSeed[]): Record<string, FingeringAssignment> {
  const assignments: Record<string, FingeringAssignment> = {};
  for (const seed of seeds) {
    assignments[seed.id] = {
      eventId: seed.id,
      stringIndex: seed.stringIndex,
      fret: seed.fret,
      finger: seed.fret === 0 ? null : ((seed.fret - 1) % 4) + 1,
      source: 'AutoEstimated',
      confidence: seed.confidence ?? 0.86,
    };
  }
  return assignments;
}

function guitarSeeds(): NoteSeed[] {
  const seeds: NoteSeed[] = [];
  const introRoots = [0, 0, 3, 3, 5, 5, 0, 0, 0, 3, 5, 7, 5, 3, 0, 0];
  introRoots.forEach((fret, index) => {
    const beat = index * 0.5;
    const lowId = index === 0 ? 'evt_low_e' : `evt_intro_${index}a`;
    seeds.push({ id: lowId, stringIndex: 6, fret, beat, beats: 0.5, confidence: 0.93, velocity: 108 });
    seeds.push({
      id: `evt_intro_${index}b`,
      stringIndex: 5,
      fret: fret + 2,
      beat,
      beats: 0.5,
      confidence: 0.9,
      velocity: 96,
    });
  });
  seeds.push({ id: 'evt_grid', stringIndex: 4, fret: 2, beat: 2, beats: 1, confidence: 0.91, velocity: 88 });
  const melody: NoteSeed[] = [
    { id: 'evt_shift', stringIndex: 3, fret: 7, beat: 8, beats: 1, confidence: 0.88, articulations: ['HammerOn'] },
    { id: 'evt_melody_1', stringIndex: 2, fret: 8, beat: 9, beats: 0.5, confidence: 0.84 },
    { id: 'evt_melody_2', stringIndex: 1, fret: 7, beat: 9.5, beats: 0.5, confidence: 0.8 },
    {
      id: 'evt_suspect',
      stringIndex: 1,
      fret: 6,
      beat: 10,
      beats: 1,
      confidence: 0.32,
      reviewStatus: 'NeedsReview',
      velocity: 90,
    },
    { id: 'evt_melody_3', stringIndex: 1, fret: 3, beat: 11, beats: 0.5, confidence: 0.78, articulations: ['Slide'] },
    { id: 'evt_melody_4', stringIndex: 1, fret: 0, beat: 11.5, beats: 0.5, confidence: 0.83, articulations: ['PalmMute'] },
    { id: 'evt_melody_5', stringIndex: 2, fret: 5, beat: 12, beats: 1, confidence: 0.74 },
    { id: 'evt_melody_6', stringIndex: 3, fret: 5, beat: 13, beats: 0.5, confidence: 0.69 },
    { id: 'evt_melody_7', stringIndex: 3, fret: 7, beat: 13.5, beats: 0.5, confidence: 0.66, reviewStatus: 'NeedsReview' },
    { id: 'evt_melody_8', stringIndex: 2, fret: 5, beat: 14, beats: 1, confidence: 0.81, articulations: ['Vibrato'] },
    { id: 'evt_melody_9', stringIndex: 1, fret: 3, beat: 15, beats: 1, confidence: 0.77 },
    { id: 'evt_verse_b1', stringIndex: 3, fret: 9, beat: 16, beats: 1, confidence: 0.86, articulations: ['Bend'] },
    { id: 'evt_verse_b2', stringIndex: 2, fret: 8, beat: 17, beats: 1, confidence: 0.82 },
    { id: 'evt_verse_b3', stringIndex: 1, fret: 8, beat: 18, beats: 0.5, confidence: 0.58, reviewStatus: 'NeedsReview' },
    { id: 'evt_verse_b4', stringIndex: 1, fret: 7, beat: 18.5, beats: 0.5, confidence: 0.8 },
    { id: 'evt_verse_b5', stringIndex: 2, fret: 8, beat: 19, beats: 1, confidence: 0.76 },
    { id: 'evt_verse_b6', stringIndex: 3, fret: 7, beat: 20, beats: 1, confidence: 0.9 },
    { id: 'evt_verse_b7', stringIndex: 4, fret: 7, beat: 21, beats: 0.5, confidence: 0.73 },
    { id: 'evt_verse_b8', stringIndex: 4, fret: 5, beat: 21.5, beats: 0.5, confidence: 0.7 },
    { id: 'evt_verse_b9', stringIndex: 3, fret: 5, beat: 22, beats: 2, confidence: 0.88, articulations: ['Vibrato'] },
  ];
  seeds.push(...melody);
  const chorusRoots = [3, 3, 3, 3, 5, 5, 0, 0];
  chorusRoots.forEach((fret, index) => {
    const beat = 24 + index * 0.5;
    seeds.push({
      id: `evt_chorus_${index}a`,
      stringIndex: 6,
      fret,
      beat,
      beats: 0.5,
      confidence: 0.94,
      articulations: index % 2 === 0 ? ['PalmMute'] : [],
    });
    seeds.push({
      id: `evt_chorus_${index}b`,
      stringIndex: 5,
      fret: fret + 2,
      beat,
      beats: 0.5,
      confidence: 0.92,
    });
  });
  const chorusRootsB = [5, 5, 7, 7, 5, 3, 0, 0];
  chorusRootsB.forEach((fret, index) => {
    const beat = 28 + index * 0.5;
    seeds.push({ id: `evt_chorus_b_${index}a`, stringIndex: 6, fret, beat, beats: 0.5, confidence: 0.9 });
    seeds.push({ id: `evt_chorus_b_${index}b`, stringIndex: 5, fret: fret + 2, beat, beats: 0.5, confidence: 0.87 });
  });
  return seeds;
}

function bassSeeds(): NoteSeed[] {
  const pattern = [0, 0, 3, 3, 5, 5, 0, 0, 0, 3, 5, 7, 3, 5, 0, 0];
  return pattern.map((fret, index) => ({
    id: `evt_bass_${index}`,
    stringIndex: 4,
    fret,
    beat: index * 2,
    beats: 2,
    velocity: 110,
    confidence: index === 5 ? 0.46 : 0.9,
    reviewStatus: index === 5 ? 'NeedsReview' : 'AutoEstimated',
  }));
}

function makeTrack(
  trackId: string,
  name: string,
  linkedStemId: string,
  kind: 'Guitar' | 'Bass',
  stringCount: number,
  seeds: readonly NoteSeed[],
): Track {
  const profile = createInstrumentProfile(kind, stringCount);
  const events = materialize(trackId, profile.tuningPitches, profile.stringCount, seeds);
  const layers = createFingeringLayers(trackId, events, profile);
  const original = layers.OriginalReproduction;
  layers.OriginalReproduction = {
    ...original,
    assignments: seedAssignments(seeds),
  };
  return {
    trackId,
    name,
    linkedStemId,
    instrumentProfile: profile,
    activeGenerationMode: 'OriginalReproduction',
    events,
    fingeringLayers: layers,
  };
}

function stem(stemId: string, role: StemRole, label: string): AudioStem {
  return {
    stemId,
    assetId: 'asset_demo',
    role,
    label,
    timeOffsetMs: 0,
    ready: true,
  };
}

function buildSections(): Section[] {
  return [
    {
      sectionId: 'sec_intro',
      kind: 'Intro',
      label: 'イントロ',
      startMs: 0,
      endMs: 4000,
      startMeasure: 1,
      endMeasure: 2,
    },
    {
      sectionId: 'sec_verse',
      kind: 'Verse',
      label: 'Aメロ',
      startMs: 4000,
      endMs: 12000,
      startMeasure: 3,
      endMeasure: 6,
    },
    {
      sectionId: 'sec_chorus',
      kind: 'Chorus',
      label: 'サビ',
      startMs: 12000,
      endMs: DEMO_DURATION_MS,
      startMeasure: 7,
      endMeasure: 8,
    },
  ];
}

export function buildDemoProject(): Project {
  const guitarSeedsList = guitarSeeds();
  const bassSeedList = bassSeeds();
  const tracks = [
    makeTrack('track_guitar', 'エレキギター', 'stem_guitar', 'Guitar', 6, guitarSeedsList),
    makeTrack('track_bass', 'ベース', 'stem_bass', 'Bass', 4, bassSeedList),
  ];
  const stems = [
    stem('stem_full', 'FullMix', '原曲'),
    stem('stem_guitar', 'Guitar', 'ギター'),
    stem('stem_bass', 'Bass', 'ベース'),
    stem('stem_drums', 'Drums', 'ドラム'),
    stem('stem_vocals', 'Vocals', 'ボーカル'),
    stem('stem_other', 'Other', 'その他'),
    stem('stem_backing', 'BackingNoGuitar', 'ギター抜き'),
  ];
  const createdAt = '2026-01-15T00:00:00.000Z';
  const barChords = ['E5', 'G5', 'A5', 'E5', 'Em', 'C', 'G', 'E5'];
  return {
    projectId: DEMO_PROJECT_ID,
    schemaVersion: 1,
    title: 'Night Signal（デモ）',
    artist: 'Tab Studio',
    notes: 'オフラインでも耳コピ、運指、練習を通して試せる合成デモです。',
    createdAt,
    updatedAt: createdAt,
    trainingDataConsent: false,
    mediaAsset: {
      assetId: 'asset_demo',
      sourceType: 'AudioFile',
      sourceUriOrPath: 'demo://night-signal.wav',
      originalFilename: 'night-signal.wav',
      durationMs: DEMO_DURATION_MS,
      sampleRate: 44100,
      hasVideoTrack: false,
      videoMeta: null,
    },
    stems,
    timelineSync: {
      ppq: PPQ,
      tempoMap: [{ realTimeMs: 0, musicalTick: 0, bpm: BPM }],
      timeSignatureMap: [{ measureIndex: 0, numerator: 4, denominator: 4 }],
      beatMarkers: Array.from({ length: 32 }, (_, index) => ({
        realTimeMs: index * BEAT_MS,
        beatIndex: index,
        isUserLocked: false,
      })),
      sections: buildSections(),
      chords: barChords.map((symbol, index) => ({
        chordId: `chord_${index}`,
        symbol,
        startMs: index * 2000,
        endMs: (index + 1) * 2000,
        startTick: index * PPQ * 4,
        endTick: (index + 1) * PPQ * 4,
        confidence: 0.74,
        reviewStatus: 'AutoEstimated' as const,
      })),
    },
    tracks,
    hypotheses: [
      {
        hypothesisId: 'hyp_tuning',
        targetType: 'Tuning',
        targetId: 'track_guitar',
        selectedCandidateId: null,
        candidates: [
          {
            candidateId: 'tune_half',
            label: '半音下げ',
            payload: { tuningPitches: [39, 44, 49, 54, 58, 63] },
            confidence: 0.72,
            source: 'Audio',
          },
          {
            candidateId: 'tune_std',
            label: 'レギュラー',
            payload: { tuningPitches: [40, 45, 50, 55, 59, 64] },
            confidence: 0.21,
            source: 'Audio',
          },
          {
            candidateId: 'tune_dropd',
            label: 'Drop D',
            payload: { tuningPitches: [38, 45, 50, 55, 59, 64] },
            confidence: 0.07,
            source: 'Audio',
          },
        ],
      },
      {
        hypothesisId: 'hyp_capo',
        targetType: 'Capo',
        targetId: 'track_guitar',
        selectedCandidateId: null,
        candidates: [
          { candidateId: 'capo_0', label: 'カポなし', payload: { capoFret: 0 }, confidence: 0.81, source: 'Audio' },
          { candidateId: 'capo_2', label: 'カポ 2', payload: { capoFret: 2 }, confidence: 0.14, source: 'Audio' },
          { candidateId: 'capo_4', label: 'カポ 4', payload: { capoFret: 4 }, confidence: 0.05, source: 'Audio' },
        ],
      },
      {
        hypothesisId: 'hyp_beat',
        targetType: 'BeatGrid',
        targetId: 'timeline',
        selectedCandidateId: null,
        candidates: [
          {
            candidateId: 'beat_120',
            label: '120 BPM',
            payload: { bpm: 120, tempoMultiplier: 1 },
            confidence: 0.78,
            source: 'Audio',
          },
          {
            candidateId: 'beat_60',
            label: '60 BPM',
            payload: { bpm: 60, tempoMultiplier: 0.5 },
            confidence: 0.14,
            source: 'Audio',
          },
          {
            candidateId: 'beat_240',
            label: '240 BPM',
            payload: { bpm: 240, tempoMultiplier: 2 },
            confidence: 0.08,
            source: 'Audio',
          },
        ],
      },
      {
        hypothesisId: 'hyp_suspect',
        targetType: 'MusicalEvent',
        targetId: 'evt_suspect',
        selectedCandidateId: 'cand_current',
        candidates: [
          {
            candidateId: 'cand_b',
            label: 'B4 · 1弦7フレット',
            payload: { pitchMidi: 71, stringIndex: 1, fret: 7 },
            confidence: 0.64,
            source: 'Audio',
          },
          {
            candidateId: 'cand_current',
            label: 'A#4 · 1弦6フレット',
            payload: { pitchMidi: 70, stringIndex: 1, fret: 6 },
            confidence: 0.32,
            source: 'Audio',
          },
          {
            candidateId: 'cand_a',
            label: 'A4 · 1弦5フレット',
            payload: { pitchMidi: 69, stringIndex: 1, fret: 5 },
            confidence: 0.18,
            source: 'Audio',
          },
        ],
      },
      {
        hypothesisId: 'hyp_shift',
        targetType: 'Fingering',
        targetId: 'evt_shift',
        selectedCandidateId: 'cand_shift_g',
        candidates: [
          {
            candidateId: 'cand_shift_g',
            label: '3弦7フレット',
            payload: { pitchMidi: 62, stringIndex: 3, fret: 7 },
            confidence: 0.58,
            source: 'Audio',
          },
          {
            candidateId: 'cand_shift_b',
            label: '2弦3フレット',
            payload: { pitchMidi: 62, stringIndex: 2, fret: 3 },
            confidence: 0.27,
            source: 'Audio',
          },
          {
            candidateId: 'cand_shift_d',
            label: '4弦12フレット',
            payload: { pitchMidi: 62, stringIndex: 4, fret: 12 },
            confidence: 0.15,
            source: 'Audio',
          },
        ],
      },
    ],
    constraints: [],
    editHistory: [],
    practiceState: createPracticeState(stems, DEMO_DURATION_MS),
  };
}

export function preferredTrackId(project: Project, kind?: InstrumentKind): string | null {
  if (kind) {
    const match = project.tracks.find((track) => track.instrumentProfile.instrumentKind === kind);
    if (match) {
      return match.trackId;
    }
  }
  return project.tracks[0]?.trackId ?? null;
}

export function projectAtStage(full: Project, stage: AnalysisStage): Project {
  switch (stage) {
    case 'Ingest':
      return {
        ...full,
        stems: full.stems.filter((item) => item.role === 'FullMix'),
        tracks: [],
        hypotheses: [],
        timelineSync: {
          ...full.timelineSync,
          sections: [],
          chords: [],
          beatMarkers: [],
        },
      };
    case 'StemSeparation':
      return {
        ...full,
        tracks: [],
        hypotheses: full.hypotheses.filter((item) => item.targetType === 'Tuning' || item.targetType === 'Capo'),
        timelineSync: {
          ...full.timelineSync,
          sections: [],
          chords: [],
        },
      };
    case 'RhythmAndStructure':
      return {
        ...full,
        tracks: full.tracks.map((track) => ({
          ...track,
          events: [],
          fingeringLayers: emptyFingeringLayers(track.trackId),
        })),
        hypotheses: full.hypotheses.filter((item) => item.targetType !== 'MusicalEvent' && item.targetType !== 'Fingering'),
      };
    case 'NoteTranscription':
      return {
        ...full,
        tracks: full.tracks.map((track) => ({
          ...track,
          fingeringLayers: emptyFingeringLayers(track.trackId),
        })),
      };
    case 'FingeringOptimization':
    case 'Completed':
      return full;
    default: {
      const _exhaustive: never = stage;
      return _exhaustive;
    }
  }
}
