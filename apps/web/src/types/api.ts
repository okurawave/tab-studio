export const PPQ = 960;

export type GuitarStyleHint = 'auto' | 'electric_band' | 'acoustic_band' | 'solo_guitar';

export type FingeringMode = 'standard' | 'ergonomic' | 'easy';

export type ArticulationKind =
  | 'hammer_on'
  | 'pull_off'
  | 'slide'
  | 'bend'
  | 'dead_note'
  | 'harmonic'
  | 'palm_mute'
  | 'vibrato'
  | 'tap';

export type SlideType = 'shift' | 'in_up' | 'out_down';

export type TrackRole = 'main' | 'lead' | 'rhythm';

export type ProjectStatus = 'queued' | 'processing' | 'ready' | 'failed';

export type JobStage =
  | 'queued'
  | 'ingest'
  | 'separation'
  | 'rhythm_chords'
  | 'transcription'
  | 'quantize_fingering'
  | 'completed'
  | 'failed';

export interface InstrumentSetup {
  tuning_name: string;
  open_strings_midi: number[];
  capo_fret: number;
  is_acoustic: boolean;
  fingering_mode: FingeringMode;
}

export interface TabNote {
  note_id: string;
  pitch_midi: number;
  string_number: number; // 1..6 (1 = high E)
  fret: number; // 0..24 relative to capo
  velocity: number;
  confidence: number;
  tied_from_prev: boolean;
  articulations: ArticulationKind[];
  user_locked: boolean;
  bend_semitones?: number | null;
  bend_release?: boolean;
  slide_type?: SlideType | null;
}

export interface ScoreBeat {
  beat_id: string;
  start_tick: number;
  duration_tick: number;
  tuplet: [number, number] | null;
  dotted: boolean;
  is_rest: boolean;
  strum_direction: string | null;
  notes: TabNote[];
}

export interface ChordSymbol {
  tick: number;
  label: string;
  root_pc: number;
  quality: string;
  confidence: number;
}

export interface ScoreMeasure {
  index: number;
  start_tick: number;
  numerator: number;
  denominator: number;
  bpm: number;
  chords: ChordSymbol[];
  beats: ScoreBeat[];
}

export interface BeatAnchor {
  tick: number;
  time_ms: number;
}

export interface CapoCandidate {
  tuning_name: string;
  open_strings_midi: number[];
  capo_fret: number;
  playability_score: number;
  reason: string;
}

export interface RawNoteEvent {
  onset_sec: number;
  offset_sec: number;
  pitch_midi: number;
  confidence: number;
  string_hint: number | null;
  fret_hint: number | null;
  articulation_hint: string | null;
}

export interface GuitarScore {
  ppq: number;
  bpm: number;
  time_signature: [number, number];
  tempo_multiplier: number;
  beat_offset: number;
  setup: InstrumentSetup;
  beat_anchors: BeatAnchor[];
  measures: ScoreMeasure[];
}

export interface ScoreTrack {
  track_id: string;
  role: TrackRole;
  name: string;
  score: GuitarScore;
}

export interface MediaAssets {
  has_full_mix: boolean;
  has_guitar: boolean;
  has_backing: boolean;
  has_video: boolean;
  duration_ms: number;
  sample_rate: number;
}

export interface AnalysisInfo {
  mix_classification: string;
  separation_engine: string;
  beat_engine: string;
  transcriber_engine: string;
  device_used: string;
  elapsed_sec: number;
}

export interface Project {
  project_id: string;
  title: string;
  artist: string;
  source_url: string | null;
  source_type: string;
  style_hint: GuitarStyleHint;
  status: ProjectStatus;
  created_at: string;
  updated_at: string;
  media: MediaAssets;
  analysis: AnalysisInfo;
  score: GuitarScore;
  tracks?: ScoreTrack[];
  active_track_id?: string | null;
  capo_candidates: CapoCandidate[];
  raw_notes: RawNoteEvent[];
  warnings: string[];
  error: string | null;
}

export interface ProjectSummary {
  project_id: string;
  title: string;
  artist: string;
  source_url: string | null;
  source_type: string;
  style_hint: GuitarStyleHint;
  status: ProjectStatus;
  created_at: string;
  updated_at: string;
  duration_ms: number;
  bpm: number;
  tuning_name: string;
  capo_fret: number;
  has_video: boolean;
  measure_count: number;
}

export interface HealthResponse {
  status: string;
  cuda_available: boolean;
  gpu_name: string | null;
  ffmpeg_available: boolean;
}

export interface TranscriberInfo {
  id?: string;
  name: string;
  label?: string;
  description?: string;
  available?: boolean;
  is_custom?: boolean;
  device?: string;
  kind?: string;
}

export interface ModelsResponse {
  device: string;
  gpu_name: string | null;
  active_transcriber: string;
  available_transcribers: Array<string | TranscriberInfo>;
  available_separators?: Array<string | TranscriberInfo>;
  available_beat_trackers?: Array<string | TranscriberInfo>;
}

export interface JobProgress {
  job_id?: string;
  project_id: string;
  stage: JobStage;
  status?: ProjectStatus;
  progress: number; // 0..1 or 0..100 (normalize defensively)
  message: string;
  device?: string | null;
  error?: string | null;
  updated_at?: string;
}

export interface CreateProjectResponse {
  project_id: string;
  job_id: string;
}

export interface SaveToCorpusResponse {
  corpus_path: string;
  saved_at: string;
  locked_note_count: number;
}

export type ScorePatchPayload =
  | {
      action: 'update_note';
      note_id: string;
      string_number?: number;
      fret?: number;
      pitch_midi?: number;
      articulations?: ArticulationKind[];
      bend_semitones?: number | null;
      bend_release?: boolean;
      slide_type?: SlideType | null;
      delete?: boolean;
      track_id?: string | null;
    }
  | {
      action: 'shift_string';
      note_id: string;
      target_string?: number;
      delta_string?: number;
      track_id?: string | null;
    }
  | {
      action: 'set_setup';
      tuning_name: string;
      open_strings_midi: number[];
      capo_fret: number;
      is_acoustic?: boolean;
      fingering_mode?: FingeringMode;
      track_id?: string | null;
    }
  | {
      action: 'regrid_rhythm';
      tempo_multiplier: number;
      beat_offset: number;
      track_id?: string | null;
    }
  | {
      action: 'replace_score';
      score: GuitarScore;
      track_id?: string | null;
    }
  | {
      action: 'select_track';
      track_id: string;
    };

export type MediaAssetKind = 'full_mix' | 'guitar' | 'backing' | 'video';
export type ExportFormat = 'gp5' | 'midi' | 'backing_wav' | 'corpus_zip';

export const PRESET_TUNINGS: Array<{
  name: string;
  label: string;
  open_strings_midi: number[];
}> = [
  { name: 'Standard', label: 'Standard (E A D G B E)', open_strings_midi: [64, 59, 55, 50, 45, 40] },
  { name: 'Half-Step Down', label: 'Half-Step Down (Eb)', open_strings_midi: [63, 58, 54, 49, 44, 39] },
  { name: 'Drop D', label: 'Drop D (D A D G B E)', open_strings_midi: [64, 59, 55, 50, 45, 38] },
  { name: 'Whole-Step Down', label: 'Whole-Step Down (D)', open_strings_midi: [62, 57, 53, 48, 43, 38] },
  { name: 'DADGAD', label: 'DADGAD (D A D G A D)', open_strings_midi: [62, 57, 55, 50, 45, 38] },
];

export function normalizeProgressRatio(value: number): number {
  if (!Number.isFinite(value) || value < 0) return 0;
  if (value > 1) return Math.min(1, value / 100);
  return value;
}

export function normalizeTranscriberEntry(
  entry: string | TranscriberInfo
): {
  id: string;
  label: string;
  description: string;
  available: boolean;
  is_custom: boolean;
} {
  if (typeof entry === 'string') {
    const isCustom = entry.startsWith('custom:') || entry.includes('colab');
    return {
      id: entry,
      label: entry,
      description: '',
      available: true,
      is_custom: isCustom,
    };
  }
  const id = entry.id ?? entry.name;
  return {
    id,
    label: entry.label ?? entry.name ?? id,
    description: entry.description ?? '',
    available: entry.available ?? true,
    is_custom: entry.is_custom ?? entry.kind === 'custom',
  };
}
