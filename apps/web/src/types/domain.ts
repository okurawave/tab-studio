export type SourceType = 'AudioFile' | 'VideoFile' | 'YouTubeReference' | 'DirectRecording';

export type StemRole =
  | 'FullMix'
  | 'Guitar'
  | 'GuitarLead'
  | 'GuitarRhythm'
  | 'Bass'
  | 'Drums'
  | 'Vocals'
  | 'Other'
  | 'BackingNoGuitar';

export type SectionKind =
  | 'Intro'
  | 'Verse'
  | 'PreChorus'
  | 'Chorus'
  | 'Solo'
  | 'Bridge'
  | 'Outro'
  | 'Custom';

export type InstrumentKind = 'Guitar' | 'Bass';

export type Articulation =
  | 'Bend'
  | 'Vibrato'
  | 'HammerOn'
  | 'PullOff'
  | 'Slide'
  | 'Tap'
  | 'Harmonic'
  | 'PalmMute'
  | 'DeadNote'
  | 'TremoloPicking'
  | 'WhammyBar';

export type ReviewStatus = 'AutoEstimated' | 'NeedsReview' | 'UserConfirmed';

export type HypothesisTargetType =
  | 'MusicalEvent'
  | 'Fingering'
  | 'Tuning'
  | 'Capo'
  | 'BeatGrid'
  | 'TrackAssignment';

export type HypothesisSource = 'Audio' | 'VideoFretboard' | 'VideoTabOCR' | 'UserConstraint';

export type TabGenerationMode = 'OriginalReproduction' | 'OptimizedFingering' | 'Simplified';

export type ConstraintScope = 'GlobalTrack' | 'TimeRange' | 'SingleEvent';

export type ConstraintType =
  | 'LockTuning'
  | 'LockCapo'
  | 'LockBeatGrid'
  | 'LockPitch'
  | 'LockFingering'
  | 'LockArticulation'
  | 'ExcludeRegion';

export type JobStatus = 'Queued' | 'Running' | 'Completed' | 'Failed' | 'Cancelled';

export type AnalysisStage =
  | 'Ingest'
  | 'StemSeparation'
  | 'RhythmAndStructure'
  | 'NoteTranscription'
  | 'FingeringOptimization'
  | 'Completed';

export type FingeringSource = 'AutoEstimated' | 'VideoAssisted' | 'UserConfirmed';

export type UiMode = 'edit' | 'practice';

export type ExportAudioMode = 'stem' | 'backing_no_guitar' | 'custom_mix';

export type ExportAudioFormat = 'wav' | 'mp3';

export type TranscriptionBackend = 'auto' | 'basic-pitch-onnx' | 'dsp';

export type SeparationBackend = 'auto' | 'demucs' | 'dsp' | 'none';

export interface AnalysisMetadata {
  requestedBackends: Record<string, string>;
  activeBackends: Record<string, string>;
  fallbackUsed: boolean;
  fallbackReasons: string[];
  warnings: string[];
}

export interface VideoMeta {
  width: number;
  height: number;
  fps: number;
}

export interface MediaAsset {
  assetId: string;
  sourceType: SourceType;
  sourceUriOrPath: string;
  originalFilename: string;
  durationMs: number;
  sampleRate: number;
  hasVideoTrack: boolean;
  videoMeta: VideoMeta | null;
}

export interface AudioStem {
  stemId: string;
  assetId: string;
  role: StemRole;
  label: string;
  timeOffsetMs: number;
  ready: boolean;
}

export interface TempoPoint {
  realTimeMs: number;
  musicalTick: number;
  bpm: number;
}

export interface TimeSignaturePoint {
  measureIndex: number;
  numerator: number;
  denominator: number;
}

export interface BeatMarker {
  realTimeMs: number;
  beatIndex: number;
  isUserLocked: boolean;
}

export interface Section {
  sectionId: string;
  kind: SectionKind;
  label: string;
  startMs: number;
  endMs: number;
  startMeasure: number;
  endMeasure: number;
}

export interface ChordSpan {
  chordId: string;
  symbol: string;
  startMs: number;
  endMs: number;
  startTick: number;
  endTick: number;
  confidence: number;
  reviewStatus: ReviewStatus;
}

export interface TimelineSync {
  ppq: number;
  tempoMap: TempoPoint[];
  timeSignatureMap: TimeSignaturePoint[];
  beatMarkers: BeatMarker[];
  sections: Section[];
  chords: ChordSpan[];
}

export interface PitchContourPoint {
  offsetMs: number;
  semitoneDelta: number;
}

export interface MusicalEvent {
  eventId: string;
  trackId: string;
  onsetMs: number;
  durationMs: number;
  onsetTick: number;
  durationTick: number;
  pitchMidi: number | null;
  pitchContour: PitchContourPoint[];
  velocity: number;
  articulations: Articulation[];
  reviewStatus: ReviewStatus;
  confidence: number;
}

export interface InstrumentProfile {
  instrumentKind: InstrumentKind;
  stringCount: number;
  fretCount: number;
  tuningPitches: number[];
  capoFret: number;
  preferredPositionRange: [number, number] | null;
  openStringPreference: number;
}

export interface FingeringAssignment {
  eventId: string;
  stringIndex: number;
  fret: number;
  finger: number | null;
  source: FingeringSource;
  confidence: number;
}

export interface FingeringLayer {
  layerId: string;
  trackId: string;
  mode: TabGenerationMode;
  assignments: Record<string, FingeringAssignment>;
}

export interface Track {
  trackId: string;
  name: string;
  linkedStemId: string | null;
  instrumentProfile: InstrumentProfile;
  activeGenerationMode: TabGenerationMode;
  events: MusicalEvent[];
  fingeringLayers: Record<TabGenerationMode, FingeringLayer>;
}

export interface HypothesisCandidate {
  candidateId: string;
  label: string;
  payload: Record<string, unknown>;
  confidence: number;
  source: HypothesisSource;
}

export interface TranscriptionHypothesis {
  hypothesisId: string;
  targetType: HypothesisTargetType;
  targetId: string;
  selectedCandidateId: string | null;
  candidates: HypothesisCandidate[];
}

export interface UserConstraint {
  constraintId: string;
  scope: ConstraintScope;
  constraintType: ConstraintType;
  targetId: string | null;
  startMs: number | null;
  endMs: number | null;
  payload: Record<string, unknown>;
  isActive: boolean;
}

export interface EditOperation {
  operationId: string;
  timestamp: string;
  actionType: string;
  description: string;
  beforeSnapshot: Record<string, unknown>;
  afterSnapshot: Record<string, unknown>;
}

export interface StemMixState {
  gain: number;
  muted: boolean;
  solo: boolean;
}

export interface PracticeState {
  loopEnabled: boolean;
  loopStartMs: number;
  loopEndMs: number;
  playbackRate: number;
  transposeSemitones: number;
  metronomeEnabled: boolean;
  countInBeats: number;
  tabSynthGain: number;
  tabSynthMuted: boolean;
  stemMix: Record<string, StemMixState>;
}

export interface Project {
  projectId: string;
  schemaVersion: number;
  title: string;
  artist: string;
  notes: string;
  createdAt: string;
  updatedAt: string;
  trainingDataConsent: boolean;
  mediaAsset: MediaAsset;
  stems: AudioStem[];
  timelineSync: TimelineSync;
  tracks: Track[];
  hypotheses: TranscriptionHypothesis[];
  constraints: UserConstraint[];
  editHistory: EditOperation[];
  practiceState: PracticeState;
  analysisMetadata?: AnalysisMetadata | null;
}

export interface StageResult {
  status: JobStatus;
  durationMs: number | null;
  engineName: string | null;
  fallbackUsed?: boolean;
  fallbackReason?: string | null;
}

export interface AnalysisJob {
  jobId: string;
  projectId: string;
  status: JobStatus;
  currentStage: AnalysisStage;
  progress: number;
  message: string;
  warnings: string[];
  error: string | null;
  stageResults: Record<string, StageResult>;
  requestedBackends?: Record<string, string>;
  activeBackends?: Record<string, string>;
  fallbackUsed?: boolean;
  fallbackReasons?: string[];
}

export interface Capabilities {
  demucs: boolean;
  basicPitch: boolean;
  librosa: boolean;
  ytDlp: boolean;
  ffmpeg: boolean;
}

export interface TranscriptionBackendHealth {
  backend: string;
  packageAvailable: boolean;
  onnxModelReady: boolean;
  modelLoaded: boolean;
  inferenceVerified: boolean;
  modelPath: string | null;
  device: string;
  reason: string | null;
}

export interface SeparationBackendHealth {
  backend: string;
  packageAvailable: boolean;
  modelReady: boolean;
  inferenceVerified: boolean;
  device: string;
  reason: string | null;
}

export interface RhythmBackendHealth {
  backend: string;
  packageAvailable: boolean;
  reason: string | null;
}

export interface MlRuntimeHealth {
  device: string;
  onnxRuntimeAvailable: boolean;
  onnxProviders: string[];
  defaultTranscriptionBackend: TranscriptionBackend;
  defaultSeparationBackend: SeparationBackend;
  transcription: TranscriptionBackendHealth;
  separation: SeparationBackendHealth;
  rhythm: RhythmBackendHealth;
}

export interface HealthResponse {
  status: 'ok';
  version: string;
  capabilities: Capabilities;
  mlRuntime?: MlRuntimeHealth;
}

export interface ProjectSummary {
  projectId: string;
  title: string;
  artist: string;
  durationMs: number;
  sourceType: SourceType;
  updatedAt: string;
  trackCount: number;
}

export interface ProjectListResponse {
  projects: ProjectSummary[];
}

export interface ProjectJobResponse {
  project: Project;
  job: AnalysisJob;
}

export interface RecomputeFingeringRequest {
  instrumentProfile?: InstrumentProfile;
  mode?: TabGenerationMode;
  constraints?: UserConstraint[];
}

export interface RecomputeFingeringResponse {
  track: Track;
  fingeringLayer: FingeringLayer;
}

export interface AdjustBeatGridRequest {
  tempoMultiplier?: number;
  firstBeatOffsetMs?: number;
  timeSignature?: { numerator: number; denominator: number };
}

export interface AdjustBeatGridResponse {
  timelineSync: TimelineSync;
  tracks: Track[];
}

export interface ImportFileFields {
  title?: string;
  artist?: string;
  instrumentKind?: InstrumentKind;
  stringCount?: number;
  transcriptionBackend?: TranscriptionBackend;
  separationBackend?: SeparationBackend;
}

export interface ImportYouTubeRequest {
  url: string;
  title?: string;
  artist?: string;
  instrumentKind?: InstrumentKind;
  stringCount?: number;
  transcriptionBackend?: TranscriptionBackend;
  separationBackend?: SeparationBackend;
}

export interface CreateDemoRequest {
  title?: string;
  instrumentKind?: InstrumentKind;
  transcriptionBackend?: TranscriptionBackend;
  separationBackend?: SeparationBackend;
}

export interface PeaksResponse {
  stemId: string;
  durationMs: number;
  buckets: number;
  peaks: number[];
}

export interface SpectrogramResponse {
  stemId: string;
  durationMs: number;
  minFreqHz: number;
  maxFreqHz: number;
  frames: number;
  bins: number;
  magnitudes: number[][];
}

export interface ExportAudioRequest {
  mode: ExportAudioMode;
  stemId?: string;
  stemGains?: Record<string, number>;
  format: ExportAudioFormat;
}

export interface DeleteProjectResponse {
  deleted: boolean;
  projectId: string;
}

export const SCHEMA_VERSION = 1;

export const ANALYSIS_STAGES: readonly AnalysisStage[] = [
  'Ingest',
  'StemSeparation',
  'RhythmAndStructure',
  'NoteTranscription',
  'FingeringOptimization',
  'Completed',
];

export const TAB_GENERATION_MODES: readonly TabGenerationMode[] = [
  'OriginalReproduction',
  'OptimizedFingering',
  'Simplified',
];

export const ARTICULATIONS: readonly Articulation[] = [
  'Bend',
  'Vibrato',
  'HammerOn',
  'PullOff',
  'Slide',
  'Tap',
  'Harmonic',
  'PalmMute',
  'DeadNote',
  'TremoloPicking',
  'WhammyBar',
];

export const STEM_ROLES: readonly StemRole[] = [
  'FullMix',
  'Guitar',
  'GuitarLead',
  'GuitarRhythm',
  'Bass',
  'Drums',
  'Vocals',
  'Other',
  'BackingNoGuitar',
];
