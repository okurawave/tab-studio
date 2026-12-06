import { create } from 'zustand';
import {
  adjustBeatGrid as adjustBeatGridRequest,
  ApiError,
  cancelJob as cancelJobRequest,
  createDemoProject,
  deleteProject as deleteProjectRequest,
  exportAudio as exportAudioRequest,
  exportGp5,
  exportMidi as exportMidiRequest,
  exportProjectJson,
  fetchHealth,
  fetchPeaks,
  fetchSpectrogram,
  getProject,
  importProjectFile,
  importYouTube as importYouTubeRequest,
  listProjects,
  recomputeFingering,
  saveProject as saveProjectRequest,
  stemAudioUrl,
  subscribeJobEvents,
  triggerDownload,
  type JobSubscription,
} from '../api/client';
import { getAudioEngine } from '../audio/AudioEngine';
import { recallStemBuffer, rememberMediaUrl, rememberStemBuffer } from '../audio/bufferCache';
import { renderTabPreviewWav } from '../audio/renderPreview';
import type {
  AdjustBeatGridRequest,
  AnalysisJob,
  AnalysisStage,
  Articulation,
  Capabilities,
  EditOperation,
  ExportAudioRequest,
  ImportFileFields,
  InstrumentKind,
  InstrumentProfile,
  MlRuntimeHealth,
  PeaksResponse,
  PracticeState,
  Project,
  ProjectSummary,
  SeparationBackend,
  SpectrogramResponse,
  StemMixState,
  TabGenerationMode,
  TranscriptionBackend,
  UiMode,
} from '../types/domain';
import { readCandidatePayload } from '../utils/hypothesis';
import { createId } from '../utils/ids';
import { midiBlob } from '../utils/midi';
import {
  clamp,
  clampPlaybackRate,
  clampTranspose,
  isGuitarRole,
  layoutMeasures,
  measureBeatAtMs,
  msToTick,
  ticksForDuration,
  type DurationKind,
  type StringShiftDirection,
} from '../utils/music';
import { analysisStageLabel } from '../utils/labels';
import { adjustProjectBeatGrid } from './beatGrid';
import { buildDemoProject, preferredTrackId, projectAtStage } from './demoProject';
import {
  addEventAt,
  addTrack as addTrackToProject,
  applyCandidate as applyCandidateToProject,
  changeEventFret,
  copyEventsToTrack,
  deleteEvents,
  deleteTrack as deleteTrackFromProject,
  duplicateTrack as duplicateTrackInProject,
  findEvent,
  moveEventsToTrack,
  patchInstrument,
  renameTrack as renameTrackInProject,
  retargetDuration,
  setEventRest,
  setGenerationMode as setTrackGenerationMode,
  shiftEventString,
  tieEvent,
  toggleEventArticulation,
  upsertConstraint,
} from './edits';
import { applyHistory, captureHistory, historyToSnapshot, type HistorySlice } from './history';
import { integrateServerBeatGrid, integrateServerFingering } from './invariants';
import { deleteLocalProject, readLocalIndex, readLocalProject, writeLocalProject } from './localProjects';
import { buildManualProject } from './manualProject';
import { buildPeaksMap, buildSpectrogramMap } from './mediaSynth';
import { ensureStemMix } from './practice';

export type TimelineView = 'waveform' | 'spectrogram' | 'both';
export type TransportCommand = 'play' | 'pause' | 'stop';
export type SaveStatus = 'idle' | 'saving' | 'saved' | 'error' | 'offline';

interface StudioData {
  backendOnline: boolean;
  capabilities: Capabilities | null;
  mlRuntime: MlRuntimeHealth | null;
  backendVersion: string | null;
  projectList: ProjectSummary[];
  project: Project | null;
  job: AnalysisJob | null;
  uiMode: UiMode;
  selectedTrackId: string | null;
  selectedEventId: string | null;
  selectedEventIds: string[];
  cursorStringIndex: number;
  cursorTick: number;
  fretBuffer: string;
  playheadMs: number;
  isPlaying: boolean;
  seekSerial: number;
  transportSerial: number;
  transportCommand: TransportCommand;
  confidenceHighlight: boolean;
  confidenceThreshold: number;
  timelineView: TimelineView;
  visibleStemId: string | null;
  videoCollapsed: boolean;
  exportOpen: boolean;
  helpOpen: boolean;
  undoStack: EditOperation[];
  redoStack: EditOperation[];
  dirty: boolean;
  saveStatus: SaveStatus;
  lastError: string | null;
  peaksByStem: Record<string, PeaksResponse>;
  spectrogramByStem: Record<string, SpectrogramResponse>;
  demoDelayMs: number;
}

interface StudioActions {
  reset: () => void;
  bootstrap: () => Promise<void>;
  hydrate: (project: Project, trackId?: string | null) => void;
  loadDemo: (
    instrumentKind?: InstrumentKind,
    backends?: { transcriptionBackend?: TranscriptionBackend; separationBackend?: SeparationBackend },
  ) => Promise<void>;
  openProject: (projectId: string) => Promise<void>;
  importLocalFile: (file: File, fields: ImportFileFields) => Promise<void>;
  importYouTube: (url: string, fields: ImportFileFields) => Promise<void>;
  closeProject: () => Promise<void>;
  saveProject: () => Promise<void>;
  deleteListedProject: (projectId: string) => Promise<void>;
  setTitle: (title: string) => void;
  setArtist: (artist: string) => void;
  setNotes: (notes: string) => void;
  setUiMode: (mode: UiMode) => void;
  toggleUiMode: () => void;
  togglePlayback: () => void;
  stopPlayback: () => void;
  requestSeek: (ms: number) => void;
  setPlayheadFromEngine: (ms: number) => void;
  setPlaying: (playing: boolean) => void;
  setPlaybackRate: (rate: number) => void;
  nudgePlaybackRate: (delta: number) => void;
  setTranspose: (semitones: number) => void;
  nudgeTranspose: (delta: number) => void;
  toggleLoop: () => void;
  setLoopRange: (startMs: number, endMs: number) => void;
  setLoopPoint: (which: 'a' | 'b') => void;
  returnToLoop: () => void;
  setMetronome: (enabled: boolean) => void;
  setCountInBeats: (beats: number) => void;
  setTabSynth: (patch: Partial<Pick<PracticeState, 'tabSynthGain' | 'tabSynthMuted'>>) => void;
  setStemMix: (stemId: string, patch: Partial<StemMixState>) => void;
  toggleStemMute: (stemId: string) => void;
  toggleStemSolo: (stemId: string) => void;
  applyBackingNoGuitar: () => void;
  toggleGuitarMute: () => void;
  toggleGuitarSolo: () => void;
  selectTrack: (trackId: string) => void;
  selectEvent: (eventId: string | null, mode?: 'replace' | 'toggle' | 'range') => void;
  moveCursor: (direction: 'left' | 'right' | 'up' | 'down') => void;
  inputFretDigit: (digit: number) => void;
  commitFretBuffer: () => void;
  changeFret: (eventId: string, displayedFret: number) => void;
  shiftSelectedString: (direction: StringShiftDirection) => void;
  setDurationKind: (kind: DurationKind) => void;
  toggleDotted: () => void;
  toggleTriplet: () => void;
  toggleArticulation: (articulation: Articulation) => void;
  toggleRest: () => void;
  tieSelected: () => void;
  deleteSelected: () => void;
  jumpToNextLowConfidence: () => void;
  jumpMeasure: (direction: 1 | -1) => void;
  setConfidenceHighlight: (enabled: boolean) => void;
  setConfidenceThreshold: (threshold: number) => void;
  addTrack: (kind?: InstrumentKind) => void;
  deleteTrack: (trackId: string) => void;
  duplicateTrack: (trackId: string) => void;
  renameTrack: (trackId: string, name: string) => void;
  updateInstrument: (trackId: string, patch: Partial<InstrumentProfile>) => Promise<void>;
  setGenerationMode: (trackId: string, mode: TabGenerationMode) => void;
  applyCandidate: (hypothesisId: string, candidateId: string) => Promise<void>;
  adjustBeatGrid: (request: AdjustBeatGridRequest, lock?: { hypothesisId: string; candidateId: string; bpm: number }) => Promise<void>;
  copySelectionToTrack: (targetTrackId: string) => void;
  moveSelectionToTrack: (targetTrackId: string) => void;
  undo: () => void;
  redo: () => void;
  cancelJob: () => Promise<void>;
  setTimelineView: (view: TimelineView) => void;
  setVisibleStem: (stemId: string) => void;
  setVideoCollapsed: (collapsed: boolean) => void;
  setExportOpen: (open: boolean) => void;
  setHelpOpen: (open: boolean) => void;
  dismissError: () => void;
  exportGp5File: () => Promise<void>;
  exportMidiFile: () => Promise<void>;
  exportAudioFile: (request: ExportAudioRequest) => Promise<void>;
  exportJsonFile: () => Promise<void>;
}

export type StudioState = StudioData & StudioActions;

let demoToken = 0;
let fretTimer: ReturnType<typeof setTimeout> | null = null;
let saveTimer: ReturnType<typeof setTimeout> | null = null;
let jobSubscription: JobSubscription | null = null;
let editRevision = 0;

function freshData(): StudioData {
  return {
    backendOnline: false,
    capabilities: null,
    mlRuntime: null,
    backendVersion: null,
    projectList: [],
    project: null,
    job: null,
    uiMode: 'edit',
    selectedTrackId: null,
    selectedEventId: null,
    selectedEventIds: [],
    cursorStringIndex: 1,
    cursorTick: 0,
    fretBuffer: '',
    playheadMs: 0,
    isPlaying: false,
    seekSerial: 0,
    transportSerial: 0,
    transportCommand: 'pause',
    confidenceHighlight: true,
    confidenceThreshold: 0.75,
    timelineView: 'waveform',
    visibleStemId: null,
    videoCollapsed: false,
    exportOpen: false,
    helpOpen: false,
    undoStack: [],
    redoStack: [],
    dirty: false,
    saveStatus: 'idle',
    lastError: null,
    peaksByStem: {},
    spectrogramByStem: {},
    demoDelayMs: import.meta.env.MODE === 'test' ? 0 : 420,
  };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function errorText(error: unknown, fallback: string): string {
  if (error instanceof ApiError && error.message) {
    return error.message;
  }
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return fallback;
}

function fileSlug(title: string): string {
  const trimmed = title.trim() || 'tabstudio';
  return trimmed.replace(/[\\/:*?"<>|]+/g, '-').slice(0, 80);
}

function deliveredAudioFormat(contentType: string, filename: string, requested: 'wav' | 'mp3'): 'wav' | 'mp3' {
  const lowered = `${contentType} ${filename}`.toLowerCase();
  if (lowered.includes('mpeg') || lowered.includes('mp3')) {
    return 'mp3';
  }
  if (lowered.includes('wav')) {
    return 'wav';
  }
  return requested;
}

function mp3FallbackNotice(delivered: string): string {
  return `MP3 をエンコードできなかったため、${delivered.toUpperCase()} に切り替えて書き出しました。`;
}

function sameHistory(left: Project, right: Project): boolean {
  return JSON.stringify(captureHistory(left)) === JSON.stringify(captureHistory(right));
}

function stageProgress(stage: AnalysisStage): number {
  switch (stage) {
    case 'Ingest':
      return 0.16;
    case 'StemSeparation':
      return 0.38;
    case 'RhythmAndStructure':
      return 0.58;
    case 'NoteTranscription':
      return 0.76;
    case 'FingeringOptimization':
      return 0.92;
    case 'Completed':
      return 1;
    default: {
      const _exhaustive: never = stage;
      return _exhaustive;
    }
  }
}

function localJob(projectId: string, stage: AnalysisStage, status: AnalysisJob['status']): AnalysisJob {
  const order: AnalysisStage[] = [
    'Ingest',
    'StemSeparation',
    'RhythmAndStructure',
    'NoteTranscription',
    'FingeringOptimization',
    'Completed',
  ];
  const index = order.indexOf(stage);
  const stageResults: AnalysisJob['stageResults'] = {};
  order.forEach((name, stageIndex) => {
    if (status === 'Completed' || stageIndex < index) {
      stageResults[name] = { status: 'Completed', durationMs: 0, engineName: 'offline-demo' };
    } else if (name === stage && (status === 'Running' || status === 'Queued')) {
      stageResults[name] = { status, durationMs: null, engineName: 'offline-demo' };
    }
  });
  return {
    jobId: 'job_local_demo',
    projectId,
    status,
    currentStage: stage,
    progress: stageProgress(stage),
    message: status === 'Cancelled' ? 'キャンセルしました' : analysisStageLabel(stage),
    warnings: ['バックエンド未接続のため、ローカルのデモ解析を表示しています'],
    error: null,
    stageResults,
  };
}

function clearFretTimer(): void {
  if (fretTimer) {
    clearTimeout(fretTimer);
    fretTimer = null;
  }
}

export const useStudioStore = create<StudioState>((set, get) => {
  const queueSave = (): void => {
    editRevision += 1;
    if (import.meta.env.MODE === 'test') {
      return;
    }
    if (saveTimer) {
      clearTimeout(saveTimer);
    }
    saveTimer = setTimeout(() => {
      saveTimer = null;
      void get().saveProject();
    }, 800);
  };

  const placeFret = (displayedFret: number): void => {
    const eventId = get().selectedEventId;
    if (eventId) {
      get().changeFret(eventId, displayedFret);
      return;
    }
    const trackId = get().selectedTrackId;
    if (!trackId) {
      return;
    }
    commit('addNote', '音符を追加', (project) => addEventAt(project, trackId, get().cursorStringIndex, displayedFret, get().cursorTick));
  };

  const selectionPatch = (
    project: Project,
    trackId: string | null,
    eventId: string | null,
    eventIds: string[],
    cursorString: number,
    cursorTick: number,
  ): Pick<StudioData, 'selectedTrackId' | 'selectedEventId' | 'selectedEventIds' | 'cursorStringIndex' | 'cursorTick'> => {
    const track = project.tracks.find((item) => item.trackId === trackId) ?? project.tracks[0] ?? null;
    const event = track?.events.find((item) => item.eventId === eventId) ?? null;
    const assignment = track && event ? track.fingeringLayers[track.activeGenerationMode]?.assignments[event.eventId] : undefined;
    const ids = eventIds.filter((id) => track?.events.some((item) => item.eventId === id));
    return {
      selectedTrackId: track?.trackId ?? null,
      selectedEventId: event?.eventId ?? null,
      selectedEventIds: event ? (ids.length > 0 ? ids : [event.eventId]) : [],
      cursorStringIndex: assignment?.stringIndex ?? cursorString,
      cursorTick: event?.onsetTick ?? cursorTick,
    };
  };

  const publishProject = (project: Project, trackId?: string | null): void => {
    const prepared: Project = {
      ...project,
      practiceState: ensureStemMix(project.practiceState, project.stems),
    };
    const current = get();
    const patch = selectionPatch(
      prepared,
      trackId === undefined ? current.selectedTrackId : trackId,
      current.selectedEventId,
      current.selectedEventIds,
      current.cursorStringIndex,
      current.cursorTick,
    );
    set({
      project: prepared,
      ...patch,
      peaksByStem: buildPeaksMap(prepared),
      spectrogramByStem: buildSpectrogramMap(prepared),
      visibleStemId:
        prepared.stems.find((stem) => stem.stemId === current.visibleStemId)?.stemId ??
        prepared.stems.find((stem) => stem.role === 'Guitar')?.stemId ??
        prepared.stems[0]?.stemId ??
        null,
    });
  };

  const commitPrepared = (source: Project, before: HistorySlice, next: Project, actionType: string, description: string): void => {
    const operation: EditOperation = {
      operationId: createId('op'),
      timestamp: new Date().toISOString(),
      actionType,
      description,
      beforeSnapshot: historyToSnapshot(before),
      afterSnapshot: historyToSnapshot(captureHistory(next)),
    };
    const previousIds = new Set(source.tracks.flatMap((track) => track.events.map((event) => event.eventId)));
    const created = next.tracks.flatMap((track) => track.events).find((event) => !previousIds.has(event.eventId));
    const project: Project = {
      ...next,
      practiceState: ensureStemMix(next.practiceState, next.stems),
      editHistory: [...source.editHistory, operation],
      updatedAt: operation.timestamp,
    };
    const current = get();
    set({
      project,
      undoStack: [...current.undoStack, operation],
      redoStack: [],
      dirty: true,
      saveStatus: 'idle',
      ...selectionPatch(
        project,
        current.selectedTrackId,
        created?.eventId ?? current.selectedEventId,
        current.selectedEventIds,
        current.cursorStringIndex,
        current.cursorTick,
      ),
    });
    queueSave();
  };

  const finishServerMerge = (
    projectId: string,
    revisionAfter: number,
    undoAnchor: number,
    merge: (latest: Project, localProgressed: boolean) => Project | null,
    actionType: string,
    description: string,
  ): void => {
    const latest = get().project;
    if (!latest || latest.projectId !== projectId || get().undoStack.length < undoAnchor) {
      return;
    }
    const merged = merge(latest, editRevision !== revisionAfter);
    if (!merged || merged.projectId !== projectId || sameHistory(latest, merged)) {
      return;
    }
    commitPrepared(latest, captureHistory(latest), merged, actionType, description);
  };

  const flushDirtyProject = async (): Promise<boolean> => {
    if (!get().dirty) {
      return true;
    }
    await get().saveProject();
    if (!get().dirty && get().saveStatus === 'saved') {
      return true;
    }
    if (get().saveStatus === 'error') {
      const reason = get().lastError;
      set({
        lastError: reason
          ? `${reason} 書き出しは中止しました。`
          : '未保存の編集を保存できなかったため、書き出しを中止しました。',
      });
      return false;
    }
    set({ lastError: '未保存の編集をサーバーに保存できなかったため、書き出しを中止しました。' });
    return false;
  };

  const commit = (actionType: string, description: string, recipe: (project: Project) => Project | null): boolean => {
    const current = get().project;
    if (!current) {
      return false;
    }
    const before = captureHistory(current);
    const next = recipe(current);
    if (!next) {
      return false;
    }
    commitPrepared(current, before, next, actionType, description);
    return true;
  };

  const patchPractice = (partial: Partial<PracticeState>): void => {
    const project = get().project;
    if (!project) {
      return;
    }
    set({
      project: {
        ...project,
        practiceState: { ...project.practiceState, ...partial },
        updatedAt: new Date().toISOString(),
      },
      dirty: true,
      saveStatus: 'idle',
    });
    queueSave();
  };

  const watchJob = (projectId: string, jobId: string): void => {
    jobSubscription?.close();
    jobSubscription = subscribeJobEvents(
      projectId,
      jobId,
      (job) => {
        set({ job });
        void getProject(projectId)
          .then((project) => {
            if (get().project?.projectId !== projectId) {
              return;
            }
            // Keep unsaved note edits, but still cache stems that were not ready at open.
            if (!get().dirty) {
              publishProject(project);
              void loadVisualization(project);
            }
            void preloadStems(project);
          })
          .catch(() => undefined);
      },
      (message) => set({ lastError: message }),
    );
  };

  const preloadStems = async (project: Project): Promise<void> => {
    const context = getAudioEngine().peekContext();
    if (!context) {
      return;
    }
    await Promise.all(
      project.stems.map(async (stem) => {
        if (!stem.ready || recallStemBuffer(stem.stemId)) {
          return;
        }
        try {
          const response = await fetch(stemAudioUrl(project.projectId, stem.stemId));
          if (!response.ok) {
            return;
          }
          const audio = await context.decodeAudioData(await response.arrayBuffer());
          rememberStemBuffer(stem.stemId, audio);
        } catch {
          // Stem audio can arrive later in the analysis job.
        }
      }),
    );
  };

  let visualizationToken = 0;

  const loadVisualization = async (project: Project): Promise<void> => {
    const token = (visualizationToken += 1);
    if (!get().backendOnline) {
      if (token !== visualizationToken) {
        return;
      }
      set({ peaksByStem: buildPeaksMap(project), spectrogramByStem: buildSpectrogramMap(project) });
      return;
    }
    const peaksByStem: Record<string, PeaksResponse> = {};
    const spectrogramByStem: Record<string, SpectrogramResponse> = {};
    await Promise.all(
      project.stems.map(async (stem) => {
        try {
          peaksByStem[stem.stemId] = await fetchPeaks(project.projectId, stem.stemId);
        } catch {
          peaksByStem[stem.stemId] = buildPeaksMap(project)[stem.stemId] ?? {
            stemId: stem.stemId,
            durationMs: project.mediaAsset.durationMs,
            buckets: 1,
            peaks: [0],
          };
        }
        try {
          spectrogramByStem[stem.stemId] = await fetchSpectrogram(project.projectId, stem.stemId);
        } catch {
          const fallback = buildSpectrogramMap(project)[stem.stemId];
          if (fallback) {
            spectrogramByStem[stem.stemId] = fallback;
          }
        }
      }),
    );
    if (token === visualizationToken && get().project?.projectId === project.projectId) {
      set({ peaksByStem, spectrogramByStem });
    }
  };

  const adopt = (project: Project, job: AnalysisJob | null, trackId?: string | null): void => {
    publishProject(project, trackId);
    set({ job, dirty: false, saveStatus: 'saved' });
    writeLocalProject(get().project ?? project);
    set({ projectList: readLocalIndex() });
    void loadVisualization(project);
    void preloadStems(project);
    if (job && (job.status === 'Queued' || job.status === 'Running')) {
      watchJob(project.projectId, job.jobId);
    }
  };

  return {
    ...freshData(),
    reset: () => {
      demoToken += 1;
      jobSubscription?.close();
      jobSubscription = null;
      clearFretTimer();
      set({ ...freshData(), projectList: readLocalIndex() });
    },
    bootstrap: async () => {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 1200);
      try {
        const health = await fetchHealth(controller.signal);
        const listed = await listProjects();
        set({
          backendOnline: true,
          capabilities: health.capabilities,
          mlRuntime: health.mlRuntime ?? null,
          backendVersion: health.version,
          projectList: listed.projects,
        });
      } catch {
        set({
          backendOnline: false,
          capabilities: null,
          mlRuntime: null,
          backendVersion: null,
          projectList: readLocalIndex(),
        });
      } finally {
        clearTimeout(timer);
      }
    },
    hydrate: (project, trackId) => {
      publishProject(project, trackId ?? project.tracks[0]?.trackId ?? null);
      set({
        job: null,
        undoStack: [],
        redoStack: [],
        dirty: false,
        playheadMs: 0,
        isPlaying: false,
        lastError: null,
        fretBuffer: '',
      });
    },
    loadDemo: async (instrumentKind, backends) => {
      if (get().backendOnline) {
        try {
          const response = await createDemoProject({
            title: 'デモ曲',
            instrumentKind,
            transcriptionBackend: backends?.transcriptionBackend,
            separationBackend: backends?.separationBackend,
          });
          adopt(response.project, response.job, preferredTrackId(response.project, instrumentKind));
          return;
        } catch (error) {
          set({
            backendOnline: false,
            lastError: `${errorText(error, 'デモを作成できませんでした')} オフラインデモを開きます。`,
          });
        }
      }
      const token = (demoToken += 1);
      jobSubscription?.close();
      const full = buildDemoProject();
      const stages: AnalysisStage[] = [
        'Ingest',
        'StemSeparation',
        'RhythmAndStructure',
        'NoteTranscription',
        'FingeringOptimization',
        'Completed',
      ];
      for (const stage of stages) {
        if (token !== demoToken) {
          return;
        }
        const partial = structuredClone(projectAtStage(full, stage));
        const running = stage === 'Completed' ? 'Completed' : 'Running';
        publishProject(partial, preferredTrackId(partial, instrumentKind));
        set({ job: localJob(full.projectId, stage, running), dirty: false });
        if (stage !== 'Completed') {
          await sleep(get().demoDelayMs);
        }
      }
      if (token !== demoToken) {
        return;
      }
      const done = structuredClone(full);
      publishProject(done, preferredTrackId(done, instrumentKind));
      set({
        job: { ...localJob(done.projectId, 'Completed', 'Completed'), message: 'デモの準備ができました' },
        dirty: true,
      });
      writeLocalProject(done);
      set({ projectList: readLocalIndex() });
    },
    openProject: async (projectId) => {
      if (get().backendOnline) {
        try {
          adopt(await getProject(projectId), null);
          return;
        } catch (error) {
          const local = readLocalProject(projectId);
          if (local) {
            get().hydrate(local);
            set({ lastError: 'サーバーから開けなかったため、この端末の保存データを開きました' });
            return;
          }
          set({ lastError: errorText(error, 'プロジェクトを開けませんでした') });
          return;
        }
      }
      const local = readLocalProject(projectId);
      if (!local) {
        set({ lastError: '保存されたプロジェクトが見つかりません' });
        return;
      }
      get().hydrate(local);
    },
    importLocalFile: async (file, fields) => {
      if (get().backendOnline) {
        try {
          const response = await importProjectFile(file, fields);
          adopt(response.project, response.job, preferredTrackId(response.project, fields.instrumentKind));
          return;
        } catch (error) {
          set({ lastError: `${errorText(error, 'ファイルを解析できませんでした')} ローカルの手編集プロジェクトを作成します。` });
        }
      }
      const video = file.type.startsWith('video') || /\.(mp4|webm|mov|mkv)$/i.test(file.name);
      let durationMs = 30000;
      let sampleRate = 44100;
      let videoMeta: Project['mediaAsset']['videoMeta'] = null;
      const url = URL.createObjectURL(file);
      if (!video) {
        try {
          const context = getAudioEngine().peekContext();
          if (context) {
            const audio = await context.decodeAudioData(await file.arrayBuffer());
            durationMs = Math.max(1000, audio.duration * 1000);
            sampleRate = audio.sampleRate;
            const project = buildManualProject({
              title: fields.title || file.name,
              artist: fields.artist || '',
              filename: file.name,
              sourceType: 'AudioFile',
              sourceUriOrPath: file.name,
              durationMs,
              sampleRate,
              hasVideoTrack: false,
              videoMeta: null,
              instrumentKind: fields.instrumentKind ?? 'Guitar',
              stringCount: fields.stringCount ?? (fields.instrumentKind === 'Bass' ? 4 : 6),
            });
            const stemId = project.stems[0]?.stemId;
            if (stemId) {
              rememberStemBuffer(stemId, audio);
            }
            get().hydrate(project);
            set({ dirty: true, lastError: null });
            writeLocalProject(project);
            set({ projectList: readLocalIndex() });
            return;
          }
        } catch {
          durationMs = 30000;
        }
      }
      const project = buildManualProject({
        title: fields.title || file.name,
        artist: fields.artist || '',
        filename: file.name,
        sourceType: video ? 'VideoFile' : 'AudioFile',
        sourceUriOrPath: file.name,
        durationMs,
        sampleRate,
        hasVideoTrack: video,
        videoMeta,
        instrumentKind: fields.instrumentKind ?? 'Guitar',
        stringCount: fields.stringCount ?? (fields.instrumentKind === 'Bass' ? 4 : 6),
      });
      rememberMediaUrl(project.projectId, url);
      get().hydrate(project);
      set({ dirty: true });
      writeLocalProject(project);
      set({ projectList: readLocalIndex() });
    },
    importYouTube: async (url, fields) => {
      const trimmed = url.trim();
      if (!trimmed) {
        set({ lastError: 'YouTube URL を入力してください' });
        return;
      }
      if (!get().backendOnline) {
        set({
          lastError: 'YouTube の取り込みにはバックエンド（yt-dlp）が必要です。音声ファイルかデモ曲を使ってください。',
        });
        return;
      }
      try {
        const response = await importYouTubeRequest({
          url: trimmed,
          title: fields.title,
          artist: fields.artist,
          instrumentKind: fields.instrumentKind,
          stringCount: fields.stringCount,
          transcriptionBackend: fields.transcriptionBackend,
          separationBackend: fields.separationBackend,
        });
        adopt(response.project, response.job, preferredTrackId(response.project, fields.instrumentKind));
      } catch (error) {
        set({ lastError: errorText(error, 'YouTube を取り込めませんでした') });
      }
    },
    closeProject: async () => {
      if (get().dirty) {
        await get().saveProject();
      }
      jobSubscription?.close();
      set({ project: null, job: null, isPlaying: false, selectedEventId: null, selectedEventIds: [] });
    },
    saveProject: async () => {
      const project = get().project;
      if (!project) {
        return;
      }
      if (saveTimer) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }
      const revision = editRevision;
      const projectId = project.projectId;
      set({ saveStatus: 'saving' });
      writeLocalProject(project);
      const keepNewerEdits = (): void => {
        const current = get().project;
        if (!current || current.projectId !== projectId) {
          return;
        }
        writeLocalProject(current);
        set({ saveStatus: 'idle' });
        if (!saveTimer) {
          queueSave();
        }
      };
      if (!get().backendOnline) {
        if (editRevision === revision) {
          set({ saveStatus: 'offline', dirty: false, projectList: readLocalIndex() });
        } else {
          keepNewerEdits();
        }
        return;
      }
      try {
        const saved = await saveProjectRequest(project);
        if (editRevision !== revision || get().project?.projectId !== projectId) {
          keepNewerEdits();
          return;
        }
        writeLocalProject(saved);
        set({ project: saved, saveStatus: 'saved', dirty: false, projectList: readLocalIndex() });
      } catch (error) {
        set({
          saveStatus: 'error',
          projectList: readLocalIndex(),
          lastError: `${errorText(error, '保存に失敗しました')} この端末には残しています。`,
        });
      }
    },
    deleteListedProject: async (projectId) => {
      if (get().backendOnline) {
        try {
          await deleteProjectRequest(projectId);
        } catch (error) {
          set({ lastError: errorText(error, 'プロジェクトを削除できませんでした') });
        }
      }
      deleteLocalProject(projectId);
      if (get().project?.projectId === projectId) {
        set({ project: null, job: null });
      }
      set({ projectList: get().backendOnline ? (await listProjects().catch(() => ({ projects: readLocalIndex() }))).projects : readLocalIndex() });
    },
    setTitle: (title) => {
      const project = get().project;
      if (!project) {
        return;
      }
      set({ project: { ...project, title, updatedAt: new Date().toISOString() }, dirty: true });
      queueSave();
    },
    setArtist: (artist) => {
      const project = get().project;
      if (!project) {
        return;
      }
      set({ project: { ...project, artist, updatedAt: new Date().toISOString() }, dirty: true });
      queueSave();
    },
    setNotes: (notes) => {
      const project = get().project;
      if (!project) {
        return;
      }
      set({ project: { ...project, notes, updatedAt: new Date().toISOString() }, dirty: true });
      queueSave();
    },
    setUiMode: (mode) => set({ uiMode: mode }),
    toggleUiMode: () => set({ uiMode: get().uiMode === 'edit' ? 'practice' : 'edit' }),
    togglePlayback: () => {
      set({
        transportSerial: get().transportSerial + 1,
        transportCommand: get().isPlaying ? 'pause' : 'play',
      });
    },
    stopPlayback: () => {
      set({
        transportSerial: get().transportSerial + 1,
        transportCommand: 'stop',
        playheadMs: 0,
        seekSerial: get().seekSerial + 1,
      });
    },
    requestSeek: (ms) => {
      const duration = get().project?.mediaAsset.durationMs ?? ms;
      set({ playheadMs: clamp(ms, 0, Math.max(0, duration)), seekSerial: get().seekSerial + 1 });
    },
    setPlayheadFromEngine: (ms) => {
      if (Math.abs(ms - get().playheadMs) < 16) {
        return;
      }
      set({ playheadMs: ms });
    },
    setPlaying: (playing) => {
      if (get().isPlaying === playing) {
        return;
      }
      set({ isPlaying: playing });
    },
    setPlaybackRate: (rate) => patchPractice({ playbackRate: clampPlaybackRate(rate) }),
    nudgePlaybackRate: (delta) => patchPractice({ playbackRate: clampPlaybackRate((get().project?.practiceState.playbackRate ?? 1) + delta) }),
    setTranspose: (semitones) => patchPractice({ transposeSemitones: clampTranspose(semitones) }),
    nudgeTranspose: (delta) =>
      patchPractice({ transposeSemitones: clampTranspose((get().project?.practiceState.transposeSemitones ?? 0) + delta) }),
    toggleLoop: () => {
      const enabled = get().project?.practiceState.loopEnabled ?? false;
      patchPractice({ loopEnabled: !enabled });
    },
    setLoopRange: (startMs, endMs) => {
      const duration = get().project?.mediaAsset.durationMs ?? Math.max(startMs, endMs);
      const start = clamp(Math.min(startMs, endMs), 0, duration);
      const end = clamp(Math.max(startMs, endMs), start + 40, duration);
      patchPractice({ loopStartMs: start, loopEndMs: end, loopEnabled: true });
    },
    setLoopPoint: (which) => {
      const project = get().project;
      if (!project) {
        return;
      }
      const ms = get().playheadMs;
      const practice = project.practiceState;
      if (which === 'a') {
        const end = Math.max(practice.loopEndMs, ms + 200);
        patchPractice({
          loopStartMs: ms,
          loopEndMs: Math.min(project.mediaAsset.durationMs, end),
          loopEnabled: true,
        });
        return;
      }
      const start = Math.min(practice.loopStartMs, Math.max(0, ms - 200));
      patchPractice({ loopStartMs: start, loopEndMs: Math.max(ms, start + 200), loopEnabled: true });
    },
    returnToLoop: () => {
      const practice = get().project?.practiceState;
      if (!practice) {
        return;
      }
      get().requestSeek(practice.loopEnabled ? practice.loopStartMs : 0);
    },
    setMetronome: (enabled) => patchPractice({ metronomeEnabled: enabled }),
    setCountInBeats: (beats) => patchPractice({ countInBeats: Math.max(0, Math.round(beats)) }),
    setTabSynth: (patch) => patchPractice(patch),
    setStemMix: (stemId, patch) => {
      const project = get().project;
      if (!project) {
        return;
      }
      const current = project.practiceState.stemMix[stemId] ?? { gain: 0.8, muted: false, solo: false };
      patchPractice({ stemMix: { ...project.practiceState.stemMix, [stemId]: { ...current, ...patch } } });
    },
    toggleStemMute: (stemId) => {
      const entry = get().project?.practiceState.stemMix[stemId];
      get().setStemMix(stemId, { muted: !entry?.muted });
    },
    toggleStemSolo: (stemId) => {
      const entry = get().project?.practiceState.stemMix[stemId];
      get().setStemMix(stemId, { solo: !entry?.solo, muted: false });
    },
    applyBackingNoGuitar: () => {
      const project = get().project;
      if (!project) {
        return;
      }
      const backing = project.stems.find((stem) => stem.role === 'BackingNoGuitar');
      const stemMix = { ...project.practiceState.stemMix };
      for (const stem of project.stems) {
        const current = stemMix[stem.stemId] ?? { gain: 0.8, muted: false, solo: false };
        if (backing) {
          stemMix[stem.stemId] = {
            ...current,
            muted: stem.stemId !== backing.stemId,
            solo: false,
            gain: stem.stemId === backing.stemId ? Math.max(current.gain, 0.85) : current.gain,
          };
        } else {
          stemMix[stem.stemId] = {
            ...current,
            solo: false,
            muted: stem.role === 'FullMix' || isGuitarRole(stem.role),
          };
        }
      }
      patchPractice({ stemMix, tabSynthMuted: false });
    },
    toggleGuitarMute: () => {
      const project = get().project;
      if (!project) {
        return;
      }
      const guitar = project.stems.filter((stem) => isGuitarRole(stem.role));
      const allMuted = guitar.length > 0 && guitar.every((stem) => project.practiceState.stemMix[stem.stemId]?.muted);
      const stemMix = { ...project.practiceState.stemMix };
      for (const stem of guitar) {
        const current = stemMix[stem.stemId] ?? { gain: 0.8, muted: false, solo: false };
        stemMix[stem.stemId] = { ...current, muted: !allMuted };
      }
      patchPractice({ stemMix });
    },
    toggleGuitarSolo: () => {
      const project = get().project;
      if (!project) {
        return;
      }
      const guitarIds = new Set(project.stems.filter((stem) => isGuitarRole(stem.role)).map((stem) => stem.stemId));
      const already = guitarIds.size > 0 && [...guitarIds].every((id) => project.practiceState.stemMix[id]?.solo);
      const stemMix = { ...project.practiceState.stemMix };
      for (const stem of project.stems) {
        const current = stemMix[stem.stemId] ?? { gain: 0.8, muted: false, solo: false };
        stemMix[stem.stemId] = {
          ...current,
          solo: already ? false : guitarIds.has(stem.stemId),
          muted: guitarIds.has(stem.stemId) ? false : current.muted,
        };
      }
      patchPractice({ stemMix });
    },
    selectTrack: (trackId) => {
      const track = get().project?.tracks.find((item) => item.trackId === trackId);
      if (!track) {
        return;
      }
      const event = track.events[0] ?? null;
      const assignment = event ? track.fingeringLayers[track.activeGenerationMode]?.assignments[event.eventId] : undefined;
      set({
        selectedTrackId: trackId,
        selectedEventId: event?.eventId ?? null,
        selectedEventIds: event ? [event.eventId] : [],
        cursorStringIndex: assignment?.stringIndex ?? 1,
        cursorTick: event?.onsetTick ?? 0,
        fretBuffer: '',
      });
    },
    selectEvent: (eventId, mode = 'replace') => {
      const project = get().project;
      if (!project || !eventId) {
        set({ selectedEventId: null, selectedEventIds: [], fretBuffer: '' });
        return;
      }
      const located = findEvent(project, eventId);
      if (!located) {
        return;
      }
      let ids = [eventId];
      if (mode === 'toggle') {
        ids = get().selectedEventIds.includes(eventId)
          ? get().selectedEventIds.filter((id) => id !== eventId)
          : [...get().selectedEventIds, eventId];
      } else if (mode === 'range') {
        const anchor = get().selectedEventId ?? eventId;
        const events = [...located.track.events].sort((a, b) => a.onsetTick - b.onsetTick);
        const start = events.findIndex((event) => event.eventId === anchor);
        const end = events.findIndex((event) => event.eventId === eventId);
        if (start >= 0 && end >= 0) {
          const [from, to] = start < end ? [start, end] : [end, start];
          ids = events.slice(from, to + 1).map((event) => event.eventId);
        }
      }
      const assignment = located.track.fingeringLayers[located.track.activeGenerationMode]?.assignments[eventId];
      set({
        selectedTrackId: located.track.trackId,
        selectedEventId: eventId,
        selectedEventIds: ids,
        cursorStringIndex: assignment?.stringIndex ?? get().cursorStringIndex,
        cursorTick: located.event.onsetTick,
        fretBuffer: '',
      });
    },
    moveCursor: (direction) => {
      const project = get().project;
      const track = project?.tracks.find((item) => item.trackId === get().selectedTrackId) ?? project?.tracks[0];
      if (!project || !track) {
        return;
      }
      const times = [...new Set(track.events.map((event) => event.onsetTick))].sort((a, b) => a - b);
      let tick = get().cursorTick;
      let stringIndex = get().cursorStringIndex;
      if (direction === 'left' || direction === 'right') {
        const step = project.timelineSync.ppq / 2;
        const endTick = Math.max(step, msToTick(project.mediaAsset.durationMs, project.timelineSync));
        if (direction === 'right') {
          tick = times.find((value) => value > tick + 0.5) ?? Math.min(endTick, tick + step);
        } else {
          tick = [...times].reverse().find((value) => value < tick - 0.5) ?? Math.max(0, tick - step);
        }
      } else if (direction === 'up') {
        stringIndex = Math.max(1, stringIndex - 1);
      } else {
        stringIndex = Math.min(track.instrumentProfile.stringCount, stringIndex + 1);
      }
      const event = track.events.find((item) => {
        const assignment = track.fingeringLayers[track.activeGenerationMode]?.assignments[item.eventId];
        return assignment?.stringIndex === stringIndex && Math.abs(item.onsetTick - tick) < 2;
      });
      set({
        cursorTick: tick,
        cursorStringIndex: stringIndex,
        selectedTrackId: track.trackId,
        selectedEventId: event?.eventId ?? null,
        selectedEventIds: event ? [event.eventId] : [],
        fretBuffer: '',
      });
    },
    inputFretDigit: (digit) => {
      const next = `${get().fretBuffer}${digit}`.slice(0, 2);
      const commitNow = next.length >= 2 || digit === 0 || digit >= 3;
      if (!commitNow) {
        set({ fretBuffer: next });
        clearFretTimer();
        fretTimer = setTimeout(() => get().commitFretBuffer(), 450);
        return;
      }
      clearFretTimer();
      set({ fretBuffer: '' });
      placeFret(Number(next));
    },
    commitFretBuffer: () => {
      const buffer = get().fretBuffer;
      if (!buffer) {
        return;
      }
      set({ fretBuffer: '' });
      placeFret(Number(buffer));
    },
    changeFret: (eventId, displayedFret) => {
      const ok = commit('changeFret', 'フレットを変更', (project) =>
        changeEventFret(project, eventId, displayedFret, get().cursorStringIndex),
      );
      if (!ok) {
        set({ lastError: 'そのフレットでは発音できません' });
      }
    },
    shiftSelectedString: (direction) => {
      const eventId = get().selectedEventId;
      if (!eventId) {
        return;
      }
      const ok = commit('shiftString', '同一音程の別弦へ移動', (project) => shiftEventString(project, eventId, direction));
      if (!ok) {
        set({ lastError: 'その方向には同じ音程の押弦位置がありません' });
      }
    },
    setDurationKind: (kind) => {
      const eventId = get().selectedEventId;
      const ppq = get().project?.timelineSync.ppq ?? 480;
      if (!eventId) {
        return;
      }
      commit('changeDuration', '音価を変更', (project) => retargetDuration(project, eventId, ticksForDuration(kind, ppq)));
    },
    toggleDotted: () => {
      const eventId = get().selectedEventId;
      const event = get().project && eventId ? findEvent(get().project as Project, eventId)?.event : null;
      if (!event) {
        return;
      }
      const dotted = [1, 2, 4, 8, 16, 32].some((divisor) => {
        const base = ((get().project?.timelineSync.ppq ?? 480) * 4) / divisor;
        return Math.abs(event.durationTick - Math.round(base * 1.5)) <= 1;
      });
      const ticks = dotted ? Math.max(1, Math.round(event.durationTick / 1.5)) : Math.round(event.durationTick * 1.5);
      commit('changeDuration', '付点を切り替え', (project) => retargetDuration(project, event.eventId, ticks));
    },
    toggleTriplet: () => {
      const eventId = get().selectedEventId;
      const event = get().project && eventId ? findEvent(get().project as Project, eventId)?.event : null;
      if (!event) {
        return;
      }
      const ppq = get().project?.timelineSync.ppq ?? 480;
      const triplet = [1, 2, 4, 8, 16, 32].some((divisor) => {
        const base = (ppq * 4) / divisor;
        return Math.abs(event.durationTick - Math.round((base * 2) / 3)) <= 1;
      });
      const ticks = triplet ? Math.max(1, Math.round((event.durationTick * 3) / 2)) : Math.max(1, Math.round((event.durationTick * 2) / 3));
      commit('changeDuration', '三連符を切り替え', (project) => retargetDuration(project, event.eventId, ticks));
    },
    toggleArticulation: (articulation) => {
      const eventId = get().selectedEventId;
      if (!eventId) {
        return;
      }
      commit('toggleArticulation', '奏法を切り替え', (project) => toggleEventArticulation(project, eventId, articulation));
    },
    toggleRest: () => {
      const eventId = get().selectedEventId;
      if (!eventId) {
        return;
      }
      commit('toggleRest', '休符に切り替え', (project) => setEventRest(project, eventId));
    },
    tieSelected: () => {
      const eventId = get().selectedEventId;
      if (!eventId) {
        return;
      }
      commit('tie', 'タイでつなぐ', (project) => tieEvent(project, eventId));
    },
    deleteSelected: () => {
      const state = get();
      const ids = state.selectedEventIds.length > 0 ? state.selectedEventIds : state.selectedEventId ? [state.selectedEventId] : [];
      commit('deleteNote', '音符を削除', (project) => deleteEvents(project, ids));
    },
    jumpToNextLowConfidence: () => {
      const project = get().project;
      const track = project?.tracks.find((item) => item.trackId === get().selectedTrackId) ?? project?.tracks[0];
      if (!project || !track) {
        return;
      }
      const threshold = get().confidenceThreshold;
      const origin = findEvent(project, get().selectedEventId ?? '')?.event.onsetMs ?? get().playheadMs;
      const isLow = (event: (typeof track.events)[number]) =>
        event.reviewStatus !== 'UserConfirmed' && (event.reviewStatus === 'NeedsReview' || event.confidence < threshold);
      const ordered = [...track.events].sort((a, b) => a.onsetMs - b.onsetMs);
      const next = ordered.find((event) => event.onsetMs > origin + 1 && isLow(event)) ?? ordered.find(isLow);
      if (!next) {
        return;
      }
      get().selectEvent(next.eventId);
      get().requestSeek(next.onsetMs);
    },
    jumpMeasure: (direction) => {
      const project = get().project;
      if (!project) {
        return;
      }
      const measures = layoutMeasures(project.timelineSync, project.mediaAsset.durationMs);
      const current = measureBeatAtMs(get().playheadMs, project.timelineSync).measure - 1;
      const next = measures[clamp(current + direction, 0, measures.length - 1)];
      if (next) {
        get().requestSeek(next.startMs);
      }
    },
    setConfidenceHighlight: (enabled) => set({ confidenceHighlight: enabled }),
    setConfidenceThreshold: (threshold) => set({ confidenceThreshold: clamp(threshold, 0.2, 0.95) }),
    addTrack: (kind = 'Guitar') => {
      const current = get().project;
      if (!current) {
        return;
      }
      const before = captureHistory(current);
      const next = addTrackToProject(current, kind);
      commitPrepared(current, before, next, 'addTrack', 'トラックを追加');
      const created = next.tracks[next.tracks.length - 1];
      if (created) {
        get().selectTrack(created.trackId);
      }
    },
    deleteTrack: (trackId) => {
      commit('deleteTrack', 'トラックを削除', (project) => deleteTrackFromProject(project, trackId));
    },
    duplicateTrack: (trackId) => {
      commit('duplicateTrack', 'トラックを複製', (project) => duplicateTrackInProject(project, trackId));
    },
    renameTrack: (trackId, name) => {
      commit('renameTrack', 'トラック名を変更', (project) => renameTrackInProject(project, trackId, name));
    },
    updateInstrument: async (trackId, patch) => {
      const current = get().project;
      if (!current) {
        return;
      }
      const before = captureHistory(current);
      const local = patchInstrument(current, trackId, patch);
      if (!local) {
        return;
      }
      const projectId = current.projectId;
      commitPrepared(current, before, local, 'updateInstrument', '楽器プロファイルを更新');
      const sent = get().project;
      if (!sent || !get().backendOnline) {
        return;
      }
      const track = sent.tracks.find((item) => item.trackId === trackId);
      if (!track) {
        return;
      }
      const revisionAfter = editRevision;
      const undoAnchor = get().undoStack.length;
      try {
        const response = await recomputeFingering(projectId, trackId, {
          instrumentProfile: track.instrumentProfile,
          mode: track.activeGenerationMode,
          constraints: sent.constraints,
        });
        finishServerMerge(
          projectId,
          revisionAfter,
          undoAnchor,
          (latest, localProgressed) => integrateServerFingering(sent, latest, response, localProgressed),
          'recomputeFingering',
          'サーバーの運指を反映',
        );
      } catch {
        // The local profile change is already on the undo stack.
      }
    },
    setGenerationMode: (trackId, mode) => {
      commit('setGenerationMode', '運指モードを切り替え', (project) => setTrackGenerationMode(project, trackId, mode));
    },
    applyCandidate: async (hypothesisId, candidateId) => {
      const current = get().project;
      if (!current) {
        return;
      }
      const hypothesis = current.hypotheses.find((item) => item.hypothesisId === hypothesisId);
      const candidate = hypothesis?.candidates.find((item) => item.candidateId === candidateId);
      if (!hypothesis || !candidate) {
        return;
      }
      if (hypothesis.targetType === 'BeatGrid') {
        const payload = readCandidatePayload(candidate.payload);
        const bpm = current.timelineSync.tempoMap[0]?.bpm ?? 120;
        const tempoMultiplier = payload.tempoMultiplier ?? (payload.bpm ? payload.bpm / bpm : 1);
        await get().adjustBeatGrid(
          { tempoMultiplier },
          { hypothesisId, candidateId, bpm: payload.bpm ?? bpm * tempoMultiplier },
        );
        return;
      }
      const before = captureHistory(current);
      const next = applyCandidateToProject(current, hypothesisId, candidateId);
      if (!next) {
        set({ lastError: 'この候補は適用できません' });
        return;
      }
      const projectId = current.projectId;
      commitPrepared(current, before, next, 'applyCandidate', '候補を採用');
      const sent = get().project;
      if (!sent || !get().backendOnline || (hypothesis.targetType !== 'Tuning' && hypothesis.targetType !== 'Capo')) {
        return;
      }
      const trackId = hypothesis.targetId || sent.tracks[0]?.trackId;
      const track = trackId ? sent.tracks.find((item) => item.trackId === trackId) : undefined;
      if (!trackId || !track) {
        return;
      }
      const revisionAfter = editRevision;
      const undoAnchor = get().undoStack.length;
      try {
        const response = await recomputeFingering(projectId, trackId, {
          instrumentProfile: track.instrumentProfile,
          mode: track.activeGenerationMode,
          constraints: sent.constraints,
        });
        finishServerMerge(
          projectId,
          revisionAfter,
          undoAnchor,
          (latest, localProgressed) => integrateServerFingering(sent, latest, response, localProgressed),
          'recomputeFingering',
          'サーバーの運指を反映',
        );
      } catch {
        // The local candidate is already committed.
      }
    },
    adjustBeatGrid: async (request, lock) => {
      const current = get().project;
      if (!current) {
        return;
      }
      const before = captureHistory(current);
      let next = adjustProjectBeatGrid(current, request);
      if (lock) {
        next = {
          ...next,
          hypotheses: next.hypotheses.map((hypothesis) =>
            hypothesis.hypothesisId === lock.hypothesisId ? { ...hypothesis, selectedCandidateId: lock.candidateId } : hypothesis,
          ),
          constraints: upsertConstraint(next.constraints, {
            scope: 'GlobalTrack',
            constraintType: 'LockBeatGrid',
            targetId: null,
            startMs: null,
            endMs: null,
            payload: { bpm: lock.bpm, tempoMultiplier: request.tempoMultiplier ?? 1 },
          }),
        };
      } else if (request.tempoMultiplier || request.firstBeatOffsetMs !== undefined || request.timeSignature) {
        next = {
          ...next,
          constraints: upsertConstraint(next.constraints, {
            scope: 'GlobalTrack',
            constraintType: 'LockBeatGrid',
            targetId: null,
            startMs: null,
            endMs: null,
            payload: { ...request },
          }),
        };
      }
      const projectId = current.projectId;
      commitPrepared(current, before, next, 'adjustBeatGrid', '拍グリッドを補正');
      const sent = get().project;
      if (!sent || !get().backendOnline) {
        return;
      }
      const revisionAfter = editRevision;
      const undoAnchor = get().undoStack.length;
      try {
        const response = await adjustBeatGridRequest(projectId, request);
        finishServerMerge(
          projectId,
          revisionAfter,
          undoAnchor,
          (latest, localProgressed) => integrateServerBeatGrid(sent, latest, response, localProgressed),
          'adjustBeatGrid',
          'サーバーの拍グリッドを反映',
        );
      } catch {
        // The local grid already keeps onsetMs and durationMs.
      }
    },
    copySelectionToTrack: (targetTrackId) => {
      const ids = get().selectedEventIds;
      commit('copyEvents', '音符をコピー', (project) => copyEventsToTrack(project, ids, targetTrackId));
    },
    moveSelectionToTrack: (targetTrackId) => {
      const ids = get().selectedEventIds;
      commit('moveEvents', '音符を移動', (project) => moveEventsToTrack(project, ids, targetTrackId));
    },
    undo: () => {
      const stack = get().undoStack;
      const operation = stack[stack.length - 1];
      const project = get().project;
      if (!operation || !project) {
        return;
      }
      const restored = applyHistory(project, operation.beforeSnapshot);
      restored.editHistory = project.editHistory.filter((item) => item.operationId !== operation.operationId);
      const current = get();
      set({
        project: restored,
        undoStack: stack.slice(0, -1),
        redoStack: [...current.redoStack, operation],
        dirty: true,
        ...selectionPatch(restored, current.selectedTrackId, current.selectedEventId, current.selectedEventIds, current.cursorStringIndex, current.cursorTick),
      });
      queueSave();
    },
    redo: () => {
      const stack = get().redoStack;
      const operation = stack[stack.length - 1];
      const project = get().project;
      if (!operation || !project) {
        return;
      }
      const restored = applyHistory(project, operation.afterSnapshot);
      restored.editHistory = [...project.editHistory, operation];
      const current = get();
      set({
        project: restored,
        redoStack: stack.slice(0, -1),
        undoStack: [...current.undoStack, operation],
        dirty: true,
        ...selectionPatch(restored, current.selectedTrackId, current.selectedEventId, current.selectedEventIds, current.cursorStringIndex, current.cursorTick),
      });
      queueSave();
    },
    cancelJob: async () => {
      demoToken += 1;
      const job = get().job;
      const projectId = get().project?.projectId;
      if (!job) {
        return;
      }
      if (get().backendOnline && projectId && !job.jobId.startsWith('job_local')) {
        try {
          const next = await cancelJobRequest(projectId, job.jobId);
          jobSubscription?.close();
          set({ job: next });
          return;
        } catch (error) {
          set({ lastError: errorText(error, '解析をキャンセルできませんでした') });
        }
      }
      jobSubscription?.close();
      set({ job: { ...job, status: 'Cancelled', message: 'キャンセルしました' } });
    },
    setTimelineView: (view) => set({ timelineView: view }),
    setVisibleStem: (stemId) => set({ visibleStemId: stemId }),
    setVideoCollapsed: (collapsed) => set({ videoCollapsed: collapsed }),
    setExportOpen: (open) => set({ exportOpen: open }),
    setHelpOpen: (open) => set({ helpOpen: open }),
    dismissError: () => set({ lastError: null }),
    exportGp5File: async () => {
      if (!get().project) {
        return;
      }
      if (!get().backendOnline) {
        set({ lastError: 'Guitar Pro（.gp5）の書き出しには解析バックエンドが必要です。MIDI かプロジェクト JSON はローカルでも書き出せます。' });
        return;
      }
      if (!(await flushDirtyProject())) {
        return;
      }
      const project = get().project;
      if (!project) {
        return;
      }
      try {
        const result = await exportGp5(project.projectId);
        triggerDownload(result.blob, result.filename === 'download' ? `${fileSlug(project.title)}.gp5` : result.filename);
      } catch (error) {
        set({ lastError: errorText(error, 'Guitar Pro を書き出せませんでした') });
      }
    },
    exportMidiFile: async () => {
      if (!get().project) {
        return;
      }
      if (get().backendOnline) {
        if (!(await flushDirtyProject())) {
          return;
        }
        const project = get().project;
        if (!project) {
          return;
        }
        try {
          const result = await exportMidiRequest(project.projectId);
          triggerDownload(result.blob, result.filename === 'download' ? `${fileSlug(project.title)}.mid` : result.filename);
          return;
        } catch (error) {
          set({ lastError: `${errorText(error, 'サーバーの MIDI 書き出しに失敗しました')} ローカル MIDI を書き出します。` });
        }
      }
      const project = get().project;
      if (!project) {
        return;
      }
      triggerDownload(midiBlob(project), `${fileSlug(project.title)}.mid`);
    },
    exportAudioFile: async (request) => {
      if (!get().project) {
        return;
      }
      if (get().backendOnline) {
        if (!(await flushDirtyProject())) {
          return;
        }
        const project = get().project;
        if (!project) {
          return;
        }
        try {
          const result = await exportAudioRequest(project.projectId, request);
          const delivered = result.exportFormat ?? deliveredAudioFormat(result.contentType, result.filename, request.format);
          triggerDownload(result.blob, result.filename === 'download' ? `${fileSlug(project.title)}.${delivered}` : result.filename);
          if (result.exportFallback) {
            set({ lastError: mp3FallbackNotice(result.exportFormat ?? result.exportFallback) });
          } else if (get().lastError?.startsWith('MP3 をエンコードできなかったため')) {
            set({ lastError: null });
          }
          return;
        } catch (error) {
          set({ lastError: `${errorText(error, '音声を書き出せませんでした')} TAB 合成の WAV を書き出します。` });
        }
      }
      const project = get().project;
      if (!project) {
        return;
      }
      if (request.format === 'mp3') {
        set({ lastError: 'MP3 エンコードには ffmpeg のあるバックエンドが必要なため、WAV で書き出しました。' });
      }
      triggerDownload(renderTabPreviewWav(project), `${fileSlug(project.title)}.wav`);
    },
    exportJsonFile: async () => {
      if (!get().project) {
        return;
      }
      if (get().backendOnline) {
        if (!(await flushDirtyProject())) {
          return;
        }
        const project = get().project;
        if (!project) {
          return;
        }
        try {
          const result = await exportProjectJson(project.projectId);
          triggerDownload(result.blob, result.filename === 'download' ? `${fileSlug(project.title)}.tabstudio.json` : result.filename);
          return;
        } catch (error) {
          set({ lastError: `${errorText(error, 'サーバーから書き出せませんでした')} この画面のプロジェクトを保存します。` });
        }
      }
      const project = get().project;
      if (!project) {
        return;
      }
      const blob = new Blob([JSON.stringify(project, null, 2)], { type: 'application/json' });
      triggerDownload(blob, `${fileSlug(project.title)}.tabstudio.json`);
    },
  };
});
