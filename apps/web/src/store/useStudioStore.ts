import { create } from 'zustand';
import { apiClient } from '../api/client';
import { syncPlayer } from '../audio/SyncPlayerEngine';
import { getMeasureTimeRangeMs } from '../score/beatMap';
import { computePitchMidi } from '../score/fingeringUtils';
import type {
  ArticulationKind,
  FingeringMode,
  GuitarScore,
  GuitarStyleHint,
  HealthResponse,
  JobProgress,
  ModelsResponse,
  Project,
  ProjectSummary,
  SaveToCorpusResponse,
  ScorePatchPayload,
  SlideType,
  TabNote,
} from '../types/api';

export type AppView = 'home' | 'analyzing' | 'studio';
export type StaveProfile = 'tab_only' | 'score_tab';
export type SheetLayoutMode = 'page' | 'horizontal';
export type SheetTheme = 'paper' | 'slate';

export interface SelectedNoteRef {
  measureIndex: number;
  beatId: string;
  noteId: string;
}

export interface ToastNotice {
  kind: 'success' | 'error' | 'info';
  message: string;
}

interface StudioStoreState {
  // Navigation & system metadata
  view: AppView;
  health: HealthResponse | null;
  models: ModelsResponse | null;
  projects: ProjectSummary[];
  isLoadingProjects: boolean;

  // Active project & analysis job
  activeProjectId: string | null;
  activeProject: Project | null;
  jobProgress: JobProgress | null;
  isMutatingScore: boolean;
  errorBanner: string | null;
  toast: ToastNotice | null;

  // Score presentation settings
  staveProfile: StaveProfile;
  layoutMode: SheetLayoutMode;
  sheetTheme: SheetTheme;
  showChords: boolean;
  showVideoPiP: boolean;
  showDualTracks: boolean;

  // Selection, loop & undo/redo
  selectedNote: SelectedNoteRef | null;
  loopStartMeasure: number | null;
  loopEndMeasure: number | null;
  pastScores: GuitarScore[];
  futureScores: GuitarScore[];
  lastCorpusSave: SaveToCorpusResponse | null;

  // Lifecycle & navigation actions
  bootstrap: () => Promise<void>;
  refreshProjects: () => Promise<void>;
  goHome: () => void;
  openProject: (projectId: string) => Promise<void>;
  deleteProject: (projectId: string) => Promise<void>;

  // Creation & analysis
  startFromUrl: (url: string, styleHint: GuitarStyleHint, transcriber?: string | null) => Promise<void>;
  startFromFile: (file: File, styleHint: GuitarStyleHint, transcriber?: string | null) => Promise<void>;
  startDemo: (styleHint: 'electric_band' | 'solo_guitar') => Promise<void>;
  retryCurrentAnalysis: () => Promise<void>;
  watchJob: (projectId: string) => void;

  // Score view toggles
  setStaveProfile: (profile: StaveProfile) => void;
  setLayoutMode: (mode: SheetLayoutMode) => void;
  setSheetTheme: (theme: SheetTheme) => void;
  setShowChords: (show: boolean) => void;
  setShowVideoPiP: (show: boolean) => void;
  setShowDualTracks: (show: boolean) => void;
  selectTrack: (trackId: string) => Promise<void>;

  // Selection & loop
  selectNote: (ref: SelectedNoteRef | null) => void;
  setLoopMeasures: (startIdx: number, endIdx: number) => void;
  clearLoopMeasures: () => void;

  // Score mutations (persisted to backend + undo stack)
  updateNote: (
    noteId: string,
    patch: {
      string_number?: number;
      fret?: number;
      pitch_midi?: number;
      articulations?: ArticulationKind[];
      bend_semitones?: number | null;
      bend_release?: boolean;
      slide_type?: SlideType | null;
      delete?: boolean;
    }
  ) => Promise<void>;
  shiftNoteString: (noteId: string, opts: { target_string?: number; delta_string?: number }) => Promise<void>;
  setInstrumentSetup: (setup: {
    tuning_name: string;
    open_strings_midi: number[];
    capo_fret: number;
    is_acoustic?: boolean;
    fingering_mode?: FingeringMode;
  }) => Promise<void>;
  regridRhythm: (tempoMultiplier: number, beatOffset: number) => Promise<void>;
  undo: () => Promise<void>;
  redo: () => Promise<void>;
  saveToCorpus: () => Promise<SaveToCorpusResponse | null>;

  // Helpers
  showToast: (kind: ToastNotice['kind'], message: string) => void;
  clearToast: () => void;
  clearError: () => void;
}

const MAX_UNDO_DEPTH = 40;
let unsubscribeSse: (() => void) | null = null;
let pollTimer: number | null = null;

function stopJobListeners(): void {
  if (unsubscribeSse) {
    unsubscribeSse();
    unsubscribeSse = null;
  }
  if (pollTimer !== null) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
}

function cloneScore(score: GuitarScore): GuitarScore {
  return JSON.parse(JSON.stringify(score)) as GuitarScore;
}

function syncActiveTrackScore(project: Project, score: GuitarScore): Project {
  if (!project.tracks || !project.active_track_id) {
    return { ...project, score };
  }
  return {
    ...project,
    score,
    tracks: project.tracks.map((t) =>
      t.track_id === project.active_track_id ? { ...t, score } : t
    ),
  };
}

export function findNoteInScore(
  score: GuitarScore | null | undefined,
  noteId: string
): { measureIndex: number; beatId: string; note: TabNote } | null {
  if (!score) return null;
  for (const measure of score.measures) {
    for (const beat of measure.beats) {
      for (const note of beat.notes) {
        if (note.note_id === noteId) {
          return { measureIndex: measure.index, beatId: beat.beat_id, note };
        }
      }
    }
  }
  return null;
}

function applyOptimisticNotePatch(
  score: GuitarScore,
  payload: Extract<ScorePatchPayload, { action: 'update_note' | 'shift_string' }>
): GuitarScore {
  const next = cloneScore(score);
  for (const measure of next.measures) {
    for (const beat of measure.beats) {
      const idx = beat.notes.findIndex((n) => n.note_id === payload.note_id);
      if (idx === -1) continue;
      const note = beat.notes[idx];
      if (payload.action === 'update_note') {
        if (payload.delete) {
          beat.notes.splice(idx, 1);
          if (beat.notes.length === 0) {
            beat.is_rest = true;
          }
          return next;
        }
        if (payload.string_number !== undefined) note.string_number = payload.string_number;
        if (payload.fret !== undefined) note.fret = payload.fret;
        if (payload.pitch_midi !== undefined) {
          note.pitch_midi = payload.pitch_midi;
          if (payload.fret === undefined) {
            const open = (next.setup.open_strings_midi[note.string_number - 1] ?? 64) + next.setup.capo_fret;
            const computedFret = payload.pitch_midi - open;
            if (computedFret >= 0 && computedFret <= 24) {
              note.fret = computedFret;
            }
          }
        } else if (payload.fret !== undefined || payload.string_number !== undefined) {
          note.pitch_midi = computePitchMidi(note.string_number, note.fret, next.setup);
        }
        if (payload.articulations !== undefined) {
          note.articulations = [...payload.articulations];
        }
        if (payload.bend_semitones !== undefined) {
          note.bend_semitones = payload.bend_semitones;
        }
        if (payload.bend_release !== undefined) {
          note.bend_release = payload.bend_release;
        }
        if (payload.slide_type !== undefined) {
          note.slide_type = payload.slide_type;
        }
        note.user_locked = true;
        return next;
      }

      // shift_string
      const targetString =
        payload.target_string ??
        Math.max(1, Math.min(6, note.string_number + (payload.delta_string ?? 0)));
      const open = (next.setup.open_strings_midi[targetString - 1] ?? 64) + next.setup.capo_fret;
      const newFret = note.pitch_midi - open;
      if (newFret >= 0 && newFret <= 24) {
        note.string_number = targetString;
        note.fret = newFret;
        note.user_locked = true;
      }
      return next;
    }
  }
  return next;
}

export const useStudioStore = create<StudioStoreState>((set, get) => ({
  view: 'home',
  health: null,
  models: null,
  projects: [],
  isLoadingProjects: false,

  activeProjectId: null,
  activeProject: null,
  jobProgress: null,
  isMutatingScore: false,
  errorBanner: null,
  toast: null,

  staveProfile: 'tab_only',
  layoutMode: 'page',
  sheetTheme: 'paper',
  showChords: true,
  showVideoPiP: true,
  showDualTracks: false,

  selectedNote: null,
  loopStartMeasure: null,
  loopEndMeasure: null,
  pastScores: [],
  futureScores: [],
  lastCorpusSave: null,

  bootstrap: async () => {
    set({ isLoadingProjects: true });
    const [healthRes, modelsRes, projectsRes] = await Promise.allSettled([
      apiClient.getHealth(),
      apiClient.getModels(),
      apiClient.listProjects(),
    ]);

    set({
      health: healthRes.status === 'fulfilled' ? healthRes.value : null,
      models: modelsRes.status === 'fulfilled' ? modelsRes.value : null,
      projects: projectsRes.status === 'fulfilled' ? projectsRes.value : [],
      isLoadingProjects: false,
    });
  },

  refreshProjects: async () => {
    try {
      const projects = await apiClient.listProjects();
      set({ projects });
    } catch {
      // ignore transient refresh failure
    }
  },

  goHome: () => {
    stopJobListeners();
    syncPlayer.stop();
    set({
      view: 'home',
      selectedNote: null,
      loopStartMeasure: null,
      loopEndMeasure: null,
      errorBanner: null,
    });
    void get().refreshProjects();
  },

  openProject: async (projectId: string) => {
    stopJobListeners();
    syncPlayer.stop();
    set({
      activeProjectId: projectId,
      errorBanner: null,
      selectedNote: null,
      loopStartMeasure: null,
      loopEndMeasure: null,
      pastScores: [],
      futureScores: [],
      lastCorpusSave: null,
      showDualTracks: false,
    });

    try {
      const project = await apiClient.getProject(projectId);
      if (project.status === 'queued' || project.status === 'processing') {
        set({
          activeProject: project,
          view: 'analyzing',
        });
        get().watchJob(projectId);
        return;
      }
      if (project.status === 'failed') {
        set({
          activeProject: project,
          view: 'analyzing',
          jobProgress: {
            project_id: project.project_id,
            stage: 'failed',
            status: 'failed',
            progress: 1,
            message: project.error || '解析中にエラーが発生しました',
            error: project.error,
          },
        });
        return;
      }

      syncPlayer.setScore(project.score);
      syncPlayer.setLoopRange(false, 0, 0);
      set({
        activeProject: project,
        view: 'studio',
        showVideoPiP: project.media.has_video,
      });

      void syncPlayer.loadProjectAudio(project.project_id, project.media, (id, kind) =>
        apiClient.getMediaUrl(id, kind)
      );
    } catch (err) {
      set({
        errorBanner: err instanceof Error ? err.message : 'プロジェクトの読み込みに失敗しました',
      });
    }
  },

  deleteProject: async (projectId: string) => {
    try {
      await apiClient.deleteProject(projectId);
      const { activeProjectId } = get();
      if (activeProjectId === projectId) {
        get().goHome();
      }
      set((state) => ({
        projects: state.projects.filter((p) => p.project_id !== projectId),
      }));
      get().showToast('info', 'プロジェクトを削除しました');
    } catch (err) {
      get().showToast('error', err instanceof Error ? err.message : '削除に失敗しました');
    }
  },

  startFromUrl: async (url, styleHint, transcriber) => {
    set({ errorBanner: null });
    try {
      const created = await apiClient.createFromUrl({
        url,
        style_hint: styleHint,
        transcriber,
      });
      set({
        activeProjectId: created.project_id,
        activeProject: null,
        view: 'analyzing',
        jobProgress: {
          job_id: created.job_id,
          project_id: created.project_id,
          stage: 'queued',
          status: 'queued',
          progress: 0.05,
          message: 'ジョブを開始しています...',
        },
      });
      get().watchJob(created.project_id);
    } catch (err) {
      set({
        errorBanner: err instanceof Error ? err.message : 'URLの解析開始に失敗しました',
      });
    }
  },

  startFromFile: async (file, styleHint, transcriber) => {
    set({ errorBanner: null });
    try {
      const created = await apiClient.createFromFile({
        file,
        style_hint: styleHint,
        transcriber,
      });
      set({
        activeProjectId: created.project_id,
        activeProject: null,
        view: 'analyzing',
        jobProgress: {
          job_id: created.job_id,
          project_id: created.project_id,
          stage: 'queued',
          status: 'queued',
          progress: 0.05,
          message: `${file.name} をアップロードしました...`,
        },
      });
      get().watchJob(created.project_id);
    } catch (err) {
      set({
        errorBanner: err instanceof Error ? err.message : 'ファイルのアップロードに失敗しました',
      });
    }
  },

  startDemo: async (styleHint) => {
    set({ errorBanner: null });
    try {
      const created = await apiClient.createDemo(styleHint);
      set({
        activeProjectId: created.project_id,
        activeProject: null,
        view: 'analyzing',
        jobProgress: {
          job_id: created.job_id,
          project_id: created.project_id,
          stage: 'queued',
          status: 'queued',
          progress: 0.08,
          message:
            styleHint === 'solo_guitar'
              ? 'アコギ・ソロギターのデモ音源を生成中...'
              : 'エレキ・バンド曲のデモ音源を生成中...',
        },
      });
      get().watchJob(created.project_id);
    } catch (err) {
      set({
        errorBanner: err instanceof Error ? err.message : 'デモ生成の開始に失敗しました',
      });
    }
  },

  retryCurrentAnalysis: async () => {
    const projectId = get().activeProjectId;
    const active = get().activeProject;
    if (!projectId) return;
    try {
      const created = await apiClient.reanalyze(projectId, {
        style_hint: active?.style_hint ?? 'auto',
      });
      set({
        view: 'analyzing',
        jobProgress: {
          job_id: created.job_id,
          project_id: projectId,
          stage: 'queued',
          status: 'queued',
          progress: 0.05,
          message: '再解析を開始しています...',
        },
      });
      get().watchJob(projectId);
    } catch (err) {
      set({
        errorBanner: err instanceof Error ? err.message : '再解析に失敗しました',
      });
    }
  },

  watchJob: (projectId: string) => {
    stopJobListeners();

    const handleProgress = (progress: JobProgress) => {
      if (get().activeProjectId !== projectId) return;
      set({ jobProgress: progress });
      if (progress.stage === 'completed' || progress.status === 'ready') {
        stopJobListeners();
        void get().openProject(projectId);
        void get().refreshProjects();
      } else if (progress.stage === 'failed' || progress.status === 'failed') {
        stopJobListeners();
        void get().refreshProjects();
      }
    };

    if (typeof EventSource !== 'undefined') {
      unsubscribeSse = apiClient.subscribeToJobEvents(projectId, {
        onProgress: handleProgress,
        onError: () => {
          // Polling fallback below ensures recovery even if SSE disconnects
        },
      });
    }

    // Immediate snapshot + light polling safety net
    void apiClient
      .getJob(projectId)
      .then(handleProgress)
      .catch(() => undefined);

    pollTimer = window.setInterval(() => {
      if (get().activeProjectId !== projectId || get().view !== 'analyzing') {
        stopJobListeners();
        return;
      }
      void apiClient
        .getJob(projectId)
        .then(handleProgress)
        .catch(() => undefined);
    }, 1500);
  },

  setStaveProfile: (staveProfile) => set({ staveProfile }),
  setLayoutMode: (layoutMode) => set({ layoutMode }),
  setSheetTheme: (sheetTheme) => set({ sheetTheme }),
  setShowChords: (showChords) => set({ showChords }),
  setShowVideoPiP: (showVideoPiP) => set({ showVideoPiP }),
  setShowDualTracks: (showDualTracks) => set({ showDualTracks }),

  selectTrack: async (trackId: string) => {
    const project = get().activeProject;
    if (!project || !project.tracks) return;
    const targetTrack = project.tracks.find((t) => t.track_id === trackId);
    if (!targetTrack) return;
    if (project.active_track_id === trackId) return;

    const prevProject = project;
    const nextScore = cloneScore(targetTrack.score);

    syncPlayer.setScore(nextScore);
    set({
      activeProject: {
        ...project,
        active_track_id: trackId,
        score: nextScore,
      },
      selectedNote: null,
      pastScores: [],
      futureScores: [],
      isMutatingScore: true,
    });

    try {
      const updated = await apiClient.patchScore(project.project_id, {
        action: 'select_track',
        track_id: trackId,
      });
      syncPlayer.setScore(updated.score);
      set({ activeProject: updated, isMutatingScore: false });
    } catch (err) {
      syncPlayer.setScore(prevProject.score);
      set({ activeProject: prevProject, isMutatingScore: false });
      get().showToast('error', err instanceof Error ? err.message : 'トラックの切替に失敗しました');
    }
  },

  selectNote: (selectedNote) => set({ selectedNote }),

  setLoopMeasures: (startIdx, endIdx) => {
    const project = get().activeProject;
    if (!project) return;
    const lo = Math.min(startIdx, endIdx);
    const hi = Math.max(startIdx, endIdx);
    const startRange = getMeasureTimeRangeMs(project.score, lo);
    const endRange = getMeasureTimeRangeMs(project.score, hi);
    syncPlayer.setLoopRange(true, startRange.startMs, endRange.endMs);
    set({ loopStartMeasure: lo, loopEndMeasure: hi });
  },

  clearLoopMeasures: () => {
    syncPlayer.setLoopRange(false, 0, 0);
    set({ loopStartMeasure: null, loopEndMeasure: null });
  },

  updateNote: async (noteId, patch) => {
    const project = get().activeProject;
    if (!project) return;
    const prevScore = cloneScore(project.score);
    const payload: ScorePatchPayload = {
      action: 'update_note',
      note_id: noteId,
      ...patch,
      ...(project.active_track_id ? { track_id: project.active_track_id } : {}),
    };

    const optimisticScore = applyOptimisticNotePatch(project.score, payload);
    syncPlayer.setScore(optimisticScore);
    set((state) => ({
      activeProject: state.activeProject
        ? syncActiveTrackScore(state.activeProject, optimisticScore)
        : null,
      pastScores: [...state.pastScores.slice(-(MAX_UNDO_DEPTH - 1)), prevScore],
      futureScores: [],
      isMutatingScore: true,
      selectedNote: patch.delete ? null : state.selectedNote,
    }));

    try {
      const updated = await apiClient.patchScore(project.project_id, payload);
      syncPlayer.setScore(updated.score);
      set({ activeProject: updated, isMutatingScore: false });
    } catch (err) {
      syncPlayer.setScore(prevScore);
      set((state) => ({
        activeProject: state.activeProject
          ? syncActiveTrackScore(state.activeProject, prevScore)
          : null,
        isMutatingScore: false,
      }));
      get().showToast('error', err instanceof Error ? err.message : '音符の更新に失敗しました');
    }
  },

  shiftNoteString: async (noteId, opts) => {
    const project = get().activeProject;
    if (!project) return;
    const prevScore = cloneScore(project.score);
    const payload: ScorePatchPayload = {
      action: 'shift_string',
      note_id: noteId,
      ...opts,
      ...(project.active_track_id ? { track_id: project.active_track_id } : {}),
    };

    const optimisticScore = applyOptimisticNotePatch(project.score, payload);
    syncPlayer.setScore(optimisticScore);
    set((state) => ({
      activeProject: state.activeProject
        ? syncActiveTrackScore(state.activeProject, optimisticScore)
        : null,
      pastScores: [...state.pastScores.slice(-(MAX_UNDO_DEPTH - 1)), prevScore],
      futureScores: [],
      isMutatingScore: true,
    }));

    try {
      const updated = await apiClient.patchScore(project.project_id, payload);
      syncPlayer.setScore(updated.score);
      set({ activeProject: updated, isMutatingScore: false });
    } catch (err) {
      syncPlayer.setScore(prevScore);
      set((state) => ({
        activeProject: state.activeProject
          ? syncActiveTrackScore(state.activeProject, prevScore)
          : null,
        isMutatingScore: false,
      }));
      get().showToast('error', err instanceof Error ? err.message : '異弦同音シフトに失敗しました');
    }
  },

  setInstrumentSetup: async (setup) => {
    const project = get().activeProject;
    if (!project) return;
    const prevScore = cloneScore(project.score);
    set((state) => ({
      pastScores: [...state.pastScores.slice(-(MAX_UNDO_DEPTH - 1)), prevScore],
      futureScores: [],
      isMutatingScore: true,
    }));

    try {
      const updated = await apiClient.patchScore(project.project_id, {
        action: 'set_setup',
        ...setup,
      });
      syncPlayer.setScore(updated.score);
      set({ activeProject: updated, isMutatingScore: false });
      get().showToast(
        'success',
        `${updated.score.setup.tuning_name} / Capo ${updated.score.setup.capo_fret} で運指を再最適化しました`
      );
    } catch (err) {
      set({ isMutatingScore: false });
      get().showToast('error', err instanceof Error ? err.message : 'チューニング・カポ設定の更新に失敗しました');
    }
  },

  regridRhythm: async (tempoMultiplier, beatOffset) => {
    const project = get().activeProject;
    if (!project) return;
    const prevScore = cloneScore(project.score);
    set((state) => ({
      pastScores: [...state.pastScores.slice(-(MAX_UNDO_DEPTH - 1)), prevScore],
      futureScores: [],
      isMutatingScore: true,
    }));

    try {
      const updated = await apiClient.patchScore(project.project_id, {
        action: 'regrid_rhythm',
        tempo_multiplier: tempoMultiplier,
        beat_offset: beatOffset,
      });
      syncPlayer.setScore(updated.score);
      set({ activeProject: updated, isMutatingScore: false, selectedNote: null });
      get().showToast('success', '拍グリッドとリズムを再構築しました');
    } catch (err) {
      set({ isMutatingScore: false });
      get().showToast('error', err instanceof Error ? err.message : 'リズム調整に失敗しました');
    }
  },

  undo: async () => {
    const { activeProject, pastScores, futureScores } = get();
    if (!activeProject || pastScores.length === 0) return;
    const targetScore = pastScores[pastScores.length - 1];
    const currentSnapshot = cloneScore(activeProject.score);

    syncPlayer.setScore(targetScore);
    set({
      activeProject: syncActiveTrackScore(activeProject, targetScore),
      pastScores: pastScores.slice(0, -1),
      futureScores: [currentSnapshot, ...futureScores].slice(0, MAX_UNDO_DEPTH),
      isMutatingScore: true,
    });

    try {
      const updated = await apiClient.patchScore(activeProject.project_id, {
        action: 'replace_score',
        score: targetScore,
        ...(activeProject.active_track_id ? { track_id: activeProject.active_track_id } : {}),
      });
      syncPlayer.setScore(updated.score);
      set({ activeProject: updated, isMutatingScore: false });
    } catch (err) {
      set({ isMutatingScore: false });
      get().showToast('error', err instanceof Error ? err.message : '元に戻す処理の同期に失敗しました');
    }
  },

  redo: async () => {
    const { activeProject, pastScores, futureScores } = get();
    if (!activeProject || futureScores.length === 0) return;
    const targetScore = futureScores[0];
    const currentSnapshot = cloneScore(activeProject.score);

    syncPlayer.setScore(targetScore);
    set({
      activeProject: syncActiveTrackScore(activeProject, targetScore),
      pastScores: [...pastScores, currentSnapshot].slice(-MAX_UNDO_DEPTH),
      futureScores: futureScores.slice(1),
      isMutatingScore: true,
    });

    try {
      const updated = await apiClient.patchScore(activeProject.project_id, {
        action: 'replace_score',
        score: targetScore,
        ...(activeProject.active_track_id ? { track_id: activeProject.active_track_id } : {}),
      });
      syncPlayer.setScore(updated.score);
      set({ activeProject: updated, isMutatingScore: false });
    } catch (err) {
      set({ isMutatingScore: false });
      get().showToast('error', err instanceof Error ? err.message : 'やり直し処理の同期に失敗しました');
    }
  },

  saveToCorpus: async () => {
    const project = get().activeProject;
    if (!project) return null;
    try {
      const res = await apiClient.saveToCorpus(project.project_id);
      set({ lastCorpusSave: res });
      get().showToast(
        'success',
        `Colab学習コーパスへ保存しました (確定音符 ${res.locked_note_count}件)`
      );
      return res;
    } catch (err) {
      get().showToast('error', err instanceof Error ? err.message : '学習データの保存に失敗しました');
      return null;
    }
  },

  showToast: (kind, message) => {
    set({ toast: { kind, message } });
  },

  clearToast: () => set({ toast: null }),
  clearError: () => set({ errorBanner: null }),
}));
