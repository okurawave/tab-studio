import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { getAudioEngine } from '../audio/AudioEngine';
import { forgetStemBuffers, recallStemBuffer } from '../audio/bufferCache';
import type { AdjustBeatGridResponse, AnalysisJob, Project, RecomputeFingeringResponse } from '../types/domain';
import { DEMO_PROJECT_ID, buildDemoProject, projectAtStage } from './demoProject';
import { buildManualProject } from './manualProject';
import { useStudioStore } from './useStudioStore';

function eventById(eventId: string) {
  const project = useStudioStore.getState().project;
  const track = project?.tracks.find((item) => item.events.some((event) => event.eventId === eventId));
  const event = track?.events.find((item) => item.eventId === eventId);
  const assignment = track && event ? track.fingeringLayers[track.activeGenerationMode].assignments[event.eventId] : undefined;
  return { project, track, event, assignment };
}

describe('useStudioStore', () => {
  beforeEach(() => {
    useStudioStore.getState().reset();
    useStudioStore.getState().hydrate(buildDemoProject());
  });

  it('confirms a fret edit and restores it with undo and redo', () => {
    const before = eventById('evt_suspect');
    expect(before.event?.pitchMidi).toBe(70);
    useStudioStore.getState().changeFret('evt_suspect', 4);
    const edited = eventById('evt_suspect');
    expect(edited.event?.reviewStatus).toBe('UserConfirmed');
    expect(edited.event?.pitchMidi).toBe(68);
    expect(edited.assignment?.fret).toBe(4);
    expect(edited.project?.constraints.some((constraint) => constraint.isActive && constraint.constraintType === 'LockFingering' && constraint.targetId === 'evt_suspect')).toBe(true);
    useStudioStore.getState().undo();
    expect(eventById('evt_suspect').event).toMatchObject({ pitchMidi: 70, reviewStatus: 'NeedsReview' });
    useStudioStore.getState().redo();
    expect(eventById('evt_suspect').event).toMatchObject({ pitchMidi: 68, reviewStatus: 'UserConfirmed' });
  });

  it('moves a note to another string without changing pitch', () => {
    useStudioStore.getState().selectEvent('evt_shift');
    const pitch = eventById('evt_shift').event?.pitchMidi;
    useStudioStore.getState().shiftSelectedString('down');
    const shifted = eventById('evt_shift');
    expect(shifted.event?.pitchMidi).toBe(pitch);
    expect(shifted.assignment).toMatchObject({ stringIndex: 4, fret: 12, source: 'UserConfirmed' });
    expect(shifted.event?.reviewStatus).toBe('UserConfirmed');
    useStudioStore.getState().undo();
    expect(eventById('evt_shift').assignment).toMatchObject({ stringIndex: 3, fret: 7 });
  });

  it('applies a hypothesis candidate and protects confirmed notes during retuning', async () => {
    await useStudioStore.getState().applyCandidate('hyp_suspect', 'cand_b');
    expect(eventById('evt_suspect').event).toMatchObject({ pitchMidi: 71, reviewStatus: 'UserConfirmed' });
    expect(eventById('evt_suspect').assignment).toMatchObject({ stringIndex: 1, fret: 7 });
    expect(useStudioStore.getState().project?.hypotheses.find((item) => item.hypothesisId === 'hyp_suspect')?.selectedCandidateId).toBe('cand_b');

    const confirmed = eventById('evt_suspect');
    await useStudioStore.getState().updateInstrument('track_guitar', { tuningPitches: [38, 45, 50, 55, 59, 64] });
    const kept = eventById('evt_suspect');
    expect(kept.event?.pitchMidi).toBe(confirmed.event?.pitchMidi);
    expect(kept.event?.reviewStatus).toBe('UserConfirmed');
    expect(kept.assignment?.fret).toBe(7);
    expect(eventById('evt_low_e').event?.pitchMidi).toBe(40);
    expect(eventById('evt_low_e').assignment?.fret).toBe(2);
    expect(eventById('evt_low_e').event?.reviewStatus).toBe('AutoEstimated');
  });

  it('keeps other fingering modes when the active layer changes', () => {
    const original = structuredClone(eventById('evt_shift').track?.fingeringLayers.OriginalReproduction.assignments.evt_shift);
    useStudioStore.getState().setGenerationMode('track_guitar', 'Simplified');
    useStudioStore.getState().changeFret('evt_shift', 2);
    const track = eventById('evt_shift').track;
    expect(track?.activeGenerationMode).toBe('Simplified');
    expect(track?.fingeringLayers.OriginalReproduction.assignments.evt_shift).toEqual(original);
    expect(track?.fingeringLayers.Simplified.assignments.evt_shift).toMatchObject({ fret: 2, source: 'UserConfirmed' });
  });

  it('doubles the beat grid without moving real-time timestamps', async () => {
    const before = eventById('evt_grid').event;
    await useStudioStore.getState().adjustBeatGrid({ tempoMultiplier: 2 });
    const after = eventById('evt_grid').event;
    expect(after?.onsetMs).toBe(before?.onsetMs);
    expect(after?.durationMs).toBe(before?.durationMs);
    expect(after?.onsetTick).toBe((before?.onsetTick ?? 0) * 2);
    expect(after?.durationTick).toBe((before?.durationTick ?? 0) * 2);
    expect(useStudioStore.getState().project?.timelineSync.tempoMap[0]?.bpm).toBe(240);
  });

  it('sets a loop and the guitar-out backing preset', () => {
    useStudioStore.getState().setLoopRange(1000, 3000);
    const practice = useStudioStore.getState().project?.practiceState;
    expect(practice).toMatchObject({ loopEnabled: true, loopStartMs: 1000, loopEndMs: 3000 });
    useStudioStore.getState().applyBackingNoGuitar();
    const mix = useStudioStore.getState().project?.practiceState.stemMix;
    expect(mix?.stem_guitar.muted).toBe(true);
    expect(mix?.stem_full.muted).toBe(true);
    expect(mix?.stem_backing.muted).toBe(false);
    expect(mix?.stem_bass.muted).toBe(true);
  });

  it('loads an offline demo and cancels a running local job', async () => {
    useStudioStore.getState().reset();
    useStudioStore.setState({ demoDelayMs: 40, backendOnline: false });
    const pending = useStudioStore.getState().loadDemo();
    await useStudioStore.getState().cancelJob();
    await pending;
    expect(useStudioStore.getState().job?.status).toBe('Cancelled');

    useStudioStore.getState().reset();
    await useStudioStore.getState().loadDemo('Bass');
    const project = useStudioStore.getState().project;
    expect(project?.tracks.length).toBeGreaterThan(0);
    expect(useStudioStore.getState().job?.status).toBe('Completed');
    expect(useStudioStore.getState().selectedTrackId).toBe('track_bass');
  });

  it('refuses YouTube import while the backend is offline', async () => {
    useStudioStore.getState().reset();
    await useStudioStore.getState().importYouTube('https://www.youtube.com/watch?v=abcdef', {});
    expect(useStudioStore.getState().project).toBeNull();
    expect(useStudioStore.getState().lastError).toMatch(/yt-dlp/);
  });

  it('steps past the last note and creates a note from a buffered fret', () => {
    const track = useStudioStore.getState().project?.tracks.find((item) => item.trackId === 'track_guitar');
    const last = [...(track?.events ?? [])].sort((a, b) => a.onsetTick - b.onsetTick).at(-1);
    expect(last).toBeTruthy();
    useStudioStore.getState().selectEvent(last?.eventId ?? '');
    const origin = useStudioStore.getState().cursorTick;
    useStudioStore.getState().moveCursor('right');
    expect(useStudioStore.getState().cursorTick).toBe(origin + 240);
    expect(useStudioStore.getState().selectedEventId).toBeNull();

    useStudioStore.getState().reset();
    const manual = buildManualProject({
      title: '手入力',
      artist: '',
      filename: 'take.wav',
      sourceType: 'AudioFile',
      sourceUriOrPath: 'take.wav',
      durationMs: 8000,
      sampleRate: 44100,
      hasVideoTrack: false,
      videoMeta: null,
      instrumentKind: 'Guitar',
      stringCount: 6,
    });
    useStudioStore.getState().hydrate(manual);
    useStudioStore.setState({ selectedEventId: null, selectedEventIds: [], cursorTick: 480, cursorStringIndex: 1 });
    useStudioStore.getState().inputFretDigit(1);
    expect(useStudioStore.getState().fretBuffer).toBe('1');
    useStudioStore.getState().commitFretBuffer();
    const created = useStudioStore.getState().project?.tracks[0]?.events[0];
    expect(created).toMatchObject({ onsetTick: 480, reviewStatus: 'UserConfirmed', pitchMidi: 65 });
    const assignment = useStudioStore.getState().project?.tracks[0]?.fingeringLayers.OriginalReproduction.assignments[created?.eventId ?? ''];
    expect(assignment).toMatchObject({ stringIndex: 1, fret: 1 });
  });

  it('keeps edits that arrive while a save request is in flight', async () => {
    const submitted = structuredClone(useStudioStore.getState().project);
    expect(submitted).toBeTruthy();
    useStudioStore.setState({ backendOnline: true, dirty: true });
    let release: (response: Response) => void = () => undefined;
    const pending = new Promise<Response>((resolve) => {
      release = resolve;
    });
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(() => pending);
    const saving = useStudioStore.getState().saveProject();
    useStudioStore.getState().changeFret('evt_suspect', 4);
    release(new Response(JSON.stringify(submitted), { status: 200, headers: { 'Content-Type': 'application/json' } }));
    await saving;
    expect(eventById('evt_suspect').event).toMatchObject({ pitchMidi: 68, reviewStatus: 'UserConfirmed' });
    expect(useStudioStore.getState().dirty).toBe(true);
    fetchMock.mockRestore();
  });
});

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function stubDownloads(): void {
  Object.defineProperty(URL, 'createObjectURL', {
    configurable: true,
    writable: true,
    value: () => 'blob:export',
  });
  Object.defineProperty(URL, 'revokeObjectURL', {
    configurable: true,
    writable: true,
    value: () => undefined,
  });
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined);
}

function serverFingering(project: Project, frets: Readonly<Record<string, number>>): RecomputeFingeringResponse {
  const source = project.tracks.find((track) => track.trackId === 'track_guitar');
  if (!source) {
    throw new Error('guitar track missing');
  }
  const track = structuredClone(source);
  track.name = 'サーバー名';
  track.events = track.events.map((event) => ({ ...event, onsetMs: 5, durationMs: 9 }));
  const layer = track.fingeringLayers[track.activeGenerationMode];
  for (const [eventId, fret] of Object.entries(frets)) {
    const current = layer.assignments[eventId] ?? {
      eventId,
      stringIndex: 1,
      fret: 0,
      finger: null,
      source: 'AutoEstimated' as const,
      confidence: 0.4,
    };
    layer.assignments[eventId] = { ...current, fret, source: 'AutoEstimated', confidence: 0.4 };
  }
  return { track, fingeringLayer: layer };
}

function serverBeatGrid(project: Project): AdjustBeatGridResponse {
  const timelineSync = structuredClone(project.timelineSync);
  const first = timelineSync.tempoMap[0];
  if (first) {
    timelineSync.tempoMap = [{ ...first, bpm: 180 }];
  }
  return {
    timelineSync,
    tracks: structuredClone(project.tracks).map((track) => ({
      ...track,
      name: 'サーバー名',
      events: track.events.map((event) => ({ ...event, onsetMs: 5, durationMs: 9, pitchMidi: 1 })),
    })),
  };
}

function holdFetch(matches: (url: string) => boolean): {
  calls: () => number;
  release: (body: unknown, status?: number) => void;
  finish: () => void;
} {
  let resolveResponse: (response: Response) => void = () => undefined;
  let settled = false;
  let calls = 0;
  const promise = new Promise<Response>((resolve) => {
    resolveResponse = resolve;
  });
  vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
    const url = String(input);
    calls += 1;
    if (matches(url)) {
      return promise;
    }
    return Promise.reject(new Error(`unexpected fetch ${url}`));
  });
  const release = (body: unknown, status = 200): void => {
    if (settled) {
      return;
    }
    settled = true;
    resolveResponse(jsonResponse(body, status));
  };
  return {
    calls: () => calls,
    release,
    finish: () => release({ message: 'stopped' }, 500),
  };
}

describe('analysis updates preload new stems', () => {
  const sources: FakeEventSource[] = [];

  class FakeEventSource {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSED = 2;
    readyState = FakeEventSource.OPEN;
    onerror: (() => void) | null = null;
    listeners = new Map<string, (event: Event) => void>();
    constructor(readonly url: string) {
      sources.push(this);
    }
    addEventListener(type: string, listener: (event: Event) => void): void {
      this.listeners.set(type, listener);
    }
    close(): void {
      this.readyState = FakeEventSource.CLOSED;
    }
  }

  beforeEach(() => {
    sources.length = 0;
    forgetStemBuffers();
    useStudioStore.getState().reset();
    vi.stubGlobal('EventSource', FakeEventSource);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    forgetStemBuffers();
  });

  async function openRunningAnalysis(): Promise<{ audioUrls: string[]; emit: (status: AnalysisJob['status']) => void }> {
    const full = buildDemoProject();
    const initial = structuredClone(projectAtStage(full, 'Ingest'));
    const updated = structuredClone(full);
    updated.stems = [
      ...updated.stems,
      {
        stemId: 'stem_pending',
        assetId: 'asset_demo',
        role: 'Other',
        label: '未完了',
        timeOffsetMs: 0,
        ready: false,
      },
    ];
    const audioUrls: string[] = [];
    const job = (status: AnalysisJob['status']): AnalysisJob => ({
      jobId: 'job_analysis',
      projectId: DEMO_PROJECT_ID,
      status,
      currentStage: status === 'Completed' ? 'Completed' : 'StemSeparation',
      progress: status === 'Completed' ? 1 : 0.4,
      message: 'separating',
      warnings: [],
      error: null,
      stageResults: {},
    });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      if (url.endsWith('/projects/demo') && method === 'POST') {
        return jsonResponse({ project: initial, job: job('Running') });
      }
      if (url.includes('/peaks')) {
        const stemId = /stems\/([^/]+)\/peaks/.exec(url)?.[1] ?? 'stem';
        return jsonResponse({ stemId, durationMs: full.mediaAsset.durationMs, buckets: 1, peaks: [0.42] });
      }
      if (url.includes('/spectrogram')) {
        const stemId = /stems\/([^/]+)\/spectrogram/.exec(url)?.[1] ?? 'stem';
        return jsonResponse({
          stemId,
          durationMs: full.mediaAsset.durationMs,
          minFreqHz: 20,
          maxFreqHz: 20000,
          frames: 1,
          bins: 1,
          magnitudes: [[0.2]],
        });
      }
      if (url.endsWith('/audio')) {
        audioUrls.push(url);
        return new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 });
      }
      if (method === 'GET' && url === `/api/v1/projects/${DEMO_PROJECT_ID}`) {
        return jsonResponse(updated);
      }
      return jsonResponse({ message: `unexpected ${method} ${url}` }, 404);
    });
    vi.spyOn(getAudioEngine(), 'peekContext').mockReturnValue({
      decodeAudioData: vi.fn(async () => ({ duration: 1 }) as AudioBuffer),
    } as unknown as AudioContext);
    useStudioStore.setState({ backendOnline: true });
    await useStudioStore.getState().loadDemo();
    await vi.waitFor(() => {
      expect(recallStemBuffer('stem_full')).toBeTruthy();
      expect(useStudioStore.getState().peaksByStem.stem_full?.peaks).toEqual([0.42]);
    });
    const source = sources.at(-1);
    if (!source) {
      throw new Error('job stream was not opened');
    }
    expect(source.url).toContain(`/projects/${DEMO_PROJECT_ID}/jobs/job_analysis/events`);
    return {
      audioUrls,
      emit: (status) => {
        source.listeners.get('progress')?.(new MessageEvent('progress', { data: JSON.stringify(job(status)) }));
      },
    };
  }

  it('publishes separated stems and preloads buffers that were not cached', async () => {
    const { audioUrls, emit } = await openRunningAnalysis();
    const before = audioUrls.length;
    emit('Completed');
    await vi.waitFor(() => {
      expect(recallStemBuffer('stem_guitar')).toBeTruthy();
      expect(useStudioStore.getState().peaksByStem.stem_guitar?.peaks).toEqual([0.42]);
    });
    const project = useStudioStore.getState().project;
    expect(project?.stems.some((stem) => stem.stemId === 'stem_guitar')).toBe(true);
    expect(project?.stems.some((stem) => stem.stemId === 'stem_pending')).toBe(true);
    expect(recallStemBuffer('stem_pending')).toBeNull();
    expect(audioUrls.slice(before).some((url) => url.includes('/stems/stem_guitar/audio'))).toBe(true);
    expect(audioUrls.some((url) => url.includes('stem_pending'))).toBe(false);
    expect(useStudioStore.getState().job?.status).toBe('Completed');
  });

  it('preloads newly ready stems without replacing a dirty project', async () => {
    const { audioUrls, emit } = await openRunningAnalysis();
    useStudioStore.getState().setTitle('手元のタイトル');
    const before = audioUrls.length;
    emit('Completed');
    await vi.waitFor(() => {
      expect(recallStemBuffer('stem_guitar')).toBeTruthy();
    });
    const project = useStudioStore.getState().project;
    expect(project?.title).toBe('手元のタイトル');
    expect(project?.stems.map((stem) => stem.stemId)).toEqual(['stem_full']);
    expect(useStudioStore.getState().peaksByStem.stem_guitar).toBeUndefined();
    expect(useStudioStore.getState().dirty).toBe(true);
    expect(audioUrls.slice(before).some((url) => url.includes('/stems/stem_guitar/audio'))).toBe(true);
    expect(audioUrls.some((url) => url.includes('stem_pending'))).toBe(false);
  });
});

describe('server edits keep intervening changes', () => {
  beforeEach(() => {
    useStudioStore.getState().reset();
    useStudioStore.getState().hydrate(buildDemoProject());
    useStudioStore.setState({ backendOnline: true });
  });

  it('merges server frets onto notes edited while retuning', async () => {
    const onset = eventById('evt_suspect').event?.onsetMs;
    const lowOnset = eventById('evt_low_e').event?.onsetMs;
    const held = holdFetch((url) => url.includes('recompute-fingering'));
    const pending = useStudioStore.getState().updateInstrument('track_guitar', { tuningPitches: [38, 45, 50, 55, 59, 64] });
    try {
      await vi.waitFor(() => expect(held.calls()).toBeGreaterThan(0));
      const sent = useStudioStore.getState().project;
      if (!sent) {
        throw new Error('project missing');
      }
      useStudioStore.getState().renameTrack('track_guitar', '介在編集');
      useStudioStore.getState().changeFret('evt_suspect', 4);
      held.release(serverFingering(sent, { evt_low_e: 11, evt_suspect: 1 }));
      await pending;
    } finally {
      held.finish();
    }
    expect(eventById('evt_suspect').track?.name).toBe('介在編集');
    expect(eventById('evt_suspect').event).toMatchObject({ pitchMidi: 68, reviewStatus: 'UserConfirmed', onsetMs: onset });
    expect(eventById('evt_suspect').assignment?.fret).toBe(4);
    expect(eventById('evt_low_e').assignment?.fret).toBe(11);
    expect(eventById('evt_low_e').event?.onsetMs).toBe(lowOnset);
    expect(eventById('evt_low_e').event?.durationMs).not.toBe(9);
    expect(eventById('evt_low_e').track?.instrumentProfile.tuningPitches[0]).toBe(38);
  });

  it('does not apply a stale fingering response after the edit was undone', async () => {
    const tuning = eventById('evt_low_e').track?.instrumentProfile.tuningPitches.slice();
    const fret = eventById('evt_low_e').assignment?.fret;
    const held = holdFetch((url) => url.includes('recompute-fingering'));
    const pending = useStudioStore.getState().updateInstrument('track_guitar', { tuningPitches: [38, 45, 50, 55, 59, 64] });
    try {
      await vi.waitFor(() => expect(held.calls()).toBeGreaterThan(0));
      const sent = useStudioStore.getState().project;
      if (!sent) {
        throw new Error('project missing');
      }
      useStudioStore.getState().undo();
      held.release(serverFingering(sent, { evt_low_e: 11 }));
      await pending;
    } finally {
      held.finish();
    }
    expect(eventById('evt_low_e').track?.instrumentProfile.tuningPitches).toEqual(tuning);
    expect(eventById('evt_low_e').assignment?.fret).toBe(fret);
  });

  it('ignores a fingering response after the editor switched projects', async () => {
    const manual = buildManualProject({
      title: '別プロジェクト',
      artist: '',
      filename: 'take.wav',
      sourceType: 'AudioFile',
      sourceUriOrPath: 'take.wav',
      durationMs: 8000,
      sampleRate: 44100,
      hasVideoTrack: false,
      videoMeta: null,
      instrumentKind: 'Guitar',
      stringCount: 6,
    });
    const held = holdFetch((url) => url.includes('recompute-fingering'));
    const pending = useStudioStore.getState().updateInstrument('track_guitar', { tuningPitches: [38, 45, 50, 55, 59, 64] });
    try {
      await vi.waitFor(() => expect(held.calls()).toBeGreaterThan(0));
      const sent = useStudioStore.getState().project;
      if (!sent) {
        throw new Error('project missing');
      }
      useStudioStore.getState().hydrate(manual);
      held.release(serverFingering(sent, { evt_low_e: 11 }));
      await pending;
    } finally {
      held.finish();
    }
    expect(useStudioStore.getState().project?.projectId).toBe(manual.projectId);
    expect(useStudioStore.getState().project?.title).toBe('別プロジェクト');
    expect(useStudioStore.getState().project?.tracks.some((track) => track.trackId === 'track_guitar')).toBe(false);
  });

  it('keeps a rename made while a tuning candidate is recomputed', async () => {
    const onset = eventById('evt_shift').event?.onsetMs;
    const held = holdFetch((url) => url.includes('recompute-fingering'));
    const pending = useStudioStore.getState().applyCandidate('hyp_tuning', 'tune_half');
    try {
      await vi.waitFor(() => expect(held.calls()).toBeGreaterThan(0));
      const sent = useStudioStore.getState().project;
      if (!sent) {
        throw new Error('project missing');
      }
      useStudioStore.getState().renameTrack('track_guitar', '候補の途中');
      useStudioStore.getState().changeFret('evt_shift', 3);
      held.release(serverFingering(sent, { evt_low_e: 11, evt_shift: 1 }));
      await pending;
    } finally {
      held.finish();
    }
    const shift = eventById('evt_shift');
    expect(shift.track?.name).toBe('候補の途中');
    expect(shift.assignment).toMatchObject({ fret: 3, source: 'UserConfirmed' });
    expect(shift.event?.onsetMs).toBe(onset);
    expect(shift.event?.reviewStatus).toBe('UserConfirmed');
    expect(eventById('evt_low_e').assignment?.fret).toBe(11);
    expect(useStudioStore.getState().project?.hypotheses.find((item) => item.hypothesisId === 'hyp_tuning')?.selectedCandidateId).toBe(
      'tune_half',
    );
    expect(shift.track?.instrumentProfile.tuningPitches).toEqual([39, 44, 49, 54, 58, 63]);
  });

  it('reticks from the server grid without dropping edits made during the request', async () => {
    const before = eventById('evt_grid').event;
    const suspectOnset = eventById('evt_suspect').event?.onsetMs;
    const held = holdFetch((url) => url.includes('adjust-beat-grid'));
    const pending = useStudioStore.getState().adjustBeatGrid({ tempoMultiplier: 2 });
    try {
      await vi.waitFor(() => expect(held.calls()).toBeGreaterThan(0));
      const sent = useStudioStore.getState().project;
      if (!sent) {
        throw new Error('project missing');
      }
      useStudioStore.getState().renameTrack('track_guitar', '拍の途中');
      useStudioStore.getState().changeFret('evt_suspect', 4);
      held.release(serverBeatGrid(sent));
      await pending;
    } finally {
      held.finish();
    }
    const grid = eventById('evt_grid').event;
    expect(grid?.onsetMs).toBe(before?.onsetMs);
    expect(grid?.durationMs).toBe(before?.durationMs);
    expect(grid?.onsetTick).toBe(1440);
    expect(useStudioStore.getState().project?.timelineSync.tempoMap[0]?.bpm).toBe(180);
    expect(eventById('evt_grid').track?.name).toBe('拍の途中');
    expect(eventById('evt_suspect').event).toMatchObject({
      onsetMs: suspectOnset,
      pitchMidi: 68,
      reviewStatus: 'UserConfirmed',
    });
    expect(eventById('evt_suspect').assignment?.fret).toBe(4);
    expect(eventById('evt_low_e').event?.pitchMidi).not.toBe(1);
  });
});

describe('exports flush unsaved edits', () => {
  beforeEach(() => {
    useStudioStore.getState().reset();
    useStudioStore.getState().hydrate(buildDemoProject());
    stubDownloads();
  });

  it('saves a dirty project before each online export and skips the save when clean', async () => {
    const calls: { method: string; url: string; body?: string }[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      const body = typeof init?.body === 'string' ? init.body : undefined;
      calls.push({ method, url, body });
      if (method === 'PUT') {
        return jsonResponse(JSON.parse(body ?? '{}'));
      }
      if (url.includes('/export/')) {
        return new Response(new Uint8Array([1, 2, 3]), {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Disposition': 'attachment; filename="out.bin"',
          },
        });
      }
      return jsonResponse({ message: 'missing' }, 404);
    });
    useStudioStore.setState({ backendOnline: true, dirty: false });
    await useStudioStore.getState().exportGp5File();
    expect(calls.map((call) => `${call.method} ${call.url}`)).toEqual([
      `POST /api/v1/projects/${DEMO_PROJECT_ID}/export/gp5`,
    ]);

    calls.length = 0;
    useStudioStore.getState().setTitle('書き出し前');
    await useStudioStore.getState().exportGp5File();
    expect(calls[0]?.method).toBe('PUT');
    expect(JSON.parse(calls[0]?.body ?? '{}').title).toBe('書き出し前');
    expect(calls[1]?.url).toBe(`/api/v1/projects/${DEMO_PROJECT_ID}/export/gp5`);

    calls.length = 0;
    useStudioStore.getState().setTitle('MIDI前');
    await useStudioStore.getState().exportMidiFile();
    expect(calls[0]?.method).toBe('PUT');
    expect(JSON.parse(calls[0]?.body ?? '{}').title).toBe('MIDI前');
    expect(calls[1]?.url).toBe(`/api/v1/projects/${DEMO_PROJECT_ID}/export/midi`);

    calls.length = 0;
    useStudioStore.getState().setTitle('音声前');
    await useStudioStore.getState().exportAudioFile({ mode: 'backing_no_guitar', format: 'wav' });
    expect(calls[0]?.method).toBe('PUT');
    expect(calls[1]?.url).toBe(`/api/v1/projects/${DEMO_PROJECT_ID}/export/audio`);

    calls.length = 0;
    useStudioStore.getState().setTitle('JSON前');
    await useStudioStore.getState().exportJsonFile();
    expect(calls[0]?.method).toBe('PUT');
    expect(JSON.parse(calls[0]?.body ?? '{}').title).toBe('JSON前');
    expect(calls[1]?.method).toBe('GET');
    expect(calls[1]?.url).toBe(`/api/v1/projects/${DEMO_PROJECT_ID}/export/project`);
    expect(useStudioStore.getState().dirty).toBe(false);
  });

  it('cancels online exports when the save fails', async () => {
    const calls: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      calls.push(`${init?.method ?? 'GET'} ${url}`);
      return jsonResponse({ message: 'disk full' }, 500);
    });
    useStudioStore.setState({ backendOnline: true });
    useStudioStore.getState().setTitle('未保存');
    await useStudioStore.getState().exportGp5File();
    await useStudioStore.getState().exportMidiFile();
    await useStudioStore.getState().exportAudioFile({ mode: 'custom_mix', format: 'wav' });
    await useStudioStore.getState().exportJsonFile();
    expect(calls.every((call) => call.startsWith('PUT '))).toBe(true);
    expect(useStudioStore.getState().lastError).toMatch(/中止/);
    expect(useStudioStore.getState().dirty).toBe(true);
    expect(useStudioStore.getState().project?.title).toBe('未保存');
  });

  it('exports the in-memory project offline without calling the server', async () => {
    stubDownloads();
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('offline'));
    useStudioStore.setState({ backendOnline: false });
    useStudioStore.getState().setTitle('手元の曲');
    await useStudioStore.getState().exportMidiFile();
    await useStudioStore.getState().exportJsonFile();
    await useStudioStore.getState().exportAudioFile({ mode: 'backing_no_guitar', format: 'wav' });
    await useStudioStore.getState().exportGp5File();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(useStudioStore.getState().lastError).toMatch(/Guitar Pro/);
    expect(useStudioStore.getState().project?.title).toBe('手元の曲');
  });
});
