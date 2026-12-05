import { beforeEach, describe, expect, it, vi } from 'vitest';
import { buildDemoProject } from './demoProject';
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
