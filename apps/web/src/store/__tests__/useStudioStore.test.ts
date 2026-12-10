import { beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../../api/client';
import { SyncPlayerEngine } from '../../audio/SyncPlayerEngine';
import { PPQ, type Project } from '../../types/api';
import { useStudioStore } from '../useStudioStore';

function makeProject(): Project {
  return {
    project_id: 'proj_1',
    title: 'Test Song',
    artist: 'Tester',
    source_url: null,
    source_type: 'demo',
    style_hint: 'electric_band',
    status: 'ready',
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
    media: {
      has_full_mix: true,
      has_guitar: true,
      has_backing: true,
      has_video: false,
      duration_ms: 4000,
      sample_rate: 44100,
    },
    analysis: {
      mix_classification: 'band_mix',
      separation_engine: 'htdemucs_6s',
      beat_engine: 'librosa',
      transcriber_engine: 'guitar_dsp',
      device_used: 'cuda:0',
      elapsed_sec: 1.5,
    },
    capo_candidates: [
      {
        tuning_name: 'Standard',
        open_strings_midi: [64, 59, 55, 50, 45, 40],
        capo_fret: 0,
        playability_score: 0.92,
        reason: 'Open E chords fit cleanly',
      },
    ],
    raw_notes: [],
    warnings: [],
    error: null,
    score: {
      ppq: PPQ,
      bpm: 120,
      time_signature: [4, 4],
      tempo_multiplier: 1.0,
      beat_offset: 0,
      setup: {
        tuning_name: 'Standard',
        open_strings_midi: [64, 59, 55, 50, 45, 40],
        capo_fret: 0,
        is_acoustic: false,
        fingering_mode: 'standard',
      },
      beat_anchors: [
        { tick: 0, time_ms: 0 },
        { tick: 3840, time_ms: 2000 },
      ],
      measures: [
        {
          index: 0,
          start_tick: 0,
          numerator: 4,
          denominator: 4,
          bpm: 120,
          chords: [{ tick: 0, label: 'Em', root_pc: 4, quality: 'm', confidence: 0.9 }],
          beats: [
            {
              beat_id: 'b0',
              start_tick: 0,
              duration_tick: 960,
              tuplet: null,
              dotted: false,
              is_rest: false,
              strum_direction: null,
              notes: [
                {
                  note_id: 'n1',
                  pitch_midi: 64,
                  string_number: 1,
                  fret: 0,
                  velocity: 90,
                  confidence: 0.9,
                  tied_from_prev: false,
                  articulations: [],
                  user_locked: false,
                },
              ],
            },
          ],
        },
      ],
    },
  };
}

describe('useStudioStore', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useStudioStore.setState({
      view: 'studio',
      activeProjectId: 'proj_1',
      activeProject: makeProject(),
      pastScores: [],
      futureScores: [],
      selectedNote: { measureIndex: 0, beatId: 'b0', noteId: 'n1' },
      loopStartMeasure: null,
      loopEndMeasure: null,
      showDualTracks: false,
      toast: null,
    });
  });

  it('updates a note, shifts string preserving pitch, and supports Undo/Redo', async () => {
    const patchSpy = vi
      .spyOn(apiClient, 'patchScore')
      .mockImplementation(async (_id, payload) => {
        const current = useStudioStore.getState().activeProject!;
        if (payload.action === 'replace_score') {
          return { ...current, score: payload.score };
        }
        return current;
      });

    // Shift string 1 (0f, E4=64) -> string 2 (5f, E4=64)
    await useStudioStore.getState().shiftNoteString('n1', { target_string: 2 });

    let note = useStudioStore.getState().activeProject!.score.measures[0].beats[0].notes[0];
    expect(note.string_number).toBe(2);
    expect(note.fret).toBe(5);
    expect(note.pitch_midi).toBe(64);
    expect(note.user_locked).toBe(true);
    expect(useStudioStore.getState().pastScores.length).toBe(1);

    // Edit fret to 7 (F#4=66)
    await useStudioStore.getState().updateNote('n1', { fret: 7 });
    note = useStudioStore.getState().activeProject!.score.measures[0].beats[0].notes[0];
    expect(note.fret).toBe(7);
    expect(note.pitch_midi).toBe(66);
    expect(useStudioStore.getState().pastScores.length).toBe(2);

    // Undo -> back to string 2, fret 5
    await useStudioStore.getState().undo();
    note = useStudioStore.getState().activeProject!.score.measures[0].beats[0].notes[0];
    expect(note.string_number).toBe(2);
    expect(note.fret).toBe(5);
    expect(useStudioStore.getState().futureScores.length).toBe(1);

    // Undo again -> back to original string 1, fret 0
    await useStudioStore.getState().undo();
    note = useStudioStore.getState().activeProject!.score.measures[0].beats[0].notes[0];
    expect(note.string_number).toBe(1);
    expect(note.fret).toBe(0);
    expect(useStudioStore.getState().futureScores.length).toBe(2);

    // Redo -> forward to string 2, fret 5
    await useStudioStore.getState().redo();
    note = useStudioStore.getState().activeProject!.score.measures[0].beats[0].notes[0];
    expect(note.string_number).toBe(2);
    expect(note.fret).toBe(5);

    expect(patchSpy).toHaveBeenCalledTimes(5);
  });

  it('sets and clears A-B measure loop range cleanly', () => {
    useStudioStore.getState().setLoopMeasures(0, 0);
    expect(useStudioStore.getState().loopStartMeasure).toBe(0);
    expect(useStudioStore.getState().loopEndMeasure).toBe(0);

    useStudioStore.getState().clearLoopMeasures();
    expect(useStudioStore.getState().loopStartMeasure).toBeNull();
    expect(useStudioStore.getState().loopEndMeasure).toBeNull();
  });

  it('selects tracks optimistically, forwards track_id on mutations, and rolls back on failure', async () => {
    const baseProj = makeProject();
    const leadScore = JSON.parse(JSON.stringify(baseProj.score));
    leadScore.measures[0].beats[0].notes[0].note_id = 'n_lead';
    leadScore.measures[0].beats[0].notes[0].fret = 12;
    leadScore.measures[0].beats[0].notes[0].pitch_midi = 76;

    const multiProj: Project = {
      ...baseProj,
      active_track_id: 'trk_main',
      tracks: [
        { track_id: 'trk_main', role: 'main', name: 'Main Guitar', score: baseProj.score },
        { track_id: 'trk_lead', role: 'lead', name: 'Lead Guitar', score: leadScore },
      ],
    };

    useStudioStore.setState({ activeProject: multiProj });

    const patchSpy = vi
      .spyOn(apiClient, 'patchScore')
      .mockImplementation(async (_id, payload) => {
        if (payload.action === 'select_track') {
          return {
            ...multiProj,
            active_track_id: payload.track_id,
            score: leadScore,
          };
        }
        return useStudioStore.getState().activeProject!;
      });

    await useStudioStore.getState().selectTrack('trk_lead');
    expect(patchSpy).toHaveBeenCalledWith('proj_1', {
      action: 'select_track',
      track_id: 'trk_lead',
    });
    expect(useStudioStore.getState().activeProject?.active_track_id).toBe('trk_lead');
    expect(useStudioStore.getState().activeProject?.score.measures[0].beats[0].notes[0].note_id).toBe(
      'n_lead'
    );

    await useStudioStore.getState().updateNote('n_lead', {
      articulations: ['bend'],
      bend_semitones: 0.5,
      bend_release: true,
    });
    expect(patchSpy).toHaveBeenLastCalledWith('proj_1', {
      action: 'update_note',
      note_id: 'n_lead',
      articulations: ['bend'],
      bend_semitones: 0.5,
      bend_release: true,
      track_id: 'trk_lead',
    });

    // Rollback on selectTrack failure
    patchSpy.mockRejectedValueOnce(new Error('network down'));
    await useStudioStore.getState().selectTrack('trk_main');
    expect(useStudioStore.getState().activeProject?.active_track_id).toBe('trk_lead');
    expect(useStudioStore.getState().toast?.kind).toBe('error');
  });

  it('SyncPlayerEngine synthesizes bend glide, vibrato LFO, and palm-mute lowpass damping', () => {
    const originalAudioContext = window.AudioContext;
    const oscs: Array<{
      type: string;
      frequency: { setValueAtTime: ReturnType<typeof vi.fn>; linearRampToValueAtTime: ReturnType<typeof vi.fn>; exponentialRampToValueAtTime: ReturnType<typeof vi.fn> };
      detune: { setValueAtTime: ReturnType<typeof vi.fn> };
    }> = [];
    const filters: Array<{
      frequency: { setValueAtTime: ReturnType<typeof vi.fn>; exponentialRampToValueAtTime: ReturnType<typeof vi.fn> };
    }> = [];

    class FakeAudioContext {
      currentTime = 1.0;
      state = 'running';
      destination = {};
      createGain() {
        return {
          gain: {
            value: 1,
            setValueAtTime: vi.fn(),
            linearRampToValueAtTime: vi.fn(),
            exponentialRampToValueAtTime: vi.fn(),
            setTargetAtTime: vi.fn(),
          },
          connect: vi.fn(),
        };
      }
      createOscillator() {
        const osc = {
          type: 'sine',
          frequency: {
            setValueAtTime: vi.fn(),
            linearRampToValueAtTime: vi.fn(),
            exponentialRampToValueAtTime: vi.fn(),
          },
          detune: { setValueAtTime: vi.fn() },
          connect: vi.fn(),
          start: vi.fn(),
          stop: vi.fn(),
        };
        oscs.push(osc);
        return osc;
      }
      createBiquadFilter() {
        const f = {
          type: 'lowpass',
          Q: { value: 1 },
          frequency: {
            setValueAtTime: vi.fn(),
            exponentialRampToValueAtTime: vi.fn(),
          },
          connect: vi.fn(),
        };
        filters.push(f);
        return f;
      }
      resume = vi.fn().mockResolvedValue(undefined);
      close = vi.fn().mockResolvedValue(undefined);
    }

    window.AudioContext = FakeAudioContext as unknown as typeof AudioContext;
    try {
      const engine = new SyncPlayerEngine();
      // Bend + release + vibrato
      engine.previewNote(64, false, {
        bendSemitones: 1.0,
        bendRelease: true,
        isVibrato: true,
      });
      // oscs[0]=fund, oscs[1]=harm, oscs[2]=vibrato LFO (5.5Hz)
      expect(oscs[0].frequency.linearRampToValueAtTime).toHaveBeenCalledTimes(2);
      expect(oscs[2].frequency.setValueAtTime).toHaveBeenCalledWith(5.5, expect.any(Number));

      // Palm mute uses lowpass <= 650Hz
      engine.previewNote(40, false, { isPalmMute: true });
      const pmCutoffArg = filters[filters.length - 1].frequency.setValueAtTime.mock.calls[0][0];
      expect(pmCutoffArg).toBeLessThanOrEqual(650);
      engine.dispose();
    } finally {
      window.AudioContext = originalAudioContext;
    }
  });
});
