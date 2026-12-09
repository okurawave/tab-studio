import { beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../../api/client';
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
});
