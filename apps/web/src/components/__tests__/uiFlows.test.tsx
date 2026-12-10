import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../../api/client';
import { ExportMenu } from '../ExportMenu';
import { HomeScreen } from '../HomeScreen';
import { QuickEditPopover } from '../QuickEditPopover';
import { TopStudioBar } from '../TopStudioBar';
import { useStudioStore } from '../../store/useStudioStore';
import { PPQ, type GuitarScore, type Project } from '../../types/api';

function sampleProject(): Project {
  return {
    project_id: 'proj_demo',
    title: 'Neon Riff',
    artist: 'Tab Studio',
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
      duration_ms: 8000,
      sample_rate: 44100,
    },
    analysis: {
      mix_classification: 'band_mix',
      separation_engine: 'htdemucs_6s',
      beat_engine: 'librosa',
      transcriber_engine: 'guitar_dsp',
      device_used: 'cuda:0',
      elapsed_sec: 1.2,
    },
    capo_candidates: [],
    raw_notes: [],
    warnings: [],
    error: null,
    score: {
      ppq: PPQ,
      bpm: 120,
      time_signature: [4, 4],
      tempo_multiplier: 1,
      beat_offset: 0,
      setup: {
        tuning_name: 'Standard',
        open_strings_midi: [64, 59, 55, 50, 45, 40],
        capo_fret: 0,
        is_acoustic: false,
        fingering_mode: 'standard',
      },
      beat_anchors: [{ tick: 0, time_ms: 0 }],
      measures: [
        {
          index: 0,
          start_tick: 0,
          numerator: 4,
          denominator: 4,
          bpm: 120,
          chords: [{ tick: 0, label: 'E5', root_pc: 4, quality: '5', confidence: 0.9 }],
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
                  velocity: 92,
                  confidence: 0.91,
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

describe('Studio UI flows', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useStudioStore.setState({
      view: 'home',
      health: {
        status: 'ok',
        cuda_available: true,
        gpu_name: 'NVIDIA GeForce RTX 3060 Ti',
        ffmpeg_available: true,
      },
      models: {
        device: 'cuda:0',
        gpu_name: 'NVIDIA GeForce RTX 3060 Ti',
        active_transcriber: 'guitar_dsp',
        available_transcribers: [
          { id: 'guitar_dsp', name: 'Guitar DSP', kind: 'dsp', available: true, is_custom: false },
          { id: 'custom:colab_v1', name: 'Colab Acoustic v1', kind: 'custom', available: true, is_custom: true },
        ],
      },
      projects: [],
      activeProjectId: null,
      activeProject: null,
      selectedNote: null,
      showDualTracks: false,
      lastCorpusSave: null,
      errorBanner: null,
      toast: null,
    });
  });

  it('HomeScreen shows GPU badge, submits YouTube URL, and launches demo', async () => {
    const user = userEvent.setup();
    const createUrlSpy = vi
      .spyOn(apiClient, 'createFromUrl')
      .mockResolvedValue({ project_id: 'p_url', job_id: 'j_1' });
    const createDemoSpy = vi
      .spyOn(apiClient, 'createDemo')
      .mockResolvedValue({ project_id: 'p_demo', job_id: 'j_2' });
    vi.spyOn(apiClient, 'getJob').mockResolvedValue({
      project_id: 'p_url',
      stage: 'ingest',
      progress: 0.2,
      message: 'downloading',
    });

    render(<HomeScreen />);

    expect(screen.getByText('NVIDIA GeForce RTX 3060 Ti')).toBeInTheDocument();

    await user.click(screen.getByRole('radio', { name: 'アコギ・ソロギター' }));
    const input = screen.getByLabelText('YouTube URL');
    await user.type(input, 'https://www.youtube.com/watch?v=dQw4w9WgXcQ');
    await user.click(screen.getByRole('button', { name: 'TABを自動採譜' }));

    expect(createUrlSpy).toHaveBeenCalledWith({
      url: 'https://www.youtube.com/watch?v=dQw4w9WgXcQ',
      style_hint: 'solo_guitar',
      transcriber: 'guitar_dsp',
    });

    await user.click(screen.getByRole('button', { name: 'デモ曲 (エレキ)' }));
    expect(createDemoSpy).toHaveBeenCalledWith('electric_band');
  });

  it('QuickEditPopover triggers same-pitch string shift, articulation toggle, and delete', async () => {
    const user = userEvent.setup();
    const proj = sampleProject();
    useStudioStore.setState({
      view: 'studio',
      activeProjectId: proj.project_id,
      activeProject: proj,
      selectedNote: { measureIndex: 0, beatId: 'b0', noteId: 'n1' },
    });

    const patchSpy = vi.spyOn(apiClient, 'patchScore').mockResolvedValue(proj);

    render(<QuickEditPopover />);

    expect(screen.getByRole('button', { name: '1弦 0f' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '2弦 5f' })).toBeInTheDocument();

    // Click same-pitch string shift chip 2弦 5f
    await user.click(screen.getByRole('button', { name: '2弦 5f' }));
    expect(patchSpy).toHaveBeenCalledWith('proj_demo', {
      action: 'shift_string',
      note_id: 'n1',
      target_string: 2,
    });

    // Toggle H/P articulation
    await user.click(screen.getByRole('button', { name: 'H/P' }));
    expect(patchSpy).toHaveBeenCalledWith(
      'proj_demo',
      expect.objectContaining({
        action: 'update_note',
        note_id: 'n1',
        articulations: ['hammer_on'],
      })
    );

    // Delete ghost note
    await user.click(screen.getByRole('button', { name: 'ゴースト音を削除' }));
    expect(patchSpy).toHaveBeenCalledWith('proj_demo', {
      action: 'update_note',
      note_id: 'n1',
      delete: true,
    });
  });

  it('ExportMenu renders GP5/MIDI/WAV/ZIP links, triggers print, and saves to Colab corpus', async () => {
    const user = userEvent.setup();
    const proj = sampleProject();
    useStudioStore.setState({
      view: 'studio',
      activeProjectId: proj.project_id,
      activeProject: proj,
    });

    const saveCorpusSpy = vi.spyOn(apiClient, 'saveToCorpus').mockResolvedValue({
      corpus_path: 'data/training_corpus/proj_demo',
      saved_at: '2026-01-01T00:00:00Z',
      locked_note_count: 5,
    });
    const onPrint = vi.fn();

    render(<ExportMenu onPrintPdf={onPrint} />);

    await user.click(screen.getByRole('button', { name: 'エクスポート' }));

    const gp5Link = screen.getByRole('menuitem', { name: /Guitar Pro \(\.gp5\)/ });
    expect(gp5Link).toHaveAttribute('href', '/api/projects/proj_demo/export/gp5');

    const midiLink = screen.getByRole('menuitem', { name: /MIDI \(\.mid\)/ });
    expect(midiLink).toHaveAttribute('href', '/api/projects/proj_demo/export/midi');

    await user.click(screen.getByRole('menuitem', { name: /Colab教師データとして保存/ }));
    expect(saveCorpusSpy).toHaveBeenCalledWith('proj_demo');
    expect(await screen.findByText(/保存済み \(確定音符 5件\)/)).toBeInTheDocument();

    await user.click(screen.getByRole('menuitem', { name: /PDF \/ 印刷/ }));
    expect(onPrint).toHaveBeenCalledTimes(1);
  });

  it('QuickEditPopover supports P.M., Vibrato, Tap, and inline Bend preset selection', async () => {
    const user = userEvent.setup();
    const proj = sampleProject();
    useStudioStore.setState({
      view: 'studio',
      activeProjectId: proj.project_id,
      activeProject: proj,
      selectedNote: { measureIndex: 0, beatId: 'b0', noteId: 'n1' },
    });

    const patchSpy = vi
      .spyOn(apiClient, 'patchScore')
      .mockImplementation(async () => useStudioStore.getState().activeProject!);

    render(<QuickEditPopover />);

    await user.click(screen.getByRole('button', { name: 'P.M.' }));
    expect(patchSpy).toHaveBeenLastCalledWith(
      'proj_demo',
      expect.objectContaining({
        action: 'update_note',
        note_id: 'n1',
        articulations: ['palm_mute'],
      })
    );

    await user.click(screen.getByRole('button', { name: 'Vibrato' }));
    expect(patchSpy).toHaveBeenLastCalledWith(
      'proj_demo',
      expect.objectContaining({
        action: 'update_note',
        note_id: 'n1',
        articulations: ['palm_mute', 'vibrato'],
      })
    );

    await user.click(screen.getByRole('button', { name: 'Tap' }));
    expect(patchSpy).toHaveBeenLastCalledWith(
      'proj_demo',
      expect.objectContaining({
        action: 'update_note',
        note_id: 'n1',
        articulations: ['palm_mute', 'vibrato', 'tap'],
      })
    );

    // Enable Bend -> reveals inline preset row
    await user.click(screen.getByRole('button', { name: 'Bend' }));
    expect(screen.getByRole('group', { name: 'チョーキング量' })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: '1/2戻し' }));
    expect(patchSpy).toHaveBeenLastCalledWith(
      'proj_demo',
      expect.objectContaining({
        action: 'update_note',
        note_id: 'n1',
        bend_semitones: 0.5,
        bend_release: true,
      })
    );

    await user.click(screen.getByRole('button', { name: 'Full' }));
    expect(patchSpy).toHaveBeenLastCalledWith(
      'proj_demo',
      expect.objectContaining({
        action: 'update_note',
        note_id: 'n1',
        bend_semitones: 1.0,
        bend_release: false,
      })
    );

    await user.click(screen.getByRole('button', { name: 'なし' }));
    expect(patchSpy).toHaveBeenLastCalledWith(
      'proj_demo',
      expect.objectContaining({
        action: 'update_note',
        note_id: 'n1',
        bend_semitones: null,
        bend_release: false,
      })
    );
  });

  it('TopStudioBar renders track selector and dual-track toggle when multiple tracks exist', async () => {
    const user = userEvent.setup();
    const baseProj = sampleProject();
    const leadScore: GuitarScore = { ...baseProj.score, bpm: 124 };
    const rhythmScore: GuitarScore = { ...baseProj.score, bpm: 120 };
    const multiProj: Project = {
      ...baseProj,
      active_track_id: 'trk_main',
      tracks: [
        { track_id: 'trk_main', role: 'main', name: 'Main Guitar', score: baseProj.score },
        { track_id: 'trk_lead', role: 'lead', name: 'Lead Guitar', score: leadScore },
        { track_id: 'trk_rhythm', role: 'rhythm', name: 'Rhythm Guitar', score: rhythmScore },
      ],
    };

    useStudioStore.setState({
      view: 'studio',
      activeProjectId: multiProj.project_id,
      activeProject: multiProj,
      showDualTracks: false,
    });

    const patchSpy = vi.spyOn(apiClient, 'patchScore').mockResolvedValue({
      ...multiProj,
      active_track_id: 'trk_lead',
      score: leadScore,
    });

    render(<TopStudioBar onPrintPdf={vi.fn()} />);

    const trackGroup = screen.getByRole('group', { name: 'パート切替' });
    expect(trackGroup).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Main統合' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('button', { name: 'Lead' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Rhythm' })).toBeInTheDocument();

    const dualBtn = screen.getByRole('button', { name: '2段表示' });
    await user.click(dualBtn);
    expect(useStudioStore.getState().showDualTracks).toBe(true);
    expect(dualBtn).toHaveAttribute('aria-pressed', 'true');

    await user.click(screen.getByRole('button', { name: 'Lead' }));
    expect(useStudioStore.getState().showDualTracks).toBe(false);
    expect(patchSpy).toHaveBeenCalledWith('proj_demo', {
      action: 'select_track',
      track_id: 'trk_lead',
    });
  });
});
