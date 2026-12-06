import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { useStudioHotkeys } from '../hooks/useStudioHotkeys';
import { buildDemoProject } from '../store/demoProject';
import { useStudioStore } from '../store/useStudioStore';
import { AnalysisProgressBanner } from './AnalysisProgressBanner';
import { FretboardView } from './FretboardView';
import { LaunchScreen } from './LaunchScreen';
import { MixerBar } from './MixerBar';
import { TabEditor } from './TabEditor';

function Harness() {
  useStudioHotkeys();
  return (
    <>
      <TabEditor />
      <FretboardView />
      <MixerBar />
    </>
  );
}

describe('studio surfaces', () => {
  beforeEach(() => {
    useStudioStore.getState().reset();
    useStudioStore.getState().hydrate(buildDemoProject());
    useStudioStore.getState().setPlayheadFromEngine(0);
  });

  it('renders tab notes, highlights low confidence, and edits from the keyboard', () => {
    render(<Harness />);
    const suspect = screen.getByTestId('tab-note-evt_suspect');
    expect(suspect).toHaveAttribute('data-fret', '6');
    expect(suspect).toHaveAttribute('data-tone', 'low');
    fireEvent.click(suspect);
    fireEvent.keyDown(window, { code: 'Digit5', key: '5' });
    expect(screen.getByTestId('tab-note-evt_suspect')).toHaveAttribute('data-fret', '5');
    expect(screen.getByTestId('tab-note-evt_suspect')).toHaveAttribute('data-status', 'UserConfirmed');
    fireEvent.click(screen.getByTestId('tab-note-evt_shift'));
    fireEvent.keyDown(window, { code: 'ArrowUp', key: 'ArrowUp', shiftKey: true });
    expect(screen.getByTestId('tab-note-evt_shift')).toHaveAttribute('data-string', '2');
    expect(screen.getByTestId('tab-note-evt_shift')).toHaveAttribute('data-fret', '3');
  });

  it('renders notes while a live analysis project still has no fingering layer', () => {
    const project = buildDemoProject();
    for (const track of project.tracks) {
      track.fingeringLayers = {} as typeof track.fingeringLayers;
    }
    useStudioStore.getState().hydrate(project);
    render(<Harness />);
    expect(screen.getByTestId('tab-editor')).toBeInTheDocument();
    expect(screen.getByTestId('tab-note-evt_suspect')).toBeInTheDocument();
    expect(screen.getByTestId('fretboard')).toBeInTheDocument();
  });

  it('shows the current fret and a lookahead hint on the fretboard', () => {
    render(<Harness />);
    expect(screen.getByTestId('fretboard')).toBeInTheDocument();
    expect(screen.getAllByTestId(/^string-/)).toHaveLength(6);
    expect(screen.getByTestId('fret-dot-evt_low_e')).toBeInTheDocument();
    expect(screen.getByTestId('fret-next-evt_intro_1a')).toBeInTheDocument();
  });

  it('applies the guitar-out backing preset from the mixer', () => {
    render(<Harness />);
    fireEvent.click(screen.getByRole('button', { name: 'ギター抜きバッキング' }));
    expect(screen.getByRole('button', { name: 'ギター ミュート' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('button', { name: 'ギター抜き ミュート' })).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByRole('button', { name: 'ベース ミュート' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('shows a persistent DSP fallback badge and reason after analysis completes', () => {
    const project = buildDemoProject();
    project.analysisMetadata = {
      requestedBackends: { separationBackend: 'auto', transcriptionBackend: 'auto' },
      activeBackends: {
        StemSeparation: 'dsp-mid-side-hpss',
        NoteTranscription: 'basic-pitch-onnx',
        RhythmAndStructure: 'librosa-beat-chroma',
      },
      fallbackUsed: true,
      fallbackReasons: ['StemSeparation: demucs unavailable (demucs not installed); fell back to dsp-mid-side-hpss.'],
      warnings: ['StemSeparation: demucs unavailable (demucs not installed); fell back to dsp-mid-side-hpss.'],
    };
    useStudioStore.getState().hydrate(project);
    render(<AnalysisProgressBanner />);
    expect(screen.getByTestId('fallback-warning-banner')).toBeInTheDocument();
    expect(screen.getByTestId('fallback-badge')).toHaveTextContent('DSPフォールバック使用中');
    expect(screen.getByText(/StemSeparation: demucs unavailable/)).toBeInTheDocument();
    expect(screen.getByText(/採譜: basic-pitch-onnx/)).toBeInTheDocument();
  });

  it('displays ML runtime health details and sends selected backends from launch screen', async () => {
    useStudioStore.getState().reset();
    const loadDemoSpy = vi.fn(async () => undefined);
    useStudioStore.setState({
      backendOnline: true,
      capabilities: {
        demucs: false,
        basicPitch: true,
        librosa: true,
        ytDlp: false,
        ffmpeg: true,
      },
      mlRuntime: {
        device: 'cpu',
        onnxRuntimeAvailable: true,
        onnxProviders: ['CPUExecutionProvider'],
        defaultTranscriptionBackend: 'auto',
        defaultSeparationBackend: 'auto',
        transcription: {
          backend: 'basic-pitch-onnx',
          packageAvailable: true,
          onnxModelReady: true,
          modelLoaded: true,
          inferenceVerified: true,
          modelPath: '/cache/nmp.onnx',
          device: 'cpu',
          reason: null,
        },
        separation: {
          backend: 'demucs',
          packageAvailable: false,
          modelReady: false,
          inferenceVerified: false,
          device: 'cpu',
          reason: 'demucs, torch not installed',
        },
        rhythm: {
          backend: 'librosa-beat-chroma',
          packageAvailable: true,
          reason: null,
        },
      },
      loadDemo: loadDemoSpy,
    });
    render(<LaunchScreen />);
    expect(screen.getByTestId('capability-basicPitch')).toHaveTextContent('Basic Pitch ONNX (cpu)');
    expect(screen.getByTestId('ml-runtime-notice')).toHaveTextContent('demucs, torch not installed');
    fireEvent.change(screen.getByLabelText('採譜エンジン'), { target: { value: 'dsp' } });
    fireEvent.change(screen.getByLabelText('音源分離'), { target: { value: 'dsp' } });
    fireEvent.click(screen.getByRole('button', { name: 'デモ曲で試す' }));
    expect(loadDemoSpy).toHaveBeenCalledWith('Guitar', {
      transcriptionBackend: 'dsp',
      separationBackend: 'dsp',
    });
    fireEvent.change(screen.getByLabelText('音源分離'), { target: { value: 'none' } });
    fireEvent.click(screen.getByRole('button', { name: 'デモ曲で試す' }));
    expect(loadDemoSpy).toHaveBeenLastCalledWith('Guitar', {
      transcriptionBackend: 'dsp',
      separationBackend: 'none',
    });
    expect(screen.getByRole('option', { name: '分離なし (原音をギター)' })).toBeInTheDocument();
  });

  it('does not mark an explicit none-bypass separation as a DSP fallback', () => {
    const project = buildDemoProject();
    project.analysisMetadata = {
      requestedBackends: { separationBackend: 'none', transcriptionBackend: 'basic-pitch-onnx' },
      activeBackends: {
        StemSeparation: 'none-bypass',
        NoteTranscription: 'basic-pitch-onnx',
        RhythmAndStructure: 'librosa-beat-chroma',
      },
      fallbackUsed: false,
      fallbackReasons: [],
      warnings: [],
    };
    useStudioStore.getState().hydrate(project);
    render(<AnalysisProgressBanner />);
    expect(screen.queryByTestId('fallback-warning-banner')).not.toBeInTheDocument();
    expect(screen.queryByTestId('fallback-badge')).not.toBeInTheDocument();
  });
});
