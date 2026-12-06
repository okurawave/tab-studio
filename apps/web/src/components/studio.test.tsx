import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { useStudioHotkeys } from '../hooks/useStudioHotkeys';
import { buildDemoProject } from '../store/demoProject';
import { useStudioStore } from '../store/useStudioStore';
import { FretboardView } from './FretboardView';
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
});
