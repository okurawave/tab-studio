import { useEffect } from 'react';
import type { DurationKind } from '../utils/music';
import { isTypingTarget, matchShortcut, type ParsedShortcut, type ShortcutAction } from '../utils/shortcuts';
import { useStudioStore } from '../store/useStudioStore';

function editsBlocked(): boolean {
  const state = useStudioStore.getState();
  return state.uiMode === 'practice' || (state.project?.practiceState.transposeSemitones ?? 0) !== 0;
}

function durationAction(action: ShortcutAction): DurationKind | null {
  if (action === 'durationWhole') {
    return 'whole';
  }
  if (action === 'durationHalf') {
    return 'half';
  }
  if (action === 'durationQuarter') {
    return 'quarter';
  }
  if (action === 'durationEighth') {
    return 'eighth';
  }
  if (action === 'durationSixteenth') {
    return 'sixteenth';
  }
  if (action === 'durationThirtySecond') {
    return 'thirtySecond';
  }
  return null;
}

export function dispatchShortcut(parsed: ParsedShortcut): boolean {
  const store = useStudioStore.getState();
  const action = parsed.action;
  const duration = durationAction(action);
  if (duration) {
    if (editsBlocked()) {
      return true;
    }
    store.setDurationKind(duration);
    return true;
  }
  switch (action) {
    case 'playPause':
      store.togglePlayback();
      return true;
    case 'stop':
      store.stopPlayback();
      return true;
    case 'loopToggle':
      store.toggleLoop();
      return true;
    case 'setLoopA':
      store.setLoopPoint('a');
      return true;
    case 'setLoopB':
      store.setLoopPoint('b');
      return true;
    case 'returnToLoop':
      store.returnToLoop();
      return true;
    case 'rateUp5':
      store.nudgePlaybackRate(0.05);
      return true;
    case 'rateDown5':
      store.nudgePlaybackRate(-0.05);
      return true;
    case 'rateUp10':
      store.nudgePlaybackRate(0.1);
      return true;
    case 'rateDown10':
      store.nudgePlaybackRate(-0.1);
      return true;
    case 'prevMeasure':
      store.jumpMeasure(-1);
      return true;
    case 'nextMeasure':
      store.jumpMeasure(1);
      return true;
    case 'guitarMute':
      store.toggleGuitarMute();
      return true;
    case 'guitarSolo':
      store.toggleGuitarSolo();
      return true;
    case 'nextLowConfidence':
      store.jumpToNextLowConfidence();
      return true;
    case 'stringShiftUp':
      if (!editsBlocked()) {
        store.shiftSelectedString('up');
      }
      return true;
    case 'stringShiftDown':
      if (!editsBlocked()) {
        store.shiftSelectedString('down');
      }
      return true;
    case 'undo':
      store.undo();
      return true;
    case 'redo':
      store.redo();
      return true;
    case 'moveLeft':
      store.moveCursor('left');
      return true;
    case 'moveRight':
      store.moveCursor('right');
      return true;
    case 'moveUp':
      store.moveCursor('up');
      return true;
    case 'moveDown':
      store.moveCursor('down');
      return true;
    case 'fretDigit':
      if (!editsBlocked() && parsed.digit !== undefined) {
        store.inputFretDigit(parsed.digit);
      }
      return true;
    case 'durationDotted':
      if (!editsBlocked()) {
        store.toggleDotted();
      }
      return true;
    case 'durationTriplet':
      if (!editsBlocked()) {
        store.toggleTriplet();
      }
      return true;
    case 'toggleRest':
      if (!editsBlocked()) {
        store.toggleRest();
      }
      return true;
    case 'tie':
      if (!editsBlocked()) {
        store.tieSelected();
      }
      return true;
    case 'deleteNote':
      if (!editsBlocked()) {
        store.deleteSelected();
      }
      return true;
    case 'toggleArticulation':
      if (!editsBlocked() && parsed.articulation) {
        store.toggleArticulation(parsed.articulation);
      }
      return true;
    case 'toggleUiMode':
      store.toggleUiMode();
      return true;
    case 'closeOverlay':
      if (store.exportOpen) {
        store.setExportOpen(false);
      } else if (store.helpOpen) {
        store.setHelpOpen(false);
      } else if (store.lastError) {
        store.dismissError();
      }
      return true;
    case 'durationWhole':
    case 'durationHalf':
    case 'durationQuarter':
    case 'durationEighth':
    case 'durationSixteenth':
    case 'durationThirtySecond':
      return true;
    default: {
      const _exhaustive: never = action;
      return Boolean(_exhaustive);
    }
  }
}

export function useStudioHotkeys(): void {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (isTypingTarget(event.target)) {
        return;
      }
      const parsed = matchShortcut(event);
      if (!parsed) {
        return;
      }
      if (dispatchShortcut(parsed)) {
        event.preventDefault();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);
}
