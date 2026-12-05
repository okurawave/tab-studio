import { describe, expect, it } from 'vitest';
import { matchShortcut } from './shortcuts';

describe('shortcuts', () => {
  it('maps transport, string shift, and two-digit fret keys', () => {
    expect(matchShortcut({ code: 'Space' })?.action).toBe('playPause');
    expect(matchShortcut({ code: 'ArrowDown', shiftKey: true })?.action).toBe('stringShiftDown');
    expect(matchShortcut({ code: 'Digit1' })).toMatchObject({ action: 'fretDigit', digit: 1 });
    expect(matchShortcut({ code: 'Digit4', altKey: true })?.action).toBe('durationQuarter');
    expect(matchShortcut({ code: 'KeyZ', ctrlKey: true })?.action).toBe('undo');
    expect(matchShortcut({ code: 'KeyZ', ctrlKey: true, shiftKey: true })?.action).toBe('redo');
    expect(matchShortcut({ code: 'Space', repeat: true })).toBeNull();
  });
});