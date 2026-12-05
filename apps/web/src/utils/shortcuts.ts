import type { Articulation } from '../types/domain';

export type ShortcutAction =
  | 'playPause'
  | 'stop'
  | 'loopToggle'
  | 'setLoopA'
  | 'setLoopB'
  | 'returnToLoop'
  | 'rateUp5'
  | 'rateDown5'
  | 'rateUp10'
  | 'rateDown10'
  | 'prevMeasure'
  | 'nextMeasure'
  | 'guitarMute'
  | 'guitarSolo'
  | 'nextLowConfidence'
  | 'stringShiftUp'
  | 'stringShiftDown'
  | 'undo'
  | 'redo'
  | 'moveLeft'
  | 'moveRight'
  | 'moveUp'
  | 'moveDown'
  | 'fretDigit'
  | 'durationWhole'
  | 'durationHalf'
  | 'durationQuarter'
  | 'durationEighth'
  | 'durationSixteenth'
  | 'durationThirtySecond'
  | 'durationDotted'
  | 'durationTriplet'
  | 'toggleRest'
  | 'tie'
  | 'deleteNote'
  | 'toggleArticulation'
  | 'toggleUiMode'
  | 'closeOverlay';

export interface ParsedShortcut {
  action: ShortcutAction;
  digit?: number;
  articulation?: Articulation;
}

export interface ShortcutHint {
  keys: string;
  description: string;
}

export const SHORTCUT_HINTS: readonly ShortcutHint[] = [
  { keys: 'Space', description: '再生 / 一時停止' },
  { keys: 'L', description: 'ループ ON / OFF' },
  { keys: '[ / ]', description: '現在位置を A点 / B点に設定' },
  { keys: '\\', description: 'ループ先頭へ戻る' },
  { keys: '- / =', description: '速度 ±5%' },
  { keys: 'Shift + - / =', description: '速度 ±10%' },
  { keys: 'Ctrl + ← / →', description: '小節を移動' },
  { keys: 'G / Shift + G', description: 'ギターをミュート / ソロ' },
  { keys: 'N', description: '次の低信頼度音符へ' },
  { keys: '← → ↑ ↓', description: '弦・拍を移動' },
  { keys: '0–9', description: 'フレット入力（1・2 は2桁待ち）' },
  { keys: 'Shift + ↑ / ↓', description: '同一音程の別弦移動' },
  { keys: 'Alt + 1 2 4 8 6 3', description: '全・2分・4分・8分・16分・32分' },
  { keys: 'Alt + . / Alt + T', description: '付点 / 3連符' },
  { keys: 'H J S B V K M X Y E W', description: '基本奏法のトグル' },
  { keys: 'Ctrl + Z / Ctrl + Y', description: 'Undo / Redo' },
  { keys: 'Ctrl + E', description: '耳コピ編集 / 練習モード' },
];

export function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
    return true;
  }
  return target.isContentEditable;
}

function digitFromCode(code: string): number | null {
  if (code.startsWith('Digit')) {
    const value = Number(code.slice(5));
    return Number.isInteger(value) ? value : null;
  }
  if (code.startsWith('Numpad')) {
    const value = Number(code.slice(6));
    return Number.isInteger(value) ? value : null;
  }
  return null;
}

function articulationForKey(code: string): Articulation | null {
  switch (code) {
    case 'KeyH':
      return 'HammerOn';
    case 'KeyJ':
      return 'PullOff';
    case 'KeyS':
      return 'Slide';
    case 'KeyB':
      return 'Bend';
    case 'KeyV':
      return 'Vibrato';
    case 'KeyK':
      return 'Harmonic';
    case 'KeyM':
      return 'PalmMute';
    case 'KeyX':
      return 'DeadNote';
    case 'KeyY':
      return 'Tap';
    case 'KeyE':
      return 'TremoloPicking';
    case 'KeyW':
      return 'WhammyBar';
    default:
      return null;
  }
}

export interface ShortcutKey {
  code: string;
  key?: string;
  shiftKey?: boolean;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  repeat?: boolean;
}

export function matchShortcut(event: ShortcutKey): ParsedShortcut | null {
  if (event.repeat) {
    return null;
  }
  const ctrl = Boolean(event.ctrlKey || event.metaKey);
  const shift = Boolean(event.shiftKey);
  const alt = Boolean(event.altKey);
  const code = event.code;

  if (code === 'Space' && !ctrl && !alt) {
    return { action: 'playPause' };
  }
  if (code === 'Escape') {
    return { action: 'closeOverlay' };
  }
  if (ctrl && !alt && code === 'KeyZ' && !shift) {
    return { action: 'undo' };
  }
  if (ctrl && !alt && (code === 'KeyY' || (code === 'KeyZ' && shift))) {
    return { action: 'redo' };
  }
  if (ctrl && !shift && !alt && code === 'KeyE') {
    return { action: 'toggleUiMode' };
  }
  if (ctrl && !alt && code === 'ArrowLeft') {
    return { action: 'prevMeasure' };
  }
  if (ctrl && !alt && code === 'ArrowRight') {
    return { action: 'nextMeasure' };
  }
  if (!ctrl && !alt && shift && code === 'ArrowUp') {
    return { action: 'stringShiftUp' };
  }
  if (!ctrl && !alt && shift && code === 'ArrowDown') {
    return { action: 'stringShiftDown' };
  }
  if (!ctrl && !alt && !shift && code === 'ArrowLeft') {
    return { action: 'moveLeft' };
  }
  if (!ctrl && !alt && !shift && code === 'ArrowRight') {
    return { action: 'moveRight' };
  }
  if (!ctrl && !alt && !shift && code === 'ArrowUp') {
    return { action: 'moveUp' };
  }
  if (!ctrl && !alt && !shift && code === 'ArrowDown') {
    return { action: 'moveDown' };
  }
  if (!ctrl && alt && !shift) {
    switch (code) {
      case 'Digit1':
        return { action: 'durationWhole' };
      case 'Digit2':
        return { action: 'durationHalf' };
      case 'Digit4':
        return { action: 'durationQuarter' };
      case 'Digit8':
        return { action: 'durationEighth' };
      case 'Digit6':
        return { action: 'durationSixteenth' };
      case 'Digit3':
        return { action: 'durationThirtySecond' };
      case 'Period':
        return { action: 'durationDotted' };
      case 'KeyT':
        return { action: 'durationTriplet' };
      case 'KeyR':
        return { action: 'toggleRest' };
      default:
        break;
    }
  }
  if (!ctrl && !alt && !shift && (code === 'Minus' || code === 'NumpadSubtract')) {
    return { action: 'rateDown5' };
  }
  if (!ctrl && !alt && !shift && (code === 'Equal' || code === 'NumpadAdd')) {
    return { action: 'rateUp5' };
  }
  if (!ctrl && !alt && shift && (code === 'Minus' || code === 'NumpadSubtract')) {
    return { action: 'rateDown10' };
  }
  if (!ctrl && !alt && shift && (code === 'Equal' || code === 'NumpadAdd')) {
    return { action: 'rateUp10' };
  }
  if (!ctrl && !alt && !shift && code === 'KeyL') {
    return { action: 'loopToggle' };
  }
  if (!ctrl && !alt && !shift && code === 'BracketLeft') {
    return { action: 'setLoopA' };
  }
  if (!ctrl && !alt && !shift && code === 'BracketRight') {
    return { action: 'setLoopB' };
  }
  if (!ctrl && !alt && !shift && code === 'Backslash') {
    return { action: 'returnToLoop' };
  }
  if (!ctrl && !alt && !shift && code === 'KeyG') {
    return { action: 'guitarMute' };
  }
  if (!ctrl && !alt && shift && code === 'KeyG') {
    return { action: 'guitarSolo' };
  }
  if (!ctrl && !alt && !shift && code === 'KeyN') {
    return { action: 'nextLowConfidence' };
  }
  if (!ctrl && !alt && !shift && code === 'KeyT') {
    return { action: 'tie' };
  }
  if (!ctrl && !alt && (code === 'Backspace' || code === 'Delete')) {
    return { action: 'deleteNote' };
  }
  if (!ctrl && !alt && !shift) {
    const digit = digitFromCode(code);
    if (digit !== null && digit >= 0 && digit <= 9) {
      return { action: 'fretDigit', digit };
    }
    const articulation = articulationForKey(code);
    if (articulation) {
      return { action: 'toggleArticulation', articulation };
    }
  }
  return null;
}
