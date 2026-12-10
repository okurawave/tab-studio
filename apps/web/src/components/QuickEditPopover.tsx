import React, { useEffect, useMemo, useRef } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Lock,
  Trash2,
  Volume2,
  X,
} from 'lucide-react';
import { syncPlayer } from '../audio/SyncPlayerEngine';
import { getSamePitchPositions, midiToNoteName } from '../score/fingeringUtils';
import { findNoteInScore, useStudioStore } from '../store/useStudioStore';
import type { ArticulationKind } from '../types/api';

const ARTICULATION_BUTTONS: Array<{
  kind: ArticulationKind;
  label: string;
  short: string;
}> = [
  { kind: 'hammer_on', label: 'H/P', short: 'ハンマリング/プリング' },
  { kind: 'slide', label: 'Slide', short: 'スライド' },
  { kind: 'dead_note', label: 'Dead x', short: 'ブラッシング/ミュート' },
  { kind: 'harmonic', label: 'Harm', short: 'ハーモニクス' },
  { kind: 'palm_mute', label: 'P.M.', short: 'ブリッジミュート' },
  { kind: 'vibrato', label: 'Vibrato', short: 'ビブラート' },
  { kind: 'tap', label: 'Tap', short: 'タッピング' },
];

const BEND_PRESETS: Array<{
  id: 'none' | 'half' | 'full' | 'half_rel' | 'full_rel';
  label: string;
  bend_semitones: number | null;
  bend_release: boolean;
}> = [
  { id: 'none', label: 'なし', bend_semitones: null, bend_release: false },
  { id: 'half', label: '1/2', bend_semitones: 0.5, bend_release: false },
  { id: 'full', label: 'Full', bend_semitones: 1.0, bend_release: false },
  { id: 'half_rel', label: '1/2戻し', bend_semitones: 0.5, bend_release: true },
  { id: 'full_rel', label: 'Full戻し', bend_semitones: 1.0, bend_release: true },
];

export const QuickEditPopover: React.FC = () => {
  const activeProject = useStudioStore((s) => s.activeProject);
  const selectedNoteRef = useStudioStore((s) => s.selectedNote);
  const selectNote = useStudioStore((s) => s.selectNote);
  const updateNote = useStudioStore((s) => s.updateNote);
  const shiftNoteString = useStudioStore((s) => s.shiftNoteString);

  const digitBufferRef = useRef<{ value: string; timer: number | null }>({
    value: '',
    timer: null,
  });

  const located = useMemo(() => {
    if (!activeProject || !selectedNoteRef) return null;
    return findNoteInScore(activeProject.score, selectedNoteRef.noteId);
  }, [activeProject, selectedNoteRef]);

  const setup = activeProject?.score.setup;

  const samePitchPositions = useMemo(() => {
    if (!located || !setup) return [];
    return getSamePitchPositions(located.note, setup);
  }, [located, setup]);

  // Keyboard shortcuts while a note is selected:
  // - Alt+ArrowUp / Alt+ArrowDown: same-pitch string shift
  // - Digit 0..9 (supports two-digit 10..24): direct fret entry
  // - Delete / Backspace: remove ghost note
  // - Escape: close popover
  useEffect(() => {
    if (!located || !setup) return;
    const { note } = located;

    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')) {
        return;
      }

      if (e.key === 'Escape') {
        e.preventDefault();
        selectNote(null);
        return;
      }

      if (e.altKey && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
        e.preventDefault();
        // Visually "Up" moves to a thinner/higher-pitched string (lower string_number, e.g., 3 -> 2)
        const dir = e.key === 'ArrowUp' ? -1 : 1;
        const idx = samePitchPositions.findIndex((p) => p.string_number === note.string_number);
        const nextPos = samePitchPositions[idx + dir];
        if (nextPos) {
          void shiftNoteString(note.note_id, { target_string: nextPos.string_number });
          syncPlayer.previewNote(note.pitch_midi);
        }
        return;
      }

      if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        void updateNote(note.note_id, { delete: true });
        return;
      }

      if (!e.ctrlKey && !e.metaKey && !e.altKey && /^[0-9]$/.test(e.key)) {
        e.preventDefault();
        const buf = digitBufferRef.current;
        if (buf.timer !== null) {
          window.clearTimeout(buf.timer);
        }
        const combined = buf.value ? `${buf.value}${e.key}` : e.key;
        const parsed = Number.parseInt(combined, 10);
        const finalFret = parsed <= 24 ? parsed : Number.parseInt(e.key, 10);
        buf.value = finalFret <= 2 ? String(finalFret) : '';
        buf.timer = window.setTimeout(() => {
          buf.value = '';
          buf.timer = null;
        }, 650);

        void updateNote(note.note_id, { fret: finalFret });
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [located, setup, samePitchPositions, selectNote, shiftNoteString, updateNote]);

  if (!located || !setup) return null;

  const { note, measureIndex } = located;

  const toggleArticulation = (kind: ArticulationKind) => {
    const exists = note.articulations.includes(kind);
    const next = exists
      ? note.articulations.filter((a) => a !== kind)
      : [...note.articulations, kind];
    if (kind === 'bend') {
      if (exists) {
        void updateNote(note.note_id, {
          articulations: next,
          bend_semitones: null,
          bend_release: false,
        });
      } else {
        void updateNote(note.note_id, {
          articulations: next,
          bend_semitones: note.bend_semitones ?? 1.0,
          bend_release: note.bend_release ?? false,
        });
      }
      return;
    }
    void updateNote(note.note_id, { articulations: next });
  };

  const applyBendPreset = (preset: (typeof BEND_PRESETS)[number]) => {
    if (preset.id === 'none') {
      void updateNote(note.note_id, {
        articulations: note.articulations.filter((a) => a !== 'bend'),
        bend_semitones: null,
        bend_release: false,
      });
      return;
    }
    const nextArts = note.articulations.includes('bend')
      ? note.articulations
      : [...note.articulations, 'bend' as ArticulationKind];
    void updateNote(note.note_id, {
      articulations: nextArts,
      bend_semitones: preset.bend_semitones,
      bend_release: preset.bend_release,
    });
  };

  const isBendActive = note.articulations.includes('bend');
  const activeBendPresetId: (typeof BEND_PRESETS)[number]['id'] = !isBendActive
    ? 'none'
    : (note.bend_semitones ?? 1.0) <= 0.75
      ? note.bend_release
        ? 'half_rel'
        : 'half'
      : note.bend_release
        ? 'full_rel'
        : 'full';

  const adjustFret = (delta: number) => {
    const nextFret = Math.max(0, Math.min(24, note.fret + delta));
    if (nextFret === note.fret) return;
    void updateNote(note.note_id, { fret: nextFret });
    syncPlayer.previewNote(note.pitch_midi + (nextFret - note.fret));
  };

  const adjustPitch = (deltaSemitones: number) => {
    const nextPitch = Math.max(28, Math.min(96, note.pitch_midi + deltaSemitones));
    void updateNote(note.note_id, { pitch_midi: nextPitch });
    syncPlayer.previewNote(nextPitch);
  };

  return (
    <aside
      aria-label="クイック音符編集"
      className="no-print fixed left-4 bottom-24 z-40 w-[340px] max-w-[calc(100vw-2rem)] rounded-2xl bg-[#131922]/98 backdrop-blur border border-amber-500/40 shadow-2xl shadow-black/70 p-4 space-y-3.5"
    >
      {/* Header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="px-2 py-0.5 rounded-md bg-amber-500/20 text-amber-300 font-mono text-xs font-bold">
            {note.string_number}弦 {note.fret}f
          </span>
          <span className="font-mono text-xs font-semibold text-slate-200">
            {midiToNoteName(note.pitch_midi)}
          </span>
          <span className="text-[11px] text-slate-500">小節 {measureIndex + 1}</span>
          {note.user_locked && (
            <span
              className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 text-[10px] font-medium"
              title="手動修正済み (再最適化でも保護)"
            >
              <Lock className="w-2.5 h-2.5" />
              確定
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() =>
              syncPlayer.previewNote(note.pitch_midi, note.articulations.includes('dead_note'), {
                bendSemitones: note.articulations.includes('bend')
                  ? (note.bend_semitones ?? 1.0)
                  : 0,
                bendRelease: Boolean(note.bend_release),
                isPalmMute: note.articulations.includes('palm_mute'),
                isVibrato: note.articulations.includes('vibrato'),
              })
            }
            title="この音を試聴"
            aria-label="音を試聴"
            className="p-1.5 rounded-lg text-slate-300 hover:text-amber-300 hover:bg-slate-800 transition cursor-pointer"
          >
            <Volume2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => selectNote(null)}
            aria-label="クイック編集を閉じる"
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Same-Pitch String Shift (異弦同音シフト) */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-[11px]">
          <span className="font-semibold text-slate-300">異弦同音シフト (同じ音高で弦移動)</span>
          <span className="font-mono text-[10px] text-slate-500">Alt+↑/↓</span>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {samePitchPositions.map((pos) => (
            <button
              key={pos.string_number}
              type="button"
              onClick={() => {
                if (pos.isCurrent) return;
                void shiftNoteString(note.note_id, { target_string: pos.string_number });
                syncPlayer.previewNote(note.pitch_midi);
              }}
              className={`px-2.5 py-1 rounded-lg text-xs font-mono border transition cursor-pointer ${
                pos.isCurrent
                  ? 'bg-amber-500 text-slate-950 border-amber-400 font-bold'
                  : 'bg-[#0d1117] border-slate-700 text-slate-200 hover:border-amber-500/60 hover:text-amber-200'
              }`}
            >
              {pos.label}
            </button>
          ))}
        </div>
      </div>

      {/* Direct Fret & Pitch Correction */}
      <div className="grid grid-cols-2 gap-2.5">
        <div className="rounded-xl bg-[#0d1117] border border-slate-800 p-2 space-y-1.5">
          <div className="flex items-center justify-between text-[10px] text-slate-400">
            <span>フレット (0-24)</span>
            <span className="font-mono">数字キー入力</span>
          </div>
          <div className="flex items-center justify-between gap-1">
            <button
              type="button"
              onClick={() => adjustFret(-1)}
              aria-label="フレットを1下げる"
              className="w-7 h-7 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-sm font-bold cursor-pointer"
            >
              -
            </button>
            <input
              type="number"
              min={0}
              max={24}
              aria-label="フレット番号"
              value={note.fret}
              onChange={(e) => {
                const v = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(v) && v >= 0 && v <= 24) {
                  void updateNote(note.note_id, { fret: v });
                }
              }}
              className="w-12 text-center bg-transparent font-mono text-sm font-bold text-amber-300 focus:outline-none"
            />
            <button
              type="button"
              onClick={() => adjustFret(1)}
              aria-label="フレットを1上げる"
              className="w-7 h-7 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-sm font-bold cursor-pointer"
            >
              +
            </button>
          </div>
        </div>

        <div className="rounded-xl bg-[#0d1117] border border-slate-800 p-2 space-y-1.5">
          <div className="text-[10px] text-slate-400">音高補正 (半音 / Oct)</div>
          <div className="grid grid-cols-4 gap-1">
            <button
              type="button"
              onClick={() => adjustPitch(-12)}
              title="1オクターブ下げる"
              className="h-7 rounded bg-slate-800 hover:bg-slate-700 text-[11px] font-mono text-slate-200 cursor-pointer"
            >
              -12
            </button>
            <button
              type="button"
              onClick={() => adjustPitch(-1)}
              title="半音下げる"
              className="h-7 rounded bg-slate-800 hover:bg-slate-700 text-[11px] font-mono text-slate-200 cursor-pointer flex items-center justify-center"
            >
              <ArrowDown className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => adjustPitch(1)}
              title="半音上げる"
              className="h-7 rounded bg-slate-800 hover:bg-slate-700 text-[11px] font-mono text-slate-200 cursor-pointer flex items-center justify-center"
            >
              <ArrowUp className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => adjustPitch(12)}
              title="1オクターブ上げる"
              className="h-7 rounded bg-slate-800 hover:bg-slate-700 text-[11px] font-mono text-slate-200 cursor-pointer"
            >
              +12
            </button>
          </div>
        </div>
      </div>

      {/* Articulation Toggles */}
      <div className="space-y-1.5">
        <div className="text-[11px] font-semibold text-slate-300">奏法・アーティキュレーション</div>
        <div className="flex flex-wrap gap-1.5">
          {ARTICULATION_BUTTONS.map((btn) => {
            const active = note.articulations.includes(btn.kind);
            return (
              <button
                key={btn.kind}
                type="button"
                title={btn.short}
                aria-pressed={active}
                onClick={() => toggleArticulation(btn.kind)}
                className={`px-2 py-1 rounded-lg text-[11px] font-medium border transition cursor-pointer ${
                  active
                    ? 'bg-emerald-500/20 border-emerald-500/60 text-emerald-300'
                    : 'bg-[#0d1117] border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-600'
                }`}
              >
                {btn.label}
              </button>
            );
          })}
          <button
            type="button"
            title="チョーキング"
            aria-pressed={isBendActive}
            onClick={() => toggleArticulation('bend')}
            className={`px-2 py-1 rounded-lg text-[11px] font-medium border transition cursor-pointer ${
              isBendActive
                ? 'bg-emerald-500/20 border-emerald-500/60 text-emerald-300'
                : 'bg-[#0d1117] border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-600'
            }`}
          >
            Bend
          </button>
        </div>

        {isBendActive && (
          <div
            className="flex flex-wrap items-center gap-1 pt-1"
            role="group"
            aria-label="チョーキング量"
          >
            <span className="text-[10px] text-slate-400 mr-1">Bend幅:</span>
            {BEND_PRESETS.map((preset) => {
              const selected = activeBendPresetId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => applyBendPreset(preset)}
                  className={`px-2 py-0.5 rounded-md text-[10px] font-mono border transition cursor-pointer ${
                    selected
                      ? 'bg-amber-500/20 border-amber-500/60 text-amber-300 font-semibold'
                      : 'bg-[#0d1117] border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-600'
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Footer: Confidence & Delete */}
      <div className="flex items-center justify-between pt-2 border-t border-slate-800">
        <span className="text-[11px] text-slate-500 font-mono">
          AI信頼度 {Math.round((note.confidence ?? 0.8) * 100)}%
        </span>
        <button
          type="button"
          onClick={() => void updateNote(note.note_id, { delete: true })}
          className="px-2.5 py-1 rounded-lg bg-rose-500/10 hover:bg-rose-500/20 border border-rose-500/30 text-rose-300 text-xs font-medium flex items-center gap-1 transition cursor-pointer"
        >
          <Trash2 className="w-3.5 h-3.5" />
          <span>ゴースト音を削除</span>
        </button>
      </div>
    </aside>
  );
};
