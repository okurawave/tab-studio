import React from 'react';
import {
  Pause,
  Play,
  Repeat,
  Square,
  Timer,
  Volume2,
  X,
} from 'lucide-react';
import {
  syncPlayer,
  type AudioSourceMode,
  type SyncPlayerState,
} from '../audio/SyncPlayerEngine';
import { formatTimeMs } from '../score/beatMap';
import { useStudioStore } from '../store/useStudioStore';

interface PlaybackDockProps {
  playerState: SyncPlayerState;
}

const SOURCE_MODES: Array<{
  id: AudioSourceMode;
  label: string;
  shortDesc: string;
}> = [
  { id: 'full_mix', label: '原曲', shortDesc: '元の音源全体' },
  { id: 'backing', label: 'ギター抜き練習', shortDesc: '伴奏のみ (カラオケ)' },
  { id: 'guitar', label: '抽出ギター', shortDesc: '分離されたギター単体' },
  { id: 'tab_synth', label: 'TABシンセ', shortDesc: '採譜TABの合成ギター音' },
];

const SPEED_PRESETS = [0.5, 0.75, 1.0, 1.25] as const;

export const PlaybackDock: React.FC<PlaybackDockProps> = ({ playerState }) => {
  const loopStartMeasure = useStudioStore((s) => s.loopStartMeasure);
  const loopEndMeasure = useStudioStore((s) => s.loopEndMeasure);
  const clearLoopMeasures = useStudioStore((s) => s.clearLoopMeasures);

  const durationMs = Math.max(1, playerState.durationMs);
  const progressPct = Math.min(100, Math.max(0, (playerState.currentTimeMs / durationMs) * 100));
  const loopLeftPct =
    playerState.loopEnabled ? (playerState.loopStartMs / durationMs) * 100 : 0;
  const loopWidthPct =
    playerState.loopEnabled
      ? Math.max(1, ((playerState.loopEndMs - playerState.loopStartMs) / durationMs) * 100)
      : 0;

  return (
    <footer className="no-print sticky bottom-0 z-30 bg-[#0d1117]/95 backdrop-blur border-t border-slate-800/90">
      <div className="max-w-[1440px] mx-auto px-4 py-2.5 space-y-2">
        {/* Progress Scrubber Bar */}
        <div className="flex items-center gap-3">
          <span className="font-mono text-[11px] text-amber-300 w-10 text-right shrink-0">
            {formatTimeMs(playerState.currentTimeMs)}
          </span>

          <div
            role="slider"
            aria-label="再生位置"
            aria-valuemin={0}
            aria-valuemax={Math.round(playerState.durationMs)}
            aria-valuenow={Math.round(playerState.currentTimeMs)}
            tabIndex={0}
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
              syncPlayer.seek(ratio * playerState.durationMs);
            }}
            className="relative flex-1 h-2.5 rounded-full bg-slate-800 cursor-pointer group"
          >
            {playerState.loopEnabled && (
              <div
                className="absolute top-0 bottom-0 rounded-full bg-emerald-500/35 border border-emerald-400/60"
                style={{ left: `${loopLeftPct}%`, width: `${loopWidthPct}%` }}
              />
            )}
            <div
              className="absolute left-0 top-0 bottom-0 rounded-full bg-amber-500 transition-[width] duration-75"
              style={{ width: `${progressPct}%` }}
            />
            <div
              className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-3.5 rounded-full bg-amber-300 shadow border-2 border-slate-950 opacity-90 group-hover:scale-110 transition"
              style={{ left: `${progressPct}%` }}
            />
          </div>

          <span className="font-mono text-[11px] text-slate-400 w-10 shrink-0">
            {formatTimeMs(playerState.durationMs)}
          </span>
        </div>

        {/* Transport & Practice Controls */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Left: Play / Pause / Stop / Count-in / Loop badge */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => syncPlayer.togglePlayPause()}
              aria-label={playerState.isPlaying ? '一時停止' : '再生'}
              title="再生 / 一時停止 (Space)"
              className="w-9 h-9 rounded-xl bg-amber-500 hover:bg-amber-400 text-slate-950 flex items-center justify-center transition shadow-lg shadow-amber-500/20 cursor-pointer"
            >
              {playerState.isPlaying ? (
                <Pause className="w-4.5 h-4.5 fill-current" />
              ) : (
                <Play className="w-4.5 h-4.5 fill-current ml-0.5" />
              )}
            </button>

            <button
              type="button"
              onClick={() => syncPlayer.stop()}
              aria-label="停止して先頭へ"
              title="停止"
              className="w-8 h-8 rounded-lg bg-[#131922] hover:bg-slate-800 border border-slate-700/80 text-slate-300 hover:text-white flex items-center justify-center transition cursor-pointer"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
            </button>

            <button
              type="button"
              onClick={() => syncPlayer.setCountInEnabled(!playerState.countInEnabled)}
              title="4拍カウントイン"
              className={`h-8 px-2.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 transition cursor-pointer ${
                playerState.countInEnabled
                  ? 'bg-amber-500/15 border-amber-500/50 text-amber-300'
                  : 'bg-[#131922] border-slate-800 text-slate-400 hover:text-slate-200'
              }`}
            >
              <Timer className="w-3.5 h-3.5" />
              <span>
                {playerState.isCountingIn
                  ? `Count ${playerState.countInBeat}`
                  : 'カウントイン'}
              </span>
            </button>

            {loopStartMeasure !== null && loopEndMeasure !== null && (
              <div className="h-8 px-2.5 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-emerald-300 text-xs font-medium flex items-center gap-1.5">
                <Repeat className="w-3.5 h-3.5" />
                <span>
                  小節 {loopStartMeasure + 1}–{loopEndMeasure + 1}
                </span>
                <button
                  type="button"
                  onClick={clearLoopMeasures}
                  aria-label="A-Bループ解除"
                  className="p-0.5 rounded hover:bg-emerald-500/20 cursor-pointer"
                >
                  <X className="w-3 h-3" />
                </button>
              </div>
            )}
          </div>

          {/* Center: Audio Source Mode Pills + TAB Synth Overlay */}
          <div className="flex flex-wrap items-center gap-2.5">
            <div
              className="flex items-center rounded-xl bg-[#131922] border border-slate-800 p-0.5"
              role="radiogroup"
              aria-label="再生音源モード"
            >
              {SOURCE_MODES.map((m) => {
                const active = playerState.sourceMode === m.id;
                const disabled =
                  m.id !== 'tab_synth' &&
                  !playerState.loadedTracks[m.id] &&
                  !playerState.loadedTracks.full_mix;
                return (
                  <button
                    key={m.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    disabled={disabled}
                    title={m.shortDesc}
                    onClick={() => syncPlayer.setSourceMode(m.id)}
                    className={`px-2.5 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed ${
                      active
                        ? 'bg-amber-500 text-slate-950 font-semibold shadow-sm'
                        : 'text-slate-300 hover:text-white'
                    }`}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>

            {playerState.sourceMode !== 'tab_synth' && (
              <label className="hidden lg:flex items-center gap-2 text-[11px] text-slate-400 bg-[#131922] border border-slate-800 rounded-lg px-2.5 py-1.5">
                <Volume2 className="w-3.5 h-3.5 text-amber-400" />
                <span>TAB音重ね</span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={Math.round(playerState.tabSynthMix * 100)}
                  onChange={(e) => syncPlayer.setTabSynthMix(Number(e.target.value) / 100)}
                  className="w-16 accent-amber-500 cursor-pointer"
                />
              </label>
            )}
          </div>

          {/* Right: Speed Control */}
          <div className="flex items-center gap-1.5">
            <div className="flex items-center rounded-lg bg-[#131922] border border-slate-800 p-0.5">
              {SPEED_PRESETS.map((spd) => {
                const active = Math.abs(playerState.playbackRate - spd) < 0.02;
                return (
                  <button
                    key={spd}
                    type="button"
                    onClick={() => syncPlayer.setPlaybackRate(spd)}
                    className={`px-2 py-1 rounded text-[11px] font-mono transition cursor-pointer ${
                      active
                        ? 'bg-slate-700 text-amber-300 font-semibold'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {Math.round(spd * 100)}%
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </footer>
  );
};
