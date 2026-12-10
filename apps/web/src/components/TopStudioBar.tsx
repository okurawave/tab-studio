import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  Award,
  ChevronDown,
  Columns2,
  Guitar,
  Layers,
  LayoutGrid,
  Moon,
  Redo2,
  SlidersHorizontal,
  Sun,
  Undo2,
  Video,
} from 'lucide-react';
import { useStudioStore } from '../store/useStudioStore';
import { PRESET_TUNINGS, type FingeringMode, type TrackRole } from '../types/api';
import { ExportMenu } from './ExportMenu';

interface TopStudioBarProps {
  onPrintPdf: () => void;
}

const FINGERING_MODES: Array<{ value: FingeringMode; label: string }> = [
  { value: 'standard', label: '標準' },
  { value: 'ergonomic', label: '弾きやすさ優先' },
  { value: 'easy', label: '簡単アレンジ' },
];

const TRACK_ROLE_LABELS: Record<TrackRole, string> = {
  main: 'Main統合',
  lead: 'Lead',
  rhythm: 'Rhythm',
};

export const TopStudioBar: React.FC<TopStudioBarProps> = ({ onPrintPdf }) => {
  const activeProject = useStudioStore((s) => s.activeProject);
  const goHome = useStudioStore((s) => s.goHome);
  const staveProfile = useStudioStore((s) => s.staveProfile);
  const setStaveProfile = useStudioStore((s) => s.setStaveProfile);
  const layoutMode = useStudioStore((s) => s.layoutMode);
  const setLayoutMode = useStudioStore((s) => s.setLayoutMode);
  const sheetTheme = useStudioStore((s) => s.sheetTheme);
  const setSheetTheme = useStudioStore((s) => s.setSheetTheme);
  const showChords = useStudioStore((s) => s.showChords);
  const setShowChords = useStudioStore((s) => s.setShowChords);
  const showVideoPiP = useStudioStore((s) => s.showVideoPiP);
  const setShowVideoPiP = useStudioStore((s) => s.setShowVideoPiP);
  const showDualTracks = useStudioStore((s) => s.showDualTracks);
  const setShowDualTracks = useStudioStore((s) => s.setShowDualTracks);
  const selectTrack = useStudioStore((s) => s.selectTrack);
  const setInstrumentSetup = useStudioStore((s) => s.setInstrumentSetup);
  const regridRhythm = useStudioStore((s) => s.regridRhythm);
  const undo = useStudioStore((s) => s.undo);
  const redo = useStudioStore((s) => s.redo);
  const pastScores = useStudioStore((s) => s.pastScores);
  const futureScores = useStudioStore((s) => s.futureScores);
  const isMutatingScore = useStudioStore((s) => s.isMutatingScore);

  const [capoMenuOpen, setCapoMenuOpen] = useState(false);
  const [rhythmMenuOpen, setRhythmMenuOpen] = useState(false);

  const capoMenuRef = useRef<HTMLDivElement | null>(null);
  const rhythmMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onDocMouseDown = (e: MouseEvent) => {
      if (capoMenuRef.current && !capoMenuRef.current.contains(e.target as Node)) {
        setCapoMenuOpen(false);
      }
      if (rhythmMenuRef.current && !rhythmMenuRef.current.contains(e.target as Node)) {
        setRhythmMenuOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocMouseDown);
    return () => document.removeEventListener('mousedown', onDocMouseDown);
  }, []);

  if (!activeProject) return null;

  const { score, capo_candidates } = activeProject;
  const { setup } = score;
  const tracks = activeProject.tracks ?? [];
  const hasMultiTracks = tracks.length > 1;
  const activeTrackId = activeProject.active_track_id ?? tracks[0]?.track_id ?? null;
  const hasLeadAndRhythm =
    tracks.some((t) => t.role === 'lead') && tracks.some((t) => t.role === 'rhythm');

  const handleSelectCandidate = (
    tuning_name: string,
    open_strings_midi: number[],
    capo_fret: number
  ) => {
    setCapoMenuOpen(false);
    void setInstrumentSetup({
      tuning_name,
      open_strings_midi,
      capo_fret,
      is_acoustic: setup.is_acoustic,
      fingering_mode: setup.fingering_mode,
    });
  };

  const handleFingeringMode = (mode: FingeringMode) => {
    if (mode === setup.fingering_mode) return;
    void setInstrumentSetup({
      tuning_name: setup.tuning_name,
      open_strings_midi: setup.open_strings_midi,
      capo_fret: setup.capo_fret,
      is_acoustic: setup.is_acoustic,
      fingering_mode: mode,
    });
  };

  return (
    <header className="no-print sticky top-0 z-30 bg-[#0d1117]/95 backdrop-blur border-b border-slate-800/90">
      {/* Row 1: Title + Main Studio Controls */}
      <div className="max-w-[1440px] mx-auto px-4 h-14 flex items-center justify-between gap-3">
        {/* Left: Back + Song Title */}
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={goHome}
            title="ホームへ戻る"
            aria-label="ホームへ戻る"
            className="w-8 h-8 rounded-lg bg-[#131922] hover:bg-slate-800 border border-slate-700/80 flex items-center justify-center text-slate-300 hover:text-white transition cursor-pointer shrink-0"
          >
            <ArrowLeft className="w-4 h-4" />
          </button>

          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="text-sm sm:text-base font-bold text-white truncate max-w-[240px] sm:max-w-[360px]">
                {activeProject.title}
              </h1>
              <span className="hidden md:inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-mono bg-[#131922] border border-slate-800 text-amber-300">
                {Math.round(score.bpm)} BPM
              </span>
              {isMutatingScore && (
                <span className="text-[11px] text-amber-400 animate-pulse">同期中...</span>
              )}
            </div>
            {activeProject.artist && (
              <p className="text-[11px] text-slate-400 truncate">{activeProject.artist}</p>
            )}
          </div>
        </div>

        {/* Center/Right Controls */}
        <div className="flex items-center gap-2 flex-wrap justify-end">
          {/* Multi-Track Selector & Dual-Staff Toggle */}
          {hasMultiTracks && (
            <div
              className="flex items-center gap-0.5 rounded-lg bg-[#131922] border border-slate-800 p-0.5"
              role="group"
              aria-label="パート切替"
            >
              {tracks.map((track) => {
                const isSelected = !showDualTracks && activeTrackId === track.track_id;
                return (
                  <button
                    key={track.track_id}
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => {
                      if (showDualTracks) {
                        setShowDualTracks(false);
                      }
                      void selectTrack(track.track_id);
                    }}
                    className={`px-2 py-1 rounded-md text-[11px] font-medium transition cursor-pointer ${
                      isSelected
                        ? 'bg-amber-500/20 text-amber-300'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {TRACK_ROLE_LABELS[track.role] ?? track.name}
                  </button>
                );
              })}

              {hasLeadAndRhythm && (
                <button
                  type="button"
                  aria-pressed={showDualTracks}
                  onClick={() => setShowDualTracks(!showDualTracks)}
                  title="Lead + Rhythm 2段同時表示"
                  className={`ml-0.5 px-2 py-1 rounded-md text-[11px] font-medium flex items-center gap-1 border transition cursor-pointer ${
                    showDualTracks
                      ? 'bg-sky-500/20 border-sky-500/50 text-sky-300'
                      : 'border-transparent text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Layers className="w-3 h-3" />
                  <span>2段表示</span>
                </button>
              )}
            </div>
          )}

          {/* Capo & Tuning Popover */}
          <div ref={capoMenuRef} className="relative">
            <button
              type="button"
              onClick={() => setCapoMenuOpen((v) => !v)}
              aria-expanded={capoMenuOpen}
              className="h-8 px-2.5 rounded-lg bg-[#131922] hover:bg-slate-800 border border-slate-700/90 text-xs text-slate-100 flex items-center gap-1.5 transition cursor-pointer"
            >
              <Guitar className="w-3.5 h-3.5 text-amber-400" />
              <span className="font-medium">{setup.tuning_name}</span>
              <span className="text-amber-300 font-mono">
                {setup.capo_fret > 0 ? `Capo ${setup.capo_fret}` : 'No Capo'}
              </span>
              <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
            </button>

            {capoMenuOpen && (
              <div className="absolute right-0 mt-2 w-80 rounded-xl bg-[#131922] border border-slate-700 shadow-2xl shadow-black/70 p-3 z-50 space-y-3">
                {capo_candidates && capo_candidates.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1">
                      <Award className="w-3.5 h-3.5 text-amber-400" />
                      <span>AIおすすめ カポ・チューニング候補</span>
                    </div>
                    <div className="space-y-1 max-h-44 overflow-y-auto pr-1">
                      {capo_candidates.slice(0, 5).map((cand, idx) => {
                        const isActive =
                          cand.tuning_name === setup.tuning_name &&
                          cand.capo_fret === setup.capo_fret;
                        return (
                          <button
                            key={`${cand.tuning_name}-${cand.capo_fret}-${idx}`}
                            type="button"
                            onClick={() =>
                              handleSelectCandidate(
                                cand.tuning_name,
                                cand.open_strings_midi,
                                cand.capo_fret
                              )
                            }
                            className={`w-full text-left px-2.5 py-2 rounded-lg border transition cursor-pointer ${
                              isActive
                                ? 'bg-amber-500/15 border-amber-500/60'
                                : 'bg-[#0d1117] border-slate-800 hover:border-slate-600'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2 text-xs">
                              <span className="font-semibold text-slate-100">
                                {cand.tuning_name} · Capo {cand.capo_fret}
                              </span>
                              {idx === 0 && (
                                <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px] font-semibold">
                                  おすすめ
                                </span>
                              )}
                            </div>
                            <p className="text-[11px] text-slate-400 mt-0.5">{cand.reason}</p>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="border-t border-slate-800 pt-2.5 space-y-2">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                    手動チューニング＆カポ
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {PRESET_TUNINGS.map((preset) => (
                      <button
                        key={preset.name}
                        type="button"
                        onClick={() =>
                          handleSelectCandidate(
                            preset.name,
                            preset.open_strings_midi,
                            setup.capo_fret
                          )
                        }
                        className={`px-2 py-1.5 rounded-lg text-[11px] font-medium border transition cursor-pointer truncate ${
                          setup.tuning_name === preset.name
                            ? 'bg-amber-500/15 border-amber-500/50 text-amber-300'
                            : 'bg-[#0d1117] border-slate-800 text-slate-300 hover:border-slate-600'
                        }`}
                      >
                        {preset.name}
                      </button>
                    ))}
                  </div>

                  <div className="flex items-center justify-between bg-[#0d1117] border border-slate-800 rounded-lg px-2.5 py-1.5">
                    <span className="text-xs text-slate-300">カポフレット</span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={setup.capo_fret <= 0}
                        onClick={() =>
                          handleSelectCandidate(
                            setup.tuning_name,
                            setup.open_strings_midi,
                            Math.max(0, setup.capo_fret - 1)
                          )
                        }
                        className="w-6 h-6 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-bold cursor-pointer"
                      >
                        -
                      </button>
                      <span className="w-8 text-center font-mono text-xs text-amber-300">
                        {setup.capo_fret}
                      </span>
                      <button
                        type="button"
                        disabled={setup.capo_fret >= 12}
                        onClick={() =>
                          handleSelectCandidate(
                            setup.tuning_name,
                            setup.open_strings_midi,
                            Math.min(12, setup.capo_fret + 1)
                          )
                        }
                        className="w-6 h-6 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-bold cursor-pointer"
                      >
                        +
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Fingering Mode Pills */}
          <div
            className="hidden lg:flex items-center rounded-lg bg-[#131922] border border-slate-800 p-0.5"
            role="group"
            aria-label="運指モード"
          >
            {FINGERING_MODES.map((m) => (
              <button
                key={m.value}
                type="button"
                onClick={() => handleFingeringMode(m.value)}
                className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition cursor-pointer ${
                  setup.fingering_mode === m.value
                    ? 'bg-amber-500/20 text-amber-300'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {/* Rhythm Quick-Adjust Popover */}
          <div ref={rhythmMenuRef} className="relative">
            <button
              type="button"
              onClick={() => setRhythmMenuOpen((v) => !v)}
              title="拍・テンポ微調整"
              className="h-8 px-2.5 rounded-lg bg-[#131922] hover:bg-slate-800 border border-slate-700/80 text-xs text-slate-300 hover:text-white flex items-center gap-1.5 transition cursor-pointer"
            >
              <SlidersHorizontal className="w-3.5 h-3.5 text-slate-400" />
              <span className="hidden sm:inline">拍調整</span>
            </button>

            {rhythmMenuOpen && (
              <div className="absolute right-0 mt-2 w-64 rounded-xl bg-[#131922] border border-slate-700 shadow-2xl shadow-black/70 p-3 z-50 space-y-3">
                <div className="space-y-1.5">
                  <div className="text-[11px] font-semibold text-slate-300">倍テン / ハーフテン</div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {[
                      { mult: 0.5, label: '0.5x' },
                      { mult: 1.0, label: '標準 1x' },
                      { mult: 2.0, label: '2.0x' },
                    ].map((opt) => (
                      <button
                        key={opt.mult}
                        type="button"
                        onClick={() => {
                          setRhythmMenuOpen(false);
                          void regridRhythm(opt.mult, score.beat_offset);
                        }}
                        className={`py-1.5 rounded-lg text-xs font-mono border transition cursor-pointer ${
                          Math.abs((score.tempo_multiplier || 1) - opt.mult) < 0.05
                            ? 'bg-amber-500/15 border-amber-500/60 text-amber-300'
                            : 'bg-[#0d1117] border-slate-800 text-slate-300 hover:border-slate-600'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="space-y-1.5 border-t border-slate-800 pt-2.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-semibold text-slate-300">1拍目オフセット</span>
                    <span className="font-mono text-amber-300">
                      {score.beat_offset >= 0 ? `+${score.beat_offset}` : score.beat_offset} 拍
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    <button
                      type="button"
                      onClick={() => void regridRhythm(score.tempo_multiplier || 1, (score.beat_offset || 0) - 1)}
                      className="py-1.5 rounded-lg bg-[#0d1117] hover:bg-slate-800 border border-slate-800 text-xs text-slate-200 cursor-pointer"
                    >
                      -1 拍
                    </button>
                    <button
                      type="button"
                      onClick={() => void regridRhythm(score.tempo_multiplier || 1, 0)}
                      className="py-1.5 rounded-lg bg-[#0d1117] hover:bg-slate-800 border border-slate-800 text-xs text-slate-400 cursor-pointer"
                    >
                      リセット
                    </button>
                    <button
                      type="button"
                      onClick={() => void regridRhythm(score.tempo_multiplier || 1, (score.beat_offset || 0) + 1)}
                      className="py-1.5 rounded-lg bg-[#0d1117] hover:bg-slate-800 border border-slate-800 text-xs text-slate-200 cursor-pointer"
                    >
                      +1 拍
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Undo / Redo */}
          <div className="flex items-center rounded-lg bg-[#131922] border border-slate-800 p-0.5">
            <button
              type="button"
              onClick={() => void undo()}
              disabled={pastScores.length === 0}
              title="元に戻す (Ctrl+Z)"
              aria-label="元に戻す"
              className="p-1.5 rounded text-slate-300 hover:text-white hover:bg-slate-800 disabled:opacity-35 cursor-pointer disabled:cursor-not-allowed transition"
            >
              <Undo2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => void redo()}
              disabled={futureScores.length === 0}
              title="やり直し (Ctrl+Y)"
              aria-label="やり直し"
              className="p-1.5 rounded text-slate-300 hover:text-white hover:bg-slate-800 disabled:opacity-35 cursor-pointer disabled:cursor-not-allowed transition"
            >
              <Redo2 className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* View Toggles */}
          <div className="hidden md:flex items-center gap-1 rounded-lg bg-[#131922] border border-slate-800 p-0.5">
            <button
              type="button"
              onClick={() =>
                setStaveProfile(staveProfile === 'tab_only' ? 'score_tab' : 'tab_only')
              }
              title="TABのみ / 五線譜+TAB 切替"
              className={`px-2 py-1 rounded text-[11px] font-medium transition cursor-pointer ${
                staveProfile === 'score_tab'
                  ? 'bg-slate-700 text-white'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              {staveProfile === 'tab_only' ? 'TABのみ' : '五線+TAB'}
            </button>

            <button
              type="button"
              onClick={() => setShowChords(!showChords)}
              title="コード記号の表示切替"
              className={`px-2 py-1 rounded text-[11px] font-medium transition cursor-pointer ${
                showChords ? 'bg-amber-500/15 text-amber-300' : 'text-slate-500 hover:text-slate-300'
              }`}
            >
              コード
            </button>

            <button
              type="button"
              onClick={() => setLayoutMode(layoutMode === 'page' ? 'horizontal' : 'page')}
              title={layoutMode === 'page' ? '横スクロール表示へ' : 'ページ折り返し表示へ'}
              aria-label="レイアウト切替"
              className="p-1 rounded text-slate-300 hover:text-white hover:bg-slate-800 transition cursor-pointer"
            >
              {layoutMode === 'page' ? (
                <LayoutGrid className="w-3.5 h-3.5" />
              ) : (
                <Columns2 className="w-3.5 h-3.5" />
              )}
            </button>

            <button
              type="button"
              onClick={() => setSheetTheme(sheetTheme === 'paper' ? 'slate' : 'paper')}
              title={sheetTheme === 'paper' ? 'ダーク譜面へ切替' : 'ホワイト譜面へ切替'}
              aria-label="譜面テーマ切替"
              className="p-1 rounded text-slate-300 hover:text-white hover:bg-slate-800 transition cursor-pointer"
            >
              {sheetTheme === 'paper' ? (
                <Sun className="w-3.5 h-3.5 text-amber-300" />
              ) : (
                <Moon className="w-3.5 h-3.5 text-sky-300" />
              )}
            </button>
          </div>

          {activeProject.media.has_video && (
            <button
              type="button"
              onClick={() => setShowVideoPiP(!showVideoPiP)}
              title="同期動画PiPの表示切替"
              className={`h-8 px-2.5 rounded-lg border text-xs flex items-center gap-1 transition cursor-pointer ${
                showVideoPiP
                  ? 'bg-amber-500/15 border-amber-500/50 text-amber-300'
                  : 'bg-[#131922] border-slate-700 text-slate-400 hover:text-slate-200'
              }`}
            >
              <Video className="w-3.5 h-3.5" />
              <span className="hidden xl:inline">動画</span>
            </button>
          )}

          <ExportMenu onPrintPdf={onPrintPdf} />
        </div>
      </div>
    </header>
  );
};
