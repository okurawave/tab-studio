import React, { useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import * as alphaTab from '@coderline/alphatab';
import { Repeat, Sparkles } from 'lucide-react';
import { syncPlayer, type SyncPlayerState } from '../audio/SyncPlayerEngine';
import { guitarScoreToAlphaTex, multiTrackScoresToAlphaTex } from '../score/alphaTabAdapter';
import { findPlaybackLocation, tickToMs } from '../score/beatMap';
import { useStudioStore } from '../store/useStudioStore';
import type { GuitarScore } from '../types/api';

export interface ScoreCanvasHandle {
  printScore: () => void;
}

interface ScoreCanvasProps {
  playerState: SyncPlayerState;
  canvasRef?: React.Ref<ScoreCanvasHandle>;
}

interface BoxRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export const ScoreCanvas: React.FC<ScoreCanvasProps> = ({ playerState, canvasRef }) => {
  const activeProject = useStudioStore((s) => s.activeProject);
  const staveProfile = useStudioStore((s) => s.staveProfile);
  const layoutMode = useStudioStore((s) => s.layoutMode);
  const sheetTheme = useStudioStore((s) => s.sheetTheme);
  const showChords = useStudioStore((s) => s.showChords);
  const showDualTracks = useStudioStore((s) => s.showDualTracks);
  const selectedNote = useStudioStore((s) => s.selectedNote);
  const selectNote = useStudioStore((s) => s.selectNote);
  const loopStartMeasure = useStudioStore((s) => s.loopStartMeasure);
  const loopEndMeasure = useStudioStore((s) => s.loopEndMeasure);
  const setLoopMeasures = useStudioStore((s) => s.setLoopMeasures);

  const surfaceRef = useRef<HTMLDivElement | null>(null);
  const apiRef = useRef<alphaTab.AlphaTabApi | null>(null);
  const shiftHeldRef = useRef(false);
  const loopAnchorRef = useRef<number | null>(null);
  const scoreRef = useRef<GuitarScore | null>(null);

  const [renderVersion, setRenderVersion] = useState(0);
  const [focusedMeasureIdx, setFocusedMeasureIdx] = useState(0);
  const [renderError, setRenderError] = useState<string | null>(null);

  const score = activeProject?.score ?? null;
  scoreRef.current = score;

  const dualTracks = useMemo(() => {
    if (!showDualTracks || !activeProject?.tracks) return null;
    const leadTrack = activeProject.tracks.find((t) => t.role === 'lead');
    const rhythmTrack = activeProject.tracks.find((t) => t.role === 'rhythm');
    if (!leadTrack || !rhythmTrack) return null;
    return [leadTrack, rhythmTrack];
  }, [showDualTracks, activeProject]);

  const alphaTex = useMemo(() => {
    if (!score || !activeProject) return '';
    const opts = {
      title: activeProject.title,
      artist: activeProject.artist,
      showChords,
    };
    if (dualTracks) {
      return multiTrackScoresToAlphaTex(dualTracks, opts);
    }
    return guitarScoreToAlphaTex(score, opts);
  }, [score, activeProject, showChords, dualTracks]);

  useImperativeHandle(
    canvasRef,
    () => ({
      printScore: () => {
        if (apiRef.current) {
          try {
            apiRef.current.print();
            return;
          } catch {
            // fallback to native print
          }
        }
        window.print();
      },
    }),
    []
  );

  // Track Shift key for Shift+Click A-B loop selection directly on AlphaTab bars
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Shift') shiftHeldRef.current = true;
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === 'Shift') shiftHeldRef.current = false;
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, []);

  // Initialize & re-configure AlphaTab whenever display settings or theme change
  useEffect(() => {
    const container = surfaceRef.current;
    if (!container || typeof window === 'undefined') return;

    // jsdom test environment doesn't support full AlphaTab layout measurements
    const isJsdom = navigator.userAgent.toLowerCase().includes('jsdom');
    if (isJsdom) return;

    const settings = new alphaTab.Settings();
    settings.core.engine = 'svg';
    settings.core.useWorkers = false;
    settings.core.fontDirectory = '/alphatab/font/';
    settings.core.includeNoteBounds = true;
    settings.core.enableLazyLoading = false;

    settings.display.staveProfile =
      staveProfile === 'tab_only'
        ? alphaTab.StaveProfile.Tab
        : alphaTab.StaveProfile.ScoreTab;
    settings.display.layoutMode =
      layoutMode === 'horizontal'
        ? alphaTab.LayoutMode.Horizontal
        : alphaTab.LayoutMode.Page;
    settings.display.scale = 1.05;
    settings.display.barsPerRow = layoutMode === 'page' ? 4 : -1;

    // Tune colors for ultra-legible Paper (Songsterr-like) vs Dark Slate theme
    if (sheetTheme === 'slate') {
      settings.display.resources.mainGlyphColor = new alphaTab.model.Color(241, 245, 249, 255);
      settings.display.resources.secondaryGlyphColor = new alphaTab.model.Color(148, 163, 184, 255);
      settings.display.resources.scoreInfoColor = new alphaTab.model.Color(248, 250, 252, 255);
      settings.display.resources.staffLineColor = new alphaTab.model.Color(71, 85, 105, 255);
      settings.display.resources.barSeparatorColor = new alphaTab.model.Color(100, 116, 139, 255);
      settings.display.resources.barNumberColor = new alphaTab.model.Color(245, 158, 11, 255);
    } else {
      settings.display.resources.mainGlyphColor = new alphaTab.model.Color(15, 23, 42, 255);
      settings.display.resources.secondaryGlyphColor = new alphaTab.model.Color(71, 85, 105, 255);
      settings.display.resources.scoreInfoColor = new alphaTab.model.Color(15, 23, 42, 255);
      settings.display.resources.staffLineColor = new alphaTab.model.Color(148, 163, 184, 255);
      settings.display.resources.barSeparatorColor = new alphaTab.model.Color(100, 116, 139, 255);
      settings.display.resources.barNumberColor = new alphaTab.model.Color(217, 119, 6, 255);
    }

    settings.player.enablePlayer = false;

    setRenderError(null);
    let api: alphaTab.AlphaTabApi;
    try {
      api = new alphaTab.AlphaTabApi(container, settings);
      apiRef.current = api;
    } catch (err) {
      setRenderError(err instanceof Error ? err.message : 'AlphaTab初期化に失敗しました');
      return;
    }

    const offRendered = api.postRenderFinished.on(() => {
      setRenderVersion((v) => v + 1);
    });

    const offError = api.error.on((err) => {
      setRenderError(err.message || '譜面レンダリング中にエラーが発生しました');
    });

    // Click individual note directly on TAB SVG -> open QuickEditPopover!
    const offNoteDown = api.noteMouseDown.on((atNote) => {
      const currentScore = scoreRef.current;
      if (!currentScore) return;
      const barIdx = atNote.beat.voice.bar.index;
      const beatIdx = atNote.beat.index;
      const measure = currentScore.measures[barIdx];
      const beat = measure?.beats[beatIdx];
      if (!measure || !beat) return;

      // In AlphaTab, string 6 = high E (string_number 1), string 1 = low E (string_number 6)
      const targetStringNumber = 7 - atNote.string;
      const matched =
        beat.notes.find((n) => n.string_number === targetStringNumber) ??
        beat.notes.find((n) => n.fret === atNote.fret) ??
        beat.notes[0];

      if (matched) {
        setFocusedMeasureIdx(measure.index);
        selectNote({
          measureIndex: measure.index,
          beatId: beat.beat_id,
          noteId: matched.note_id,
        });
        syncPlayer.previewNote(matched.pitch_midi, matched.articulations.includes('dead_note'));
      }
    });

    // Click any beat -> seek audio clock (or Shift+Click to set A-B loop range)
    const offBeatDown = api.beatMouseDown.on((atBeat) => {
      const currentScore = scoreRef.current;
      if (!currentScore) return;
      const barIdx = atBeat.voice.bar.index;
      const beatIdx = atBeat.index;
      const measure = currentScore.measures[barIdx];
      if (!measure) return;

      setFocusedMeasureIdx(measure.index);

      if (shiftHeldRef.current && loopAnchorRef.current !== null) {
        setLoopMeasures(loopAnchorRef.current, measure.index);
        return;
      }
      loopAnchorRef.current = measure.index;

      const beat = measure.beats[beatIdx] ?? measure.beats[0];
      const targetTick = beat ? beat.start_tick : measure.start_tick;
      const targetMs = tickToMs(targetTick, currentScore.beat_anchors, currentScore.bpm, currentScore.ppq);
      syncPlayer.seek(targetMs);

      if (beat && !beat.is_rest && beat.notes.length > 0) {
        selectNote({
          measureIndex: measure.index,
          beatId: beat.beat_id,
          noteId: beat.notes[0].note_id,
        });
      }
    });

    if (alphaTex) {
      try {
        api.tex(alphaTex);
      } catch (err) {
        setRenderError(err instanceof Error ? err.message : 'alphaTex解析エラー');
      }
    }

    return () => {
      offRendered();
      offError();
      offNoteDown();
      offBeatDown();
      api.destroy();
      apiRef.current = null;
    };
  }, [staveProfile, layoutMode, sheetTheme, selectNote, setLoopMeasures]);

  // Update rendered alphaTex whenever the score edits without tearing down AlphaTab
  useEffect(() => {
    const api = apiRef.current;
    if (!api || !alphaTex) return;
    try {
      setRenderError(null);
      api.tex(alphaTex);
    } catch (err) {
      setRenderError(err instanceof Error ? err.message : '譜面更新エラー');
    }
  }, [alphaTex]);

  const playbackLoc = useMemo(() => {
    if (!score) return { measureIndex: 0, beatIndex: 0, beatId: null, tick: 0, progressInMeasure: 0 };
    return findPlaybackLocation(score, playerState.currentTimeMs);
  }, [score, playerState.currentTimeMs]);

  useEffect(() => {
    if (playerState.isPlaying) {
      setFocusedMeasureIdx(playbackLoc.measureIndex);
    }
  }, [playerState.isPlaying, playbackLoc.measureIndex]);

  // Compute pixel overlays for active bar, playhead cursor, and A-B loop bars from AlphaTab boundsLookup
  const overlayBounds = useMemo(() => {
    const api = apiRef.current;
    const lookup = api?.boundsLookup;
    if (!lookup || !score) {
      return { activeBar: null as BoxRect | null, cursorX: null as number | null, loopBars: [] as BoxRect[] };
    }

    const activeMasterBar = lookup.findMasterBarByIndex(playbackLoc.measureIndex);
    let activeBar: BoxRect | null = null;
    let cursorX: number | null = null;

    if (activeMasterBar) {
      const vb = activeMasterBar.visualBounds;
      activeBar = { x: vb.x, y: vb.y, w: vb.w, h: vb.h };
      cursorX = vb.x + Math.max(0, Math.min(1, playbackLoc.progressInMeasure)) * vb.w;
    }

    const loopBars: BoxRect[] = [];
    if (loopStartMeasure !== null && loopEndMeasure !== null) {
      for (let i = loopStartMeasure; i <= loopEndMeasure; i += 1) {
        const mb = lookup.findMasterBarByIndex(i);
        if (mb) {
          loopBars.push({
            x: mb.visualBounds.x,
            y: mb.visualBounds.y,
            w: mb.visualBounds.w,
            h: mb.visualBounds.h,
          });
        }
      }
    }

    return { activeBar, cursorX, loopBars };
  }, [score, playbackLoc, loopStartMeasure, loopEndMeasure, renderVersion]);

  if (!activeProject || !score) return null;

  const focusedMeasure =
    score.measures.find((m) => m.index === focusedMeasureIdx) ?? score.measures[0] ?? null;

  const handleMeasureChipClick = (measureIdx: number, e: React.MouseEvent) => {
    if (e.shiftKey && loopAnchorRef.current !== null) {
      setLoopMeasures(loopAnchorRef.current, measureIdx);
      return;
    }
    loopAnchorRef.current = measureIdx;
    setFocusedMeasureIdx(measureIdx);
    const m = score.measures.find((item) => item.index === measureIdx);
    if (m) {
      const ms = tickToMs(m.start_tick, score.beat_anchors, score.bpm, score.ppq);
      syncPlayer.seek(ms);
    }
  };

  return (
    <div className="flex-1 flex flex-col max-w-[1440px] w-full mx-auto px-4 py-4 gap-3.5">
      {/* Measure Navigator & Interactive Note Quick-Select Strip */}
      <section
        aria-label="小節ナビゲーターと音符選択"
        className="no-print rounded-2xl bg-[#131922] border border-slate-800/90 p-3 space-y-2.5"
      >
        <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-slate-200">
              小節マップ ({score.measures.length}小節)
            </span>
            <span className="hidden sm:inline text-slate-500">
              クリックでシーク · Shift+クリックでA-Bループ範囲設定
            </span>
          </div>
          <div className="flex items-center gap-2 font-mono text-[11px]">
            <span className="text-amber-300">
              {score.setup.tuning_name}
              {score.setup.capo_fret > 0 ? ` · Capo ${score.setup.capo_fret}` : ''}
            </span>
          </div>
        </div>

        {/* Measure Bar Chips */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
          {score.measures.map((m) => {
            const isPlayingBar = playbackLoc.measureIndex === m.index;
            const isFocused = focusedMeasure?.index === m.index;
            const isInLoop =
              loopStartMeasure !== null &&
              loopEndMeasure !== null &&
              m.index >= loopStartMeasure &&
              m.index <= loopEndMeasure;
            const chordLabel = m.chords[0]?.label;

            return (
              <button
                key={m.index}
                type="button"
                onClick={(e) => handleMeasureChipClick(m.index, e)}
                onDoubleClick={() => setLoopMeasures(m.index, m.index)}
                title={`小節 ${m.index + 1}${chordLabel ? ` (${chordLabel})` : ''} — Shift+クリックでループ範囲、ダブルクリックで1小節ループ`}
                className={`shrink-0 px-2.5 py-1.5 rounded-lg border text-xs transition cursor-pointer flex items-center gap-1.5 ${
                  isPlayingBar
                    ? 'bg-amber-500/20 border-amber-500 text-amber-200 font-semibold'
                    : isInLoop
                      ? 'bg-emerald-500/15 border-emerald-500/60 text-emerald-200'
                      : isFocused
                        ? 'bg-slate-800 border-slate-600 text-white'
                        : 'bg-[#0d1117] border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                <span className="font-mono text-[10px] opacity-75">{m.index + 1}</span>
                {chordLabel && <span className="font-semibold text-amber-300">{chordLabel}</span>}
                {isInLoop && <Repeat className="w-3 h-3 text-emerald-400" />}
              </button>
            );
          })}
        </div>

        {/* Active Measure Note Quick-Picker (guarantees 1-click access to any note in a chord) */}
        {focusedMeasure && (
          <div className="flex items-center gap-2 pt-2 border-t border-slate-800/80 overflow-x-auto">
            <span className="text-[11px] font-medium text-slate-400 shrink-0 flex items-center gap-1">
              <Sparkles className="w-3 h-3 text-amber-400" />
              <span>小節 {focusedMeasure.index + 1} の音符:</span>
            </span>

            {focusedMeasure.beats.every((b) => b.is_rest || b.notes.length === 0) ? (
              <span className="text-[11px] text-slate-500">休符のみ</span>
            ) : (
              <div className="flex items-center gap-1.5">
                {focusedMeasure.beats.map((beat) =>
                  beat.is_rest
                    ? null
                    : beat.notes.map((note) => {
                        const isSelected = selectedNote?.noteId === note.note_id;
                        return (
                          <button
                            key={note.note_id}
                            type="button"
                            onClick={() => {
                              selectNote({
                                measureIndex: focusedMeasure.index,
                                beatId: beat.beat_id,
                                noteId: note.note_id,
                              });
                              syncPlayer.previewNote(
                                note.pitch_midi,
                                note.articulations.includes('dead_note')
                              );
                            }}
                            className={`shrink-0 px-2 py-1 rounded-md text-[11px] font-mono border transition cursor-pointer ${
                              isSelected
                                ? 'bg-amber-500 text-slate-950 border-amber-400 font-bold'
                                : note.user_locked
                                  ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-300 hover:border-emerald-400'
                                  : 'bg-[#0d1117] border-slate-800 text-slate-300 hover:border-amber-500/50 hover:text-amber-200'
                            }`}
                          >
                            {note.string_number}弦{note.fret}f
                          </button>
                        );
                      })
                )}
              </div>
            )}
          </div>
        )}
      </section>

      {/* Primary AlphaTab TAB Sheet */}
      <section
        aria-label="ギターTAB譜面"
        className={`print-only-sheet relative rounded-2xl border shadow-2xl overflow-x-auto transition-colors ${
          sheetTheme === 'paper'
            ? 'bg-[#fcfcfd] border-slate-300/30 text-slate-900'
            : 'bg-[#131922] border-slate-800 text-slate-100'
        }`}
      >
        {renderError && (
          <div className="m-4 p-3 rounded-xl bg-rose-500/15 border border-rose-500/40 text-rose-500 text-xs font-mono">
            譜面描画エラー: {renderError}
          </div>
        )}

        <div className="min-h-[340px] p-4 sm:p-6">
          <div className="relative">
            {/* Loop Range Highlights */}
            {overlayBounds.loopBars.map((rect, idx) => (
              <div
                key={idx}
                className="no-print pointer-events-none absolute rounded bg-emerald-500/15 border border-emerald-500/40 z-10"
                style={{
                  left: rect.x,
                  top: rect.y,
                  width: rect.w,
                  height: rect.h,
                }}
              />
            ))}

            {/* Active Playing Bar Highlight + Playhead Cursor */}
            {overlayBounds.activeBar && (
              <div
                className="no-print pointer-events-none absolute rounded bg-amber-500/10 z-10 transition-all duration-75"
                style={{
                  left: overlayBounds.activeBar.x,
                  top: overlayBounds.activeBar.y,
                  width: overlayBounds.activeBar.w,
                  height: overlayBounds.activeBar.h,
                }}
              />
            )}
            {overlayBounds.activeBar && overlayBounds.cursorX !== null && (
              <div
                className="no-print pointer-events-none absolute w-[3px] rounded-full bg-amber-500 shadow-[0_0_10px_rgba(245,158,11,0.8)] z-20"
                style={{
                  left: overlayBounds.cursorX,
                  top: overlayBounds.activeBar.y,
                  height: overlayBounds.activeBar.h,
                }}
              />
            )}

            {/* AlphaTab SVG Mount Surface */}
            <div ref={surfaceRef} className="at-surface w-full select-none" />
          </div>
        </div>
      </section>
    </div>
  );
};
