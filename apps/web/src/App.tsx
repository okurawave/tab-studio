import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';
import { syncPlayer, type SyncPlayerState } from './audio/SyncPlayerEngine';
import { AnalysisProgressView } from './components/AnalysisProgressView';
import { HomeScreen } from './components/HomeScreen';
import { PlaybackDock } from './components/PlaybackDock';
import { QuickEditPopover } from './components/QuickEditPopover';
import { ScoreCanvas, type ScoreCanvasHandle } from './components/ScoreCanvas';
import { TopStudioBar } from './components/TopStudioBar';
import { VideoPiPDock } from './components/VideoPiPDock';
import { useStudioStore } from './store/useStudioStore';

export const App: React.FC = () => {
  const view = useStudioStore((s) => s.view);
  const activeProject = useStudioStore((s) => s.activeProject);
  const toast = useStudioStore((s) => s.toast);
  const clearToast = useStudioStore((s) => s.clearToast);
  const bootstrap = useStudioStore((s) => s.bootstrap);
  const undo = useStudioStore((s) => s.undo);
  const redo = useStudioStore((s) => s.redo);

  const [playerState, setPlayerState] = useState<SyncPlayerState>(() => syncPlayer.getState());
  const scoreCanvasRef = useRef<ScoreCanvasHandle | null>(null);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  useEffect(() => {
    return syncPlayer.subscribe(setPlayerState);
  }, []);

  // Auto-dismiss toast notifications
  useEffect(() => {
    if (!toast) return;
    const id = window.setTimeout(() => clearToast(), 3800);
    return () => window.clearTimeout(id);
  }, [toast, clearToast]);

  // Global Studio keyboard shortcuts: Space (Play/Pause), Ctrl+Z (Undo), Ctrl+Y / Ctrl+Shift+Z (Redo)
  useEffect(() => {
    if (view !== 'studio') return;

    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')) {
        return;
      }

      if (e.code === 'Space' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        syncPlayer.togglePlayPause();
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
        e.preventDefault();
        void undo();
        return;
      }

      if (
        (e.ctrlKey || e.metaKey) &&
        (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))
      ) {
        e.preventDefault();
        void redo();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [view, undo, redo]);

  const handlePrintPdf = () => {
    scoreCanvasRef.current?.printScore();
  };

  return (
    <div className="min-h-screen bg-[#0d1117] text-slate-100 flex flex-col">
      {view === 'home' && <HomeScreen />}

      {view === 'analyzing' && <AnalysisProgressView />}

      {view === 'studio' && activeProject && (
        <div className="min-h-screen flex flex-col">
          <TopStudioBar onPrintPdf={handlePrintPdf} />

          {activeProject.warnings && activeProject.warnings.length > 0 && (
            <div className="no-print max-w-[1440px] w-full mx-auto px-4 pt-3">
              <div className="rounded-xl bg-amber-500/10 border border-amber-500/30 px-3.5 py-2 text-xs text-amber-200 flex items-center gap-2">
                <AlertCircle className="w-4 h-4 text-amber-400 shrink-0" />
                <span className="truncate">{activeProject.warnings.join(' / ')}</span>
              </div>
            </div>
          )}

          <ScoreCanvas playerState={playerState} canvasRef={scoreCanvasRef} />
          <QuickEditPopover />
          <VideoPiPDock playerState={playerState} />
          <PlaybackDock playerState={playerState} />
        </div>
      )}

      {/* Global Toast */}
      {toast && (
        <div
          role="status"
          className={`no-print fixed top-16 right-4 z-50 flex items-center gap-2 px-3.5 py-2.5 rounded-xl border shadow-2xl text-xs font-medium max-w-sm ${
            toast.kind === 'success'
              ? 'bg-[#131922] border-emerald-500/50 text-emerald-200'
              : toast.kind === 'error'
                ? 'bg-[#131922] border-rose-500/50 text-rose-200'
                : 'bg-[#131922] border-slate-700 text-slate-200'
          }`}
        >
          {toast.kind === 'success' ? (
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
          ) : toast.kind === 'error' ? (
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          ) : (
            <Info className="w-4 h-4 text-amber-400 shrink-0" />
          )}
          <span className="flex-1">{toast.message}</span>
          <button
            type="button"
            onClick={clearToast}
            aria-label="通知を閉じる"
            className="p-0.5 rounded hover:bg-slate-800 text-slate-400 hover:text-white cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
};

export default App;
