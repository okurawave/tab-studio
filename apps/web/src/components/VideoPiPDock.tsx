import React, { useEffect, useRef, useState } from 'react';
import { FlipHorizontal2, Maximize2, Minimize2, Video, X } from 'lucide-react';
import { apiClient } from '../api/client';
import type { SyncPlayerState } from '../audio/SyncPlayerEngine';
import { useStudioStore } from '../store/useStudioStore';

interface VideoPiPDockProps {
  playerState: SyncPlayerState;
}

export const VideoPiPDock: React.FC<VideoPiPDockProps> = ({ playerState }) => {
  const activeProject = useStudioStore((s) => s.activeProject);
  const showVideoPiP = useStudioStore((s) => s.showVideoPiP);
  const setShowVideoPiP = useStudioStore((s) => s.setShowVideoPiP);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [mirrored, setMirrored] = useState(false);
  const [expanded, setExpanded] = useState(false);

  const hasVideo = Boolean(activeProject?.media.has_video);
  const videoUrl =
    activeProject && hasVideo ? apiClient.getMediaUrl(activeProject.project_id, 'video') : null;

  // Synchronize video element with master WebAudio clock (< 80ms drift tolerance)
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !videoUrl || !showVideoPiP) return;

    const targetSec = Math.max(0, playerState.currentTimeMs / 1000);
    if (Math.abs(video.playbackRate - playerState.playbackRate) > 0.01) {
      video.playbackRate = playerState.playbackRate;
    }

    const drift = Math.abs(video.currentTime - targetSec);
    if (drift > 0.08 && Number.isFinite(targetSec)) {
      try {
        video.currentTime = targetSec;
      } catch {
        // video metadata not loaded yet
      }
    }

    if (playerState.isPlaying && video.paused) {
      void video.play().catch(() => undefined);
    } else if (!playerState.isPlaying && !video.paused) {
      video.pause();
    }
  }, [
    playerState.currentTimeMs,
    playerState.isPlaying,
    playerState.playbackRate,
    showVideoPiP,
    videoUrl,
  ]);

  if (!hasVideo || !videoUrl || !showVideoPiP) {
    return null;
  }

  return (
    <aside
      aria-label="同期動画 PiP"
      className={`no-print fixed right-4 bottom-24 z-30 rounded-2xl overflow-hidden bg-[#0d1117] border border-slate-700/90 shadow-2xl shadow-black/70 transition-all ${
        expanded ? 'w-[440px]' : 'w-[280px]'
      }`}
    >
      {/* PiP Header */}
      <div className="flex items-center justify-between px-3 py-1.5 bg-[#131922] border-b border-slate-800">
        <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-300">
          <Video className="w-3.5 h-3.5 text-amber-400" />
          <span>同期動画 PiP</span>
          {mirrored && (
            <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300 text-[10px]">
              反転
            </span>
          )}
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setMirrored((v) => !v)}
            title="左右反転 (運指確認用)"
            aria-label="左右反転"
            className={`p-1 rounded transition cursor-pointer ${
              mirrored
                ? 'bg-amber-500/20 text-amber-300'
                : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800'
            }`}
          >
            <FlipHorizontal2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            title={expanded ? '縮小' : '拡大'}
            aria-label={expanded ? '動画を縮小' : '動画を拡大'}
            className="p-1 rounded text-slate-400 hover:text-slate-100 hover:bg-slate-800 transition cursor-pointer"
          >
            {expanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={() => setShowVideoPiP(false)}
            title="閉じる"
            aria-label="PiPを閉じる"
            className="p-1 rounded text-slate-400 hover:text-rose-400 hover:bg-slate-800 transition cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Synced Video Surface (muted because WebAudio SyncPlayerEngine drives stem audio) */}
      <div className="bg-black aspect-video relative">
        <video
          ref={videoRef}
          src={videoUrl}
          muted
          playsInline
          preload="auto"
          className={`w-full h-full object-contain transition-transform duration-200 ${
            mirrored ? '-scale-x-100' : ''
          }`}
        />
      </div>
    </aside>
  );
};
