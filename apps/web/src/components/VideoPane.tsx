import { ChevronDown, ChevronUp } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { getAudioEngine } from '../audio/AudioEngine';
import { recallMediaUrl } from '../audio/bufferCache';
import { useStudioStore } from '../store/useStudioStore';

export function VideoPane() {
  const project = useStudioStore((state) => state.project);
  const collapsed = useStudioStore((state) => state.videoCollapsed);
  const setVideoCollapsed = useStudioStore((state) => state.setVideoCollapsed);
  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const engine = getAudioEngine();
    engine.attachVideo(videoRef.current);
    return () => engine.attachVideo(null);
  }, [collapsed, project?.projectId]);

  if (!project?.mediaAsset.hasVideoTrack) {
    return null;
  }
  const recalled = recallMediaUrl(project.projectId);
  const source = recalled ?? (project.mediaAsset.sourceUriOrPath.startsWith('blob:') || project.mediaAsset.sourceUriOrPath.startsWith('http')
    ? project.mediaAsset.sourceUriOrPath
    : null);

  return (
    <section className="flex w-72 shrink-0 flex-col border-r border-studio-line bg-black">
      <div className="flex items-center justify-between px-2 py-1 text-xs text-studio-muted">
        <span>動画</span>
        <button type="button" aria-label={collapsed ? '動画を開く' : '動画を畳む'} onClick={() => setVideoCollapsed(!collapsed)}>
          {collapsed ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
        </button>
      </div>
      {collapsed ? null : source ? (
        <video ref={videoRef} className="h-full max-h-52 w-full bg-black object-contain" src={source} playsInline preload="metadata" />
      ) : (
        <p className="px-3 py-6 text-xs text-studio-muted">映像ファイルが手元にないため、プレビューは最小化しています。</p>
      )}
    </section>
  );
}
