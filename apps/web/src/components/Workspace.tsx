import { useStudioStore } from '../store/useStudioStore';
import { AnalysisProgressBanner } from './AnalysisProgressBanner';
import { ExportModal } from './ExportModal';
import { FretboardView } from './FretboardView';
import { InspectorPane } from './InspectorPane';
import { MixerBar } from './MixerBar';
import { TabEditor } from './TabEditor';
import { TimelineWavePane } from './TimelineWavePane';
import { TopBar } from './TopBar';
import { VideoPane } from './VideoPane';

export function Workspace() {
  const uiMode = useStudioStore((state) => state.uiMode);
  const lastError = useStudioStore((state) => state.lastError);
  const dismissError = useStudioStore((state) => state.dismissError);
  const hasVideo = useStudioStore((state) => state.project?.mediaAsset.hasVideoTrack ?? false);
  const editing = uiMode === 'edit';
  return (
    <div className="flex h-dvh min-h-0 flex-col">
      <TopBar />
      <AnalysisProgressBanner />
      <div className={`grid min-h-0 flex-1 ${editing ? 'xl:grid-cols-[minmax(0,1fr)_320px]' : 'grid-cols-1'}`}>
        <div className="flex min-h-0 min-w-0 flex-col">
          <div className={`grid min-h-0 flex-1 ${editing ? 'grid-rows-[minmax(150px,0.7fr)_minmax(120px,0.55fr)_minmax(180px,1fr)]' : 'grid-rows-[minmax(190px,0.9fr)_minmax(88px,0.35fr)_minmax(200px,1fr)]'}`}>
            <div className="flex min-h-0 border-b border-studio-line">
              {hasVideo ? <VideoPane /> : null}
              <FretboardView />
            </div>
            <TimelineWavePane />
            <TabEditor />
          </div>
          <MixerBar />
        </div>
        {editing ? <InspectorPane /> : null}
      </div>
      {lastError ? (
        <div role="alert" className="flex items-center justify-between gap-3 border-t border-studio-warn/40 bg-studio-warn/10 px-3 py-2 text-sm">
          <p>{lastError}</p>
          <button type="button" onClick={dismissError}>
            閉じる
          </button>
        </div>
      ) : null}
      <ExportModal />
    </div>
  );
}
