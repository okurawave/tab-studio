import { Download, Keyboard, Pause, Play, Redo2, Save, Square, Undo2 } from 'lucide-react';
import { SHORTCUT_HINTS } from '../utils/shortcuts';
import { formatClock, formatMeasureBeat } from '../utils/music';
import { useStudioStore } from '../store/useStudioStore';

const RATE_PRESETS = [0.25, 0.5, 0.75, 0.9, 1, 1.25, 1.5];

export function TopBar() {
  const project = useStudioStore((state) => state.project);
  const playheadMs = useStudioStore((state) => state.playheadMs);
  const isPlaying = useStudioStore((state) => state.isPlaying);
  const uiMode = useStudioStore((state) => state.uiMode);
  const saveStatus = useStudioStore((state) => state.saveStatus);
  const undoStack = useStudioStore((state) => state.undoStack);
  const redoStack = useStudioStore((state) => state.redoStack);
  const helpOpen = useStudioStore((state) => state.helpOpen);
  const togglePlayback = useStudioStore((state) => state.togglePlayback);
  const stopPlayback = useStudioStore((state) => state.stopPlayback);
  const setTitle = useStudioStore((state) => state.setTitle);
  const setPlaybackRate = useStudioStore((state) => state.setPlaybackRate);
  const nudgeTranspose = useStudioStore((state) => state.nudgeTranspose);
  const toggleLoop = useStudioStore((state) => state.toggleLoop);
  const setLoopPoint = useStudioStore((state) => state.setLoopPoint);
  const setMetronome = useStudioStore((state) => state.setMetronome);
  const setCountInBeats = useStudioStore((state) => state.setCountInBeats);
  const setUiMode = useStudioStore((state) => state.setUiMode);
  const undo = useStudioStore((state) => state.undo);
  const redo = useStudioStore((state) => state.redo);
  const saveProject = useStudioStore((state) => state.saveProject);
  const setExportOpen = useStudioStore((state) => state.setExportOpen);
  const setHelpOpen = useStudioStore((state) => state.setHelpOpen);
  const closeProject = useStudioStore((state) => state.closeProject);

  if (!project) {
    return null;
  }
  const practice = project.practiceState;
  const beatsPerBar = project.timelineSync.timeSignatureMap[0]?.numerator ?? 4;
  const saveLabel = saveStatus === 'saving' ? '保存中' : saveStatus === 'saved' ? '保存済み' : saveStatus === 'offline' ? '端末に保存' : saveStatus === 'error' ? '保存失敗' : '保存';

  return (
    <header className="border-b border-studio-line bg-studio-panel px-3 py-2">
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className="text-xs text-studio-muted" onClick={() => void closeProject()}>
          一覧
        </button>
        <input
          aria-label="プロジェクト名"
          className="min-w-40 flex-1 bg-transparent text-sm font-medium outline-none"
          value={project.title}
          onChange={(event) => setTitle(event.target.value)}
        />
        <div className="tab-num flex items-center gap-2 text-sm">
          <button type="button" aria-label={isPlaying ? '一時停止' : '再生'} className="rounded-md bg-studio-accent px-2 py-1 text-studio-bg" onClick={togglePlayback}>
            {isPlaying ? <Pause size={16} /> : <Play size={16} />}
          </button>
          <button type="button" aria-label="停止" className="rounded-md border border-studio-line p-1" onClick={stopPlayback}>
            <Square size={14} />
          </button>
          <span>{formatClock(playheadMs)}</span>
          <span className="text-studio-muted">{formatMeasureBeat(playheadMs, project.timelineSync)}</span>
        </div>
        <div className="flex rounded-md border border-studio-line p-0.5 text-xs">
          <button type="button" aria-pressed={uiMode === 'edit'} className={`rounded px-2 py-1 ${uiMode === 'edit' ? 'bg-studio-accent text-studio-bg' : ''}`} onClick={() => setUiMode('edit')}>
            耳コピ編集
          </button>
          <button type="button" aria-pressed={uiMode === 'practice'} className={`rounded px-2 py-1 ${uiMode === 'practice' ? 'bg-studio-accent text-studio-bg' : ''}`} onClick={() => setUiMode('practice')}>
            練習
          </button>
        </div>
        <button type="button" aria-label="元に戻す" disabled={undoStack.length === 0} className="rounded-md border border-studio-line p-1" onClick={undo}>
          <Undo2 size={14} />
        </button>
        <button type="button" aria-label="やり直す" disabled={redoStack.length === 0} className="rounded-md border border-studio-line p-1" onClick={redo}>
          <Redo2 size={14} />
        </button>
        <button type="button" className="inline-flex items-center gap-1 rounded-md border border-studio-line px-2 py-1 text-xs" onClick={() => void saveProject()}>
          <Save size={14} />
          {saveLabel}
        </button>
        <button type="button" className="inline-flex items-center gap-1 rounded-md border border-studio-line px-2 py-1 text-xs" onClick={() => setExportOpen(true)}>
          <Download size={14} />
          書き出し
        </button>
        <button type="button" aria-label="ショートカット" className="rounded-md border border-studio-line p-1" onClick={() => setHelpOpen(!helpOpen)}>
          <Keyboard size={14} />
        </button>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-3 text-xs">
        <label className="flex items-center gap-2">
          速度
          <input
            aria-label="再生速度"
            type="range"
            min={0.25}
            max={1.5}
            step={0.01}
            value={practice.playbackRate}
            onChange={(event) => setPlaybackRate(Number(event.target.value))}
          />
          <span className="tab-num w-12">{Math.round(practice.playbackRate * 100)}%</span>
        </label>
        <div className="flex gap-1">
          {RATE_PRESETS.map((rate) => (
            <button key={rate} type="button" className={`rounded px-1.5 py-0.5 ${practice.playbackRate === rate ? 'bg-studio-accent text-studio-bg' : 'bg-studio-panel-2'}`} onClick={() => setPlaybackRate(rate)}>
              {Math.round(rate * 100)}
            </button>
          ))}
        </div>
        <button type="button" aria-pressed={practice.loopEnabled} className={`rounded px-2 py-1 ${practice.loopEnabled ? 'bg-studio-accent text-studio-bg' : 'bg-studio-panel-2'}`} onClick={toggleLoop}>
          ループ
        </button>
        <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => setLoopPoint('a')}>
          A
        </button>
        <button type="button" className="rounded bg-studio-panel-2 px-2 py-1" onClick={() => setLoopPoint('b')}>
          B
        </button>
        <button type="button" aria-pressed={practice.metronomeEnabled} className={`rounded px-2 py-1 ${practice.metronomeEnabled ? 'bg-studio-accent text-studio-bg' : 'bg-studio-panel-2'}`} onClick={() => setMetronome(!practice.metronomeEnabled)}>
          メトロノーム
        </button>
        <label>
          カウントイン
          <select
            aria-label="カウントイン"
            className="ml-1 rounded bg-studio-bg px-1 py-0.5"
            value={practice.countInBeats}
            onChange={(event) => setCountInBeats(Number(event.target.value))}
          >
            <option value={0}>オフ</option>
            <option value={beatsPerBar}>1小節</option>
            <option value={beatsPerBar * 2}>2小節</option>
          </select>
        </label>
        <div className="flex items-center gap-1">
          移調
          <button type="button" aria-label="移調を下げる" className="rounded bg-studio-panel-2 px-2" onClick={() => nudgeTranspose(-1)}>
            −
          </button>
          <span className="tab-num w-8 text-center">{practice.transposeSemitones > 0 ? `+${practice.transposeSemitones}` : practice.transposeSemitones}</span>
          <button type="button" aria-label="移調を上げる" className="rounded bg-studio-panel-2 px-2" onClick={() => nudgeTranspose(1)}>
            +
          </button>
        </div>
      </div>
      {helpOpen ? (
        <div className="mt-2 grid gap-1 rounded-lg border border-studio-line bg-studio-bg p-3 text-xs sm:grid-cols-2">
          {SHORTCUT_HINTS.map((hint) => (
            <p key={hint.keys}>
              <span className="tab-num text-studio-accent">{hint.keys}</span>
              <span className="ml-2 text-studio-muted">{hint.description}</span>
            </p>
          ))}
        </div>
      ) : null}
    </header>
  );
}
