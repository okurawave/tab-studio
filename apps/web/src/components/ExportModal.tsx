import { useState } from 'react';
import { audibleStemGains } from '../audio/stemMix';
import { useStudioStore } from '../store/useStudioStore';
import type { ExportAudioFormat, ExportAudioMode } from '../types/domain';

export function ExportModal() {
  const open = useStudioStore((state) => state.exportOpen);
  const project = useStudioStore((state) => state.project);
  const setExportOpen = useStudioStore((state) => state.setExportOpen);
  const exportGp5File = useStudioStore((state) => state.exportGp5File);
  const exportMidiFile = useStudioStore((state) => state.exportMidiFile);
  const exportAudioFile = useStudioStore((state) => state.exportAudioFile);
  const exportJsonFile = useStudioStore((state) => state.exportJsonFile);
  const lastError = useStudioStore((state) => state.lastError);
  const [format, setFormat] = useState<ExportAudioFormat>('wav');
  const [mode, setMode] = useState<ExportAudioMode>('backing_no_guitar');
  const [stemId, setStemId] = useState(project?.stems[0]?.stemId ?? '');
  if (!open || !project) {
    return null;
  }
  return (
    <div className="fixed inset-0 z-20 flex items-center justify-center bg-black/55 p-4" role="presentation" onClick={() => setExportOpen(false)}>
      <div role="dialog" aria-modal="true" aria-label="書き出し" className="w-full max-w-lg rounded-2xl border border-studio-line bg-studio-panel p-4" onClick={(event) => event.stopPropagation()}>
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-lg">書き出し</h2>
          <button type="button" onClick={() => setExportOpen(false)} aria-label="書き出しを閉じる">
            閉じる
          </button>
        </div>
        {lastError ? (
          <p role="status" data-testid="export-notice" className="mb-3 rounded-lg border border-studio-warn/40 bg-studio-warn/10 px-3 py-2 text-sm">
            {lastError}
          </p>
        ) : null}
        <div className="grid gap-2">
          <button type="button" className="rounded-lg border border-studio-line px-3 py-2 text-left" onClick={() => void exportGp5File()}>
            Guitar Pro (.gp5)
            <span className="mt-1 block text-xs text-studio-muted">バックエンドがバイナリを生成します。</span>
          </button>
          <button type="button" className="rounded-lg border border-studio-line px-3 py-2 text-left" onClick={() => void exportMidiFile()}>
            MIDI (.mid)
            <span className="mt-1 block text-xs text-studio-muted">未接続時はブラウザ内で標準 MIDI を作ります。</span>
          </button>
          <div className="rounded-lg border border-studio-line px-3 py-2">
            <p>分離音源 / ギター抜き</p>
            <div className="mt-2 flex flex-wrap gap-2 text-xs">
              <label>
                形式
                <select aria-label="音声形式" className="ml-1 rounded bg-studio-bg px-1 py-0.5" value={format} onChange={(event) => setFormat(event.target.value === 'mp3' ? 'mp3' : 'wav')}>
                  <option value="wav">WAV</option>
                  <option value="mp3">MP3</option>
                </select>
              </label>
              <label>
                内容
                <select aria-label="書き出し内容" className="ml-1 rounded bg-studio-bg px-1 py-0.5" value={mode} onChange={(event) => setMode(audioMode(event.target.value))}>
                  <option value="backing_no_guitar">ギター抜き</option>
                  <option value="stem">ステム</option>
                  <option value="custom_mix">現在のミックス</option>
                </select>
              </label>
              {mode === 'stem' ? (
                <label>
                  ステム
                  <select aria-label="書き出すステム" className="ml-1 rounded bg-studio-bg px-1 py-0.5" value={stemId} onChange={(event) => setStemId(event.target.value)}>
                    {project.stems.map((stem) => (
                      <option key={stem.stemId} value={stem.stemId}>
                        {stem.label}
                      </option>
                    ))}
                  </select>
                </label>
              ) : null}
            </div>
            <button
              type="button"
              className="mt-2 rounded bg-studio-accent px-3 py-1 text-sm text-studio-bg"
              onClick={() => {
                const current = useStudioStore.getState().project ?? project;
                void exportAudioFile({
                  mode,
                  format,
                  stemId: mode === 'stem' ? stemId || current.stems[0]?.stemId : undefined,
                  stemGains: mode === 'custom_mix' ? audibleStemGains(current) : undefined,
                });
              }}
            >
              音声を書き出す
            </button>
          </div>
          <button type="button" className="rounded-lg border border-studio-line px-3 py-2 text-left" onClick={() => void exportJsonFile()}>
            プロジェクト (.tabstudio.json)
            <span className="mt-1 block text-xs text-studio-muted">候補、信頼度、同期、練習設定、編集履歴を含みます。</span>
          </button>
        </div>
      </div>
    </div>
  );
}

function audioMode(value: string): ExportAudioMode {
  const mode: ExportAudioMode =
    value === 'stem' || value === 'backing_no_guitar' || value === 'custom_mix' ? value : 'backing_no_guitar';
  switch (mode) {
    case 'stem':
      return 'stem';
    case 'backing_no_guitar':
      return 'backing_no_guitar';
    case 'custom_mix':
      return 'custom_mix';
    default: {
      const _exhaustive: never = mode;
      return _exhaustive;
    }
  }
}
