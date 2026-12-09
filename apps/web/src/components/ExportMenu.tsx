import React, { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Database,
  Download,
  FileArchive,
  FileAudio,
  FileCode2,
  FileMusic,
  Printer,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { useStudioStore } from '../store/useStudioStore';

interface ExportMenuProps {
  onPrintPdf: () => void;
}

export const ExportMenu: React.FC<ExportMenuProps> = ({ onPrintPdf }) => {
  const activeProject = useStudioStore((s) => s.activeProject);
  const saveToCorpus = useStudioStore((s) => s.saveToCorpus);
  const lastCorpusSave = useStudioStore((s) => s.lastCorpusSave);

  const [open, setOpen] = useState(false);
  const [isSavingCorpus, setIsSavingCorpus] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, [open]);

  if (!activeProject) return null;

  const projectId = activeProject.project_id;

  const handleSaveCorpus = async () => {
    setIsSavingCorpus(true);
    try {
      await saveToCorpus();
    } finally {
      setIsSavingCorpus(false);
    }
  };

  return (
    <div ref={menuRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-haspopup="menu"
        className="h-8 px-3 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold text-xs flex items-center gap-1.5 transition cursor-pointer shadow-sm"
      >
        <Download className="w-3.5 h-3.5" />
        <span>エクスポート</span>
      </button>

      {open && (
        <div
          role="menu"
          className="absolute right-0 mt-2 w-72 rounded-xl bg-[#131922] border border-slate-700 shadow-2xl shadow-black/60 p-2 z-50 space-y-1"
        >
          <div className="px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            譜面・練習トラック書き出し
          </div>

          <a
            role="menuitem"
            href={apiClient.getExportUrl(projectId, 'gp5')}
            download
            onClick={() => setOpen(false)}
            className="flex items-center gap-2.5 px-2.5 py-2 rounded-lg hover:bg-slate-800 text-xs text-slate-100 transition"
          >
            <FileCode2 className="w-4 h-4 text-amber-400 shrink-0" />
            <div className="min-w-0">
              <div className="font-medium">Guitar Pro (.gp5)</div>
              <div className="text-[11px] text-slate-400">カポ・運指・コード記号付き</div>
            </div>
          </a>

          <a
            role="menuitem"
            href={apiClient.getExportUrl(projectId, 'midi')}
            download
            onClick={() => setOpen(false)}
            className="flex items-center gap-2.5 px-2.5 py-2 rounded-lg hover:bg-slate-800 text-xs text-slate-100 transition"
          >
            <FileMusic className="w-4 h-4 text-sky-400 shrink-0" />
            <div className="min-w-0">
              <div className="font-medium">MIDI (.mid)</div>
              <div className="text-[11px] text-slate-400">DAW・シンセ連携用</div>
            </div>
          </a>

          <button
            type="button"
            role="menuitem"
            onClick={() => {
              setOpen(false);
              onPrintPdf();
            }}
            className="w-full text-left flex items-center gap-2.5 px-2.5 py-2 rounded-lg hover:bg-slate-800 text-xs text-slate-100 transition cursor-pointer"
          >
            <Printer className="w-4 h-4 text-slate-300 shrink-0" />
            <div className="min-w-0">
              <div className="font-medium">PDF / 印刷</div>
              <div className="text-[11px] text-slate-400">ベクター高解像度TAB印刷</div>
            </div>
          </button>

          {activeProject.media.has_backing && (
            <a
              role="menuitem"
              href={apiClient.getExportUrl(projectId, 'backing_wav')}
              download
              onClick={() => setOpen(false)}
              className="flex items-center gap-2.5 px-2.5 py-2 rounded-lg hover:bg-slate-800 text-xs text-slate-100 transition"
            >
              <FileAudio className="w-4 h-4 text-emerald-400 shrink-0" />
              <div className="min-w-0">
                <div className="font-medium">ギター抜き練習WAV</div>
                <div className="text-[11px] text-slate-400">伴奏トラック単体ダウンロード</div>
              </div>
            </a>
          )}

          <div className="border-t border-slate-800 my-1.5" />

          <div className="px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Colab AIモデル学習連携
          </div>

          <button
            type="button"
            role="menuitem"
            disabled={isSavingCorpus}
            onClick={() => void handleSaveCorpus()}
            className="w-full text-left flex items-center gap-2.5 px-2.5 py-2 rounded-lg hover:bg-emerald-500/10 text-xs text-emerald-300 transition cursor-pointer disabled:opacity-50"
          >
            <Database className="w-4 h-4 text-emerald-400 shrink-0" />
            <div className="min-w-0">
              <div className="font-medium">
                {isSavingCorpus ? '保存中...' : 'Colab教師データとして保存'}
              </div>
              <div className="text-[11px] text-slate-400">
                修正済みTAB＋音源をローカルコーパスへ保存
              </div>
            </div>
          </button>

          {lastCorpusSave && (
            <div className="mx-2 px-2.5 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/25 text-[11px] text-emerald-300 flex items-center gap-1.5">
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">
                保存済み (確定音符 {lastCorpusSave.locked_note_count}件)
              </span>
            </div>
          )}

          <a
            role="menuitem"
            href={apiClient.getExportUrl(projectId, 'corpus_zip')}
            download
            onClick={() => setOpen(false)}
            className="flex items-center gap-2.5 px-2.5 py-2 rounded-lg hover:bg-slate-800 text-xs text-slate-200 transition"
          >
            <FileArchive className="w-4 h-4 text-amber-300 shrink-0" />
            <div className="min-w-0">
              <div className="font-medium">学習データセット (.zip) をDL</div>
              <div className="text-[11px] text-slate-400">Google Colabアップロード用バンドル</div>
            </div>
          </a>
        </div>
      )}
    </div>
  );
};
