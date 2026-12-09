import React, { useMemo, useRef, useState } from 'react';
import {
  Cpu,
  Disc3,
  FileAudio,
  Film,
  Guitar,
  Link2,
  Music2,
  Sparkles,
  Trash2,
  Upload,
  Zap,
} from 'lucide-react';
import { formatTimeMs } from '../score/beatMap';
import { useStudioStore } from '../store/useStudioStore';
import {
  normalizeTranscriberEntry,
  type GuitarStyleHint,
  type ProjectSummary,
} from '../types/api';

const STYLE_OPTIONS: Array<{
  value: GuitarStyleHint;
  label: string;
  desc: string;
}> = [
  { value: 'auto', label: '自動判別', desc: 'バンド/ソロを自動認識' },
  { value: 'electric_band', label: 'エレキ・バンド曲', desc: 'ギター分離を優先' },
  { value: 'acoustic_band', label: 'アコギ・バンド', desc: '開放弦・カポ重視' },
  { value: 'solo_guitar', label: 'アコギ・ソロギター', desc: '分離せず原音直採譜' },
];

function isLikelyUrl(text: string): boolean {
  const trimmed = text.trim();
  return /^https?:\/\/.+/i.test(trimmed);
}

export const HomeScreen: React.FC = () => {
  const health = useStudioStore((s) => s.health);
  const models = useStudioStore((s) => s.models);
  const projects = useStudioStore((s) => s.projects);
  const errorBanner = useStudioStore((s) => s.errorBanner);
  const clearError = useStudioStore((s) => s.clearError);
  const startFromUrl = useStudioStore((s) => s.startFromUrl);
  const startFromFile = useStudioStore((s) => s.startFromFile);
  const startDemo = useStudioStore((s) => s.startDemo);
  const openProject = useStudioStore((s) => s.openProject);
  const deleteProject = useStudioStore((s) => s.deleteProject);

  const [urlInput, setUrlInput] = useState('');
  const [styleHint, setStyleHint] = useState<GuitarStyleHint>('auto');
  const [selectedTranscriber, setSelectedTranscriber] = useState<string>('');
  const [isDragging, setIsDragging] = useState(false);
  const [pasteDetected, setPasteDetected] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const transcriberOptions = useMemo(() => {
    const raw = models?.available_transcribers ?? [];
    return raw.map(normalizeTranscriberEntry);
  }, [models]);

  const effectiveTranscriber = selectedTranscriber || models?.active_transcriber || '';

  const handleUrlSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!urlInput.trim() || isSubmitting) return;
    setIsSubmitting(true);
    try {
      await startFromUrl(urlInput, styleHint, effectiveTranscriber || null);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handlePaste = (e: React.ClipboardEvent<HTMLInputElement>) => {
    const pasted = e.clipboardData.getData('text');
    if (isLikelyUrl(pasted)) {
      setPasteDetected(true);
      window.setTimeout(() => setPasteDetected(false), 2600);
    }
  };

  const handleFileChosen = async (file: File | undefined) => {
    if (!file || isSubmitting) return;
    setIsSubmitting(true);
    try {
      await startFromFile(file, styleHint, effectiveTranscriber || null);
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    void handleFileChosen(file);
  };

  const handleDemoClick = async (mode: 'electric_band' | 'solo_guitar') => {
    if (isSubmitting) return;
    setIsSubmitting(true);
    try {
      await startDemo(mode);
    } finally {
      setIsSubmitting(false);
    }
  };

  const gpuAvailable = Boolean(health?.cuda_available);
  const gpuLabel = health?.gpu_name || models?.gpu_name || (gpuAvailable ? 'CUDA GPU' : 'CPU Mode');

  return (
    <div className="min-h-screen bg-[#0d1117] text-slate-100 flex flex-col">
      {/* Top Minimal Brand Header */}
      <header className="border-b border-slate-800/80 bg-[#0d1117]/90 backdrop-blur sticky top-0 z-20">
        <div className="max-w-6xl mx-auto px-5 h-15 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-amber-400 to-amber-600 flex items-center justify-center shadow-lg shadow-amber-500/20">
              <Guitar className="w-4.5 h-4.5 text-slate-950" />
            </div>
            <div className="flex items-baseline gap-2">
              <span className="font-bold tracking-tight text-lg text-white">Tab Studio</span>
              <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/25">
                AI Guitar TAB
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5 text-xs">
            <div
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full border ${
                gpuAvailable
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                  : 'bg-slate-800/80 border-slate-700 text-slate-300'
              }`}
              title="ローカルAI推論デバイス"
            >
              {gpuAvailable ? (
                <Zap className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <Cpu className="w-3.5 h-3.5 text-slate-400" />
              )}
              <span className="font-medium truncate max-w-[200px]">{gpuLabel}</span>
            </div>

            {transcriberOptions.length > 0 && (
              <label className="flex items-center gap-1.5 bg-[#131922] border border-slate-700/80 rounded-full px-2.5 py-1 text-slate-300">
                <Sparkles className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                <span className="sr-only">採譜モデル</span>
                <select
                  aria-label="採譜モデル選択"
                  value={effectiveTranscriber}
                  onChange={(e) => setSelectedTranscriber(e.target.value)}
                  className="bg-transparent text-xs font-medium text-slate-200 focus:outline-none cursor-pointer"
                >
                  {transcriberOptions.map((item) => (
                    <option
                      key={item.id}
                      value={item.id}
                      disabled={!item.available}
                      className="bg-[#131922] text-slate-100"
                    >
                      {item.is_custom ? `★ ${item.label} (Colab)` : item.label}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-5xl w-full mx-auto px-5 py-10 sm:py-14 space-y-12">
        {/* Hero Input Card */}
        <section className="space-y-6 text-center">
          <div className="space-y-2.5">
            <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-white">
              YouTubeから<span className="text-amber-400">弾けるギターTAB</span>を自動採譜
            </h1>
            <p className="text-sm sm:text-base text-slate-400 max-w-2xl mx-auto">
              ギター分離・BPM/コード解析・運指＆カポ最適化まで全自動。原曲・ギター抜き練習・動画PiP同期と、1クリック運指修正をひとつのスタジオで。
            </p>
          </div>

          {errorBanner && (
            <div
              role="alert"
              className="max-w-2xl mx-auto flex items-center justify-between gap-3 px-4 py-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-200 text-sm text-left"
            >
              <span>{errorBanner}</span>
              <button
                type="button"
                onClick={clearError}
                className="text-xs px-2 py-1 rounded bg-rose-500/20 hover:bg-rose-500/30 text-rose-100"
              >
                閉じる
              </button>
            </div>
          )}

          {/* Centered URL Paste Bar */}
          <form
            onSubmit={handleUrlSubmit}
            className="max-w-3xl mx-auto bg-[#131922] border border-slate-700/80 rounded-2xl p-3 sm:p-4 shadow-2xl shadow-black/40 space-y-4"
          >
            <div className="flex flex-col sm:flex-row gap-2.5">
              <div className="relative flex-1">
                <Link2 className="w-4.5 h-4.5 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                <input
                  type="url"
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                  onPaste={handlePaste}
                  placeholder="YouTubeのURLをペースト (例: https://www.youtube.com/watch?v=...)"
                  aria-label="YouTube URL"
                  className="w-full h-12 pl-10 pr-4 rounded-xl bg-[#0d1117] border border-slate-700/90 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-amber-500 focus:ring-2 focus:ring-amber-500/20 transition"
                />
                {pasteDetected && (
                  <span className="absolute right-3 top-1/2 -translate-y-1/2 text-[11px] font-medium px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                    URLを検出しました
                  </span>
                )}
              </div>

              <button
                type="submit"
                disabled={!urlInput.trim() || isSubmitting}
                className="h-12 px-6 rounded-xl bg-amber-500 hover:bg-amber-400 disabled:opacity-45 disabled:hover:bg-amber-500 text-slate-950 font-semibold text-sm flex items-center justify-center gap-2 transition shadow-lg shadow-amber-500/20 cursor-pointer disabled:cursor-not-allowed shrink-0"
              >
                <Sparkles className="w-4 h-4" />
                <span>TABを自動採譜</span>
              </button>
            </div>

            {/* Style Selector Pills */}
            <div className="flex flex-wrap items-center justify-center sm:justify-between gap-2 pt-1">
              <div className="flex flex-wrap items-center gap-1.5" role="radiogroup" aria-label="演奏スタイル">
                {STYLE_OPTIONS.map((opt) => {
                  const active = styleHint === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      onClick={() => setStyleHint(opt.value)}
                      title={opt.desc}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer border ${
                        active
                          ? 'bg-amber-500/15 border-amber-500/60 text-amber-300'
                          : 'bg-[#0d1117] border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
              <span className="text-[11px] text-slate-500">
                {STYLE_OPTIONS.find((o) => o.value === styleHint)?.desc}
              </span>
            </div>
          </form>

          {/* Secondary Actions: Local Upload Dropzone + Demo Quick-Try */}
          <div className="max-w-3xl mx-auto grid grid-cols-1 md:grid-cols-2 gap-3.5 text-left">
            {/* Local Audio/Video Dropzone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              className={`rounded-2xl border border-dashed p-4 flex items-center gap-3.5 transition cursor-pointer ${
                isDragging
                  ? 'bg-amber-500/10 border-amber-400'
                  : 'bg-[#131922]/70 border-slate-700/80 hover:border-slate-500 hover:bg-[#131922]'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*,video/*,.mp3,.wav,.flac,.m4a,.mp4,.webm"
                className="hidden"
                aria-label="ローカル音声・動画ファイルをアップロード"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = '';
                  void handleFileChosen(file);
                }}
              />
              <div className="w-10 h-10 rounded-xl bg-slate-800/90 border border-slate-700 flex items-center justify-center shrink-0">
                <Upload className="w-5 h-5 text-amber-400" />
              </div>
              <div className="min-w-0">
                <div className="text-sm font-semibold text-slate-100">ローカル音声・動画をドロップ</div>
                <div className="text-xs text-slate-400 truncate">MP3 / WAV / M4A / MP4 対応</div>
              </div>
            </div>

            {/* Quick-Try Demo Buttons */}
            <div className="rounded-2xl bg-[#131922]/70 border border-slate-800 p-4 flex flex-col justify-between gap-2.5">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-300">
                <Disc3 className="w-4 h-4 text-emerald-400" />
                <span>オフラインですぐ試せるデモ曲</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={isSubmitting}
                  onClick={() => void handleDemoClick('electric_band')}
                  className="px-3 py-2 rounded-xl bg-[#0d1117] hover:bg-slate-800 border border-slate-700/80 hover:border-amber-500/50 text-xs font-medium text-slate-200 transition cursor-pointer flex items-center justify-center gap-1.5"
                >
                  <Zap className="w-3.5 h-3.5 text-amber-400" />
                  <span>デモ曲 (エレキ)</span>
                </button>
                <button
                  type="button"
                  disabled={isSubmitting}
                  onClick={() => void handleDemoClick('solo_guitar')}
                  className="px-3 py-2 rounded-xl bg-[#0d1117] hover:bg-slate-800 border border-slate-700/80 hover:border-emerald-500/50 text-xs font-medium text-slate-200 transition cursor-pointer flex items-center justify-center gap-1.5"
                >
                  <Music2 className="w-3.5 h-3.5 text-emerald-400" />
                  <span>デモ曲 (アコギ)</span>
                </button>
              </div>
            </div>
          </div>
        </section>

        {/* Saved Project Library */}
        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-400">
              最近のプロジェクト ({projects.length})
            </h2>
          </div>

          {projects.length === 0 ? (
            <div className="rounded-2xl border border-slate-800/80 bg-[#131922]/40 py-10 px-6 text-center text-sm text-slate-500">
              まだ採譜されたプロジェクトがありません。上のURLバーまたは「デモ曲」から始めましょう。
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
              {projects.map((proj) => (
                <ProjectLibraryCard
                  key={proj.project_id}
                  project={proj}
                  onOpen={() => void openProject(proj.project_id)}
                  onDelete={() => void deleteProject(proj.project_id)}
                />
              ))}
            </div>
          )}
        </section>
      </main>
    </div>
  );
};

const ProjectLibraryCard: React.FC<{
  project: ProjectSummary;
  onOpen: () => void;
  onDelete: () => void;
}> = ({ project, onOpen, onDelete }) => {
  const statusColor =
    project.status === 'ready'
      ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
      : project.status === 'failed'
        ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
        : 'bg-amber-500/15 text-amber-300 border-amber-500/30';

  const statusLabel =
    project.status === 'ready'
      ? '採譜完了'
      : project.status === 'failed'
        ? 'エラー'
        : '解析中';

  return (
    <div
      onClick={onOpen}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onOpen();
        }
      }}
      className="group rounded-2xl bg-[#131922] border border-slate-800 hover:border-amber-500/50 p-4 transition cursor-pointer flex flex-col justify-between gap-3 shadow-sm hover:shadow-lg hover:shadow-black/30"
    >
      <div className="space-y-1.5">
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            {project.has_video ? (
              <Film className="w-4 h-4 text-amber-400 shrink-0" />
            ) : (
              <FileAudio className="w-4 h-4 text-slate-400 shrink-0" />
            )}
            <h3 className="font-semibold text-sm text-slate-100 group-hover:text-amber-300 transition truncate">
              {project.title}
            </h3>
          </div>
          <span className={`text-[10px] font-medium px-2 py-0.5 rounded-full border shrink-0 ${statusColor}`}>
            {statusLabel}
          </span>
        </div>
        {project.artist && (
          <p className="text-xs text-slate-400 truncate">{project.artist}</p>
        )}
      </div>

      <div className="flex items-center justify-between pt-2 border-t border-slate-800/80 text-[11px] text-slate-400">
        <div className="flex items-center gap-2 font-mono">
          <span>{Math.round(project.bpm)} BPM</span>
          <span>·</span>
          <span>{project.tuning_name}</span>
          {project.capo_fret > 0 && (
            <>
              <span>·</span>
              <span className="text-amber-400">Capo {project.capo_fret}</span>
            </>
          )}
        </div>
        <div className="flex items-center gap-2">
          <span className="font-mono text-slate-500">{formatTimeMs(project.duration_ms)}</span>
          <button
            type="button"
            aria-label={`${project.title} を削除`}
            onClick={(e) => {
              e.stopPropagation();
              onDelete();
            }}
            className="p-1 rounded-md text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 transition cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
};
