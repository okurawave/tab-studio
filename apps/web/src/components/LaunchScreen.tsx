import { AlertTriangle, Music, Sparkles, Upload, Youtube } from 'lucide-react';
import { useState, type DragEvent } from 'react';
import type {
  InstrumentKind,
  MlRuntimeHealth,
  SeparationBackend,
  TranscriptionBackend,
} from '../types/domain';
import {
  separationBackendLabel,
  sourceTypeLabel,
  transcriptionBackendLabel,
} from '../utils/labels';
import { formatClock } from '../utils/music';
import { useStudioStore } from '../store/useStudioStore';

const CAPABILITY_KEYS = [
  ['demucs', 'demucs'],
  ['basicPitch', 'Basic Pitch ONNX'],
  ['ytDlp', 'yt-dlp'],
  ['librosa', 'librosa'],
  ['ffmpeg', 'ffmpeg'],
] as const;

const TRANSCRIPTION_BACKENDS: readonly TranscriptionBackend[] = ['auto', 'basic-pitch-onnx', 'dsp'];
const SEPARATION_BACKENDS: readonly SeparationBackend[] = ['auto', 'demucs', 'dsp', 'none'];

function parseTranscriptionBackend(value: string): TranscriptionBackend {
  if (value === 'basic-pitch-onnx' || value === 'dsp') {
    return value;
  }
  return 'auto';
}

function parseSeparationBackend(value: string): SeparationBackend {
  if (value === 'demucs' || value === 'dsp' || value === 'none') {
    return value;
  }
  return 'auto';
}

function capabilityBadgeMeta(
  key: (typeof CAPABILITY_KEYS)[number][0],
  enabled: boolean,
  mlRuntime: MlRuntimeHealth | null,
): { tone: 'ok' | 'warn' | 'muted'; detail: string; suffix: string } {
  if (key === 'basicPitch' && mlRuntime) {
    const bp = mlRuntime.transcription;
    if (bp.inferenceVerified) {
      return {
        tone: 'ok',
        detail: `ONNX推論検証済み (${bp.device})${bp.modelPath ? ` · ${bp.modelPath}` : ''}`,
        suffix: ` (${bp.device})`,
      };
    }
    if (bp.packageAvailable) {
      return {
        tone: 'warn',
        detail: bp.reason ?? 'ONNXモデル未準備のためDSPにフォールバックします',
        suffix: bp.onnxModelReady ? ' (未検証)' : ' (未取得)',
      };
    }
    return {
      tone: 'muted',
      detail: bp.reason ?? 'onnxruntime 未導入 (DSPフォールバック)',
      suffix: '',
    };
  }
  if (key === 'demucs' && mlRuntime) {
    const sep = mlRuntime.separation;
    if (sep.packageAvailable && sep.inferenceVerified) {
      return {
        tone: sep.modelReady ? 'ok' : 'warn',
        detail: sep.reason ?? `Demucs準備済み (${sep.device})`,
        suffix: ` (${sep.device})`,
      };
    }
    return {
      tone: 'muted',
      detail: sep.reason ?? 'demucs 未導入 (DSPフォールバック)',
      suffix: '',
    };
  }
  return {
    tone: enabled ? 'ok' : 'muted',
    detail: enabled ? '利用可能' : '未導入',
    suffix: '',
  };
}

export function LaunchScreen() {
  const backendOnline = useStudioStore((state) => state.backendOnline);
  const capabilities = useStudioStore((state) => state.capabilities);
  const mlRuntime = useStudioStore((state) => state.mlRuntime);
  const projects = useStudioStore((state) => state.projectList);
  const loadDemo = useStudioStore((state) => state.loadDemo);
  const openProject = useStudioStore((state) => state.openProject);
  const importLocalFile = useStudioStore((state) => state.importLocalFile);
  const importYouTube = useStudioStore((state) => state.importYouTube);
  const deleteListedProject = useStudioStore((state) => state.deleteListedProject);
  const lastError = useStudioStore((state) => state.lastError);
  const dismissError = useStudioStore((state) => state.dismissError);
  const [title, setTitle] = useState('');
  const [artist, setArtist] = useState('');
  const [youtubeUrl, setYoutubeUrl] = useState('');
  const [instrumentKind, setInstrumentKind] = useState<InstrumentKind>('Guitar');
  const [stringCount, setStringCount] = useState(6);
  const [transcriptionBackend, setTranscriptionBackend] = useState<TranscriptionBackend>('auto');
  const [separationBackend, setSeparationBackend] = useState<SeparationBackend>('auto');
  const [dragging, setDragging] = useState(false);

  const fields = {
    title,
    artist,
    instrumentKind,
    stringCount,
    transcriptionBackend,
    separationBackend,
  };

  const mlNotices: string[] = [];
  if (backendOnline && mlRuntime) {
    if (!mlRuntime.transcription.inferenceVerified && mlRuntime.transcription.reason) {
      mlNotices.push(`採譜 ML: ${mlRuntime.transcription.reason}`);
    }
    if (!mlRuntime.separation.inferenceVerified && mlRuntime.separation.reason) {
      mlNotices.push(`音源分離 ML: ${mlRuntime.separation.reason}`);
    }
  }

  const onDrop = (event: DragEvent<HTMLLabelElement>): void => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files[0];
    if (file) {
      void importLocalFile(file, fields);
    }
  };

  return (
    <div className="mx-auto flex min-h-full w-full max-w-5xl flex-col gap-8 px-6 py-10">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs tracking-[0.22em] text-studio-accent uppercase">Tab Studio</p>
          <h1 className="mt-2 text-3xl font-semibold">耳コピと練習を、一つの作業台で。</h1>
          <p className="mt-2 max-w-2xl text-sm text-studio-muted">
            音源を取り込むか、デモ曲で TAB・指板・分離ミックス・書き出しまでの流れをそのまま試せます。
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span
            className={`rounded-full px-2 py-1 ${backendOnline ? 'bg-studio-ok/15 text-studio-ok' : 'bg-studio-warn/15 text-studio-warn'}`}
          >
            {backendOnline ? 'バックエンド接続中' : 'オフライン'}
          </span>
          {CAPABILITY_KEYS.map(([key, label]) => {
            const enabled = capabilities ? capabilities[key] : false;
            const meta = capabilityBadgeMeta(key, enabled, mlRuntime);
            const toneClass =
              meta.tone === 'ok'
                ? 'border-studio-ok/40 text-studio-ok'
                : meta.tone === 'warn'
                  ? 'border-studio-warn/50 bg-studio-warn/10 text-studio-warn'
                  : 'border-studio-line text-studio-muted';
            return (
              <span
                key={key}
                data-testid={`capability-${key}`}
                title={meta.detail}
                className={`rounded-full border px-2 py-1 ${toneClass}`}
              >
                {label}
                {meta.suffix}
              </span>
            );
          })}
        </div>
      </header>

      {mlNotices.length > 0 ? (
        <div
          data-testid="ml-runtime-notice"
          className="flex items-start gap-2 rounded-lg border border-studio-warn/40 bg-studio-warn/10 px-3 py-2 text-xs text-studio-warn"
        >
          <AlertTriangle size={15} className="mt-0.5 shrink-0" />
          <div className="space-y-0.5">
            <p className="font-medium">一部の ML バックエンドが未検証・未導入のため、該当ステージは DSP にフォールバックします。</p>
            {mlNotices.map((notice) => (
              <p key={notice} className="text-studio-muted">
                {notice}
              </p>
            ))}
          </div>
        </div>
      ) : null}

      {lastError ? (
        <div role="alert" className="flex items-start justify-between gap-3 rounded-lg border border-studio-warn/40 bg-studio-warn/10 px-3 py-2 text-sm">
          <p>{lastError}</p>
          <button type="button" className="text-studio-muted" onClick={dismissError} aria-label="エラーを閉じる">
            閉じる
          </button>
        </div>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-[1.3fr_0.7fr]">
        <label
          onDragOver={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          className={`flex min-h-56 cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed px-6 text-center ${dragging ? 'border-studio-accent bg-studio-accent/10' : 'border-studio-line bg-studio-panel'}`}
        >
          <Upload className="mb-3 text-studio-accent" />
          <span className="text-base font-medium">音声・動画をドロップ</span>
          <span className="mt-1 text-sm text-studio-muted">WAV / MP3 / FLAC / MP4 / MOV。クリックでも選べます。</span>
          <input
            className="sr-only"
            type="file"
            accept="audio/*,video/*,.wav,.mp3,.flac,.ogg,.m4a,.aac,.mp4,.webm,.mov,.mkv"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) {
                void importLocalFile(file, fields);
              }
            }}
          />
        </label>
        <div className="flex flex-col gap-3 rounded-2xl border border-studio-line bg-studio-panel p-4">
          <button
            type="button"
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-studio-accent px-4 py-3 font-medium text-studio-bg"
            onClick={() => void loadDemo(instrumentKind, { transcriptionBackend, separationBackend })}
          >
            <Sparkles size={18} />
            デモ曲で試す
          </button>
          <label className="text-xs text-studio-muted">
            曲名
            <input className="mt-1 w-full rounded-md border border-studio-line bg-studio-bg px-2 py-1.5 text-sm text-studio-text" value={title} onChange={(event) => setTitle(event.target.value)} />
          </label>
          <label className="text-xs text-studio-muted">
            アーティスト
            <input className="mt-1 w-full rounded-md border border-studio-line bg-studio-bg px-2 py-1.5 text-sm text-studio-text" value={artist} onChange={(event) => setArtist(event.target.value)} />
          </label>
          <div className="grid grid-cols-2 gap-2">
            <label className="text-xs text-studio-muted">
              楽器
              <select
                className="mt-1 w-full rounded-md border border-studio-line bg-studio-bg px-2 py-1.5 text-sm"
                value={instrumentKind}
                onChange={(event) => {
                  const kind = event.target.value === 'Bass' ? 'Bass' : 'Guitar';
                  setInstrumentKind(kind);
                  setStringCount(kind === 'Bass' ? 4 : 6);
                }}
              >
                <option value="Guitar">ギター</option>
                <option value="Bass">ベース</option>
              </select>
            </label>
            <label className="text-xs text-studio-muted">
              弦数
              <select
                className="mt-1 w-full rounded-md border border-studio-line bg-studio-bg px-2 py-1.5 text-sm"
                value={stringCount}
                onChange={(event) => setStringCount(Number(event.target.value))}
              >
                {[4, 5, 6, 7, 8].map((count) => (
                  <option key={count} value={count}>
                    {count}弦
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <label className="text-xs text-studio-muted">
              採譜エンジン
              <select
                aria-label="採譜エンジン"
                className="mt-1 w-full rounded-md border border-studio-line bg-studio-bg px-2 py-1.5 text-xs text-studio-text"
                value={transcriptionBackend}
                onChange={(event) => setTranscriptionBackend(parseTranscriptionBackend(event.target.value))}
              >
                {TRANSCRIPTION_BACKENDS.map((option) => (
                  <option key={option} value={option}>
                    {transcriptionBackendLabel(option)}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-xs text-studio-muted">
              音源分離
              <select
                aria-label="音源分離"
                className="mt-1 w-full rounded-md border border-studio-line bg-studio-bg px-2 py-1.5 text-xs text-studio-text"
                value={separationBackend}
                onChange={(event) => setSeparationBackend(parseSeparationBackend(event.target.value))}
              >
                {SEPARATION_BACKENDS.map((option) => (
                  <option key={option} value={option}>
                    {separationBackendLabel(option)}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>
      </div>

      <form
        className="flex flex-col gap-2 rounded-2xl border border-studio-line bg-studio-panel p-4 sm:flex-row"
        onSubmit={(event) => {
          event.preventDefault();
          void importYouTube(youtubeUrl, fields);
        }}
      >
        <label className="flex flex-1 items-center gap-2 text-sm">
          <Youtube size={18} className="text-studio-danger" />
          <input
            aria-label="YouTube URL"
            className="w-full bg-transparent outline-none"
            placeholder="https://www.youtube.com/watch?v=..."
            value={youtubeUrl}
            onChange={(event) => setYoutubeUrl(event.target.value)}
          />
        </label>
        <button type="submit" className="rounded-lg border border-studio-line px-3 py-2 text-sm">
          YouTube を取り込む
        </button>
      </form>

      <section>
        <h2 className="mb-3 flex items-center gap-2 text-sm font-medium text-studio-muted">
          <Music size={16} />
          プロジェクト
        </h2>
        {projects.length === 0 ? (
          <p className="text-sm text-studio-muted">まだプロジェクトはありません。デモ曲から始められます。</p>
        ) : (
          <ul className="grid gap-2 sm:grid-cols-2">
            {projects.map((project) => (
              <li key={project.projectId} className="rounded-xl border border-studio-line bg-studio-panel p-3">
                <button type="button" className="w-full text-left" onClick={() => void openProject(project.projectId)}>
                  <span className="block font-medium">{project.title}</span>
                  <span className="mt-1 block text-xs text-studio-muted">
                    {project.artist || 'アーティスト未設定'} · {sourceTypeLabel(project.sourceType)} · {formatClock(project.durationMs)} · {project.trackCount}トラック
                  </span>
                </button>
                <button
                  type="button"
                  className="mt-2 text-xs text-studio-muted"
                  onClick={() => void deleteListedProject(project.projectId)}
                >
                  削除
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
