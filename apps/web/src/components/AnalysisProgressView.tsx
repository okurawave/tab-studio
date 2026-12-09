import React from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Cpu,
  Loader2,
  RefreshCw,
  Zap,
} from 'lucide-react';
import { useStudioStore } from '../store/useStudioStore';
import { normalizeProgressRatio, type JobStage } from '../types/api';

const PIPELINE_STEPS: Array<{
  stage: JobStage;
  label: string;
  desc: string;
}> = [
  { stage: 'ingest', label: '音源・映像取得', desc: '44.1kHz音声と同期用PiP映像を準備' },
  { stage: 'separation', label: 'GPUギター分離', desc: 'Demucsでギターとバッキングを抽出' },
  { stage: 'rhythm_chords', label: 'BPM・コード解析', desc: '拍グリッドとコード進行を推定' },
  { stage: 'transcription', label: 'AI音符採譜', desc: 'ギター音高・アタック・アーティキュレーション抽出' },
  { stage: 'quantize_fingering', label: '運指・カポ最適化', desc: '弾きやすい弦/フレット配置とカポ候補を生成' },
];

const STAGE_ORDER: Record<JobStage, number> = {
  queued: -1,
  ingest: 0,
  separation: 1,
  rhythm_chords: 2,
  transcription: 3,
  quantize_fingering: 4,
  completed: 5,
  failed: -2,
};

export const AnalysisProgressView: React.FC = () => {
  const jobProgress = useStudioStore((s) => s.jobProgress);
  const health = useStudioStore((s) => s.health);
  const goHome = useStudioStore((s) => s.goHome);
  const retryCurrentAnalysis = useStudioStore((s) => s.retryCurrentAnalysis);

  const stage: JobStage = jobProgress?.stage ?? 'queued';
  const isFailed = stage === 'failed' || jobProgress?.status === 'failed';
  const ratio = normalizeProgressRatio(jobProgress?.progress ?? 0.05);
  const percent = Math.round(ratio * 100);
  const activeStepIdx = STAGE_ORDER[stage] ?? 0;

  return (
    <div className="min-h-screen bg-[#0d1117] text-slate-100 flex flex-col items-center justify-center px-5 py-10">
      <div className="w-full max-w-2xl bg-[#131922] border border-slate-800 rounded-2xl p-6 sm:p-8 shadow-2xl space-y-6">
        <div className="flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={goHome}
            className="text-xs text-slate-400 hover:text-slate-100 flex items-center gap-1.5 transition cursor-pointer"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>ホームに戻る</span>
          </button>

          <div
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border ${
              health?.cuda_available
                ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                : 'bg-slate-800 border-slate-700 text-slate-300'
            }`}
          >
            {health?.cuda_available ? (
              <Zap className="w-3.5 h-3.5 text-emerald-400" />
            ) : (
              <Cpu className="w-3.5 h-3.5 text-slate-400" />
            )}
            <span>{health?.gpu_name || (health?.cuda_available ? 'CUDA GPU' : 'CPU')}</span>
          </div>
        </div>

        <div className="space-y-2">
          <h1 className="text-xl font-bold text-white flex items-center gap-2.5">
            {isFailed ? (
              <>
                <AlertTriangle className="w-5 h-5 text-rose-400" />
                <span>採譜パイプラインでエラーが発生しました</span>
              </>
            ) : (
              <>
                <Loader2 className="w-5 h-5 text-amber-400 animate-spin" />
                <span>AIギター採譜を実行中...</span>
              </>
            )}
          </h1>
          <p className="text-sm text-slate-400">
            {jobProgress?.message || 'パイプラインを初期化しています...'}
          </p>
        </div>

        {/* Progress Bar */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs font-mono">
            <span className="text-slate-400">進行状況</span>
            <span className={isFailed ? 'text-rose-400' : 'text-amber-400'}>{percent}%</span>
          </div>
          <div className="h-2.5 rounded-full bg-[#0d1117] overflow-hidden border border-slate-800">
            <div
              className={`h-full transition-all duration-300 rounded-full ${
                isFailed
                  ? 'bg-rose-500'
                  : 'bg-gradient-to-r from-amber-500 via-amber-400 to-emerald-400'
              }`}
              style={{ width: `${Math.max(4, percent)}%` }}
            />
          </div>
        </div>

        {/* 5-step Visual Tracker */}
        <ol className="space-y-2.5">
          {PIPELINE_STEPS.map((step, idx) => {
            const isDone = !isFailed && activeStepIdx > idx;
            const isCurrent = !isFailed && activeStepIdx === idx;
            return (
              <li
                key={step.stage}
                className={`flex items-center gap-3.5 p-3 rounded-xl border transition ${
                  isCurrent
                    ? 'bg-amber-500/10 border-amber-500/40'
                    : isDone
                      ? 'bg-emerald-500/5 border-emerald-500/25'
                      : 'bg-[#0d1117]/60 border-slate-800/80 opacity-65'
                }`}
              >
                <div className="shrink-0">
                  {isDone ? (
                    <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                  ) : isCurrent ? (
                    <Loader2 className="w-5 h-5 text-amber-400 animate-spin" />
                  ) : (
                    <div className="w-5 h-5 rounded-full border border-slate-600 flex items-center justify-center text-[11px] font-mono text-slate-400">
                      {idx + 1}
                    </div>
                  )}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="text-sm font-semibold text-slate-100">{step.label}</div>
                  <div className="text-xs text-slate-400">{step.desc}</div>
                </div>
              </li>
            );
          })}
        </ol>

        {isFailed && (
          <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-4 space-y-3">
            <p className="text-xs text-rose-200 font-mono break-words">
              {jobProgress?.error || jobProgress?.message || '不明なエラー'}
            </p>
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={() => void retryCurrentAnalysis()}
                className="px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold text-xs flex items-center gap-1.5 transition cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>再試行</span>
              </button>
              <button
                type="button"
                onClick={goHome}
                className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium text-xs transition cursor-pointer"
              >
                ホームに戻る
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
