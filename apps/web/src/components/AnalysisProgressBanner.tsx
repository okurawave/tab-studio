import { AlertTriangle } from 'lucide-react';
import { useState } from 'react';
import { ANALYSIS_STAGES, type AnalysisStage } from '../types/domain';
import { analysisStageLabel, jobStatusLabel } from '../utils/labels';
import { useStudioStore } from '../store/useStudioStore';

function stageState(current: AnalysisStage, status: string, stage: AnalysisStage): 'done' | 'active' | 'wait' {
  const currentIndex = ANALYSIS_STAGES.indexOf(current);
  const index = ANALYSIS_STAGES.indexOf(stage);
  if (status === 'Completed' || index < currentIndex) {
    return 'done';
  }
  if (index === currentIndex && (status === 'Running' || status === 'Queued')) {
    return 'active';
  }
  return 'wait';
}

export function AnalysisProgressBanner() {
  const project = useStudioStore((state) => state.project);
  const job = useStudioStore((state) => state.job);
  const cancelJob = useStudioStore((state) => state.cancelJob);
  const applyCandidate = useStudioStore((state) => state.applyCandidate);
  const [detailsCollapsed, setDetailsCollapsed] = useState(false);

  if (!project) {
    return null;
  }

  const showJob = job && job.status !== 'Completed';
  const analysisMeta = project.analysisMetadata ?? null;
  const activeBackends =
    (job?.activeBackends && Object.keys(job.activeBackends).length > 0 ? job.activeBackends : null) ??
    analysisMeta?.activeBackends ??
    {};
  const fallbackReasons =
    job?.fallbackReasons && job.fallbackReasons.length > 0
      ? job.fallbackReasons
      : analysisMeta?.fallbackReasons ?? [];
  const fallbackUsed = Boolean(job?.fallbackUsed || analysisMeta?.fallbackUsed || fallbackReasons.length > 0);

  const tuningLocked = project.constraints.some((constraint) => constraint.isActive && constraint.constraintType === 'LockTuning');
  const capoLocked = project.constraints.some((constraint) => constraint.isActive && constraint.constraintType === 'LockCapo');
  const beatLocked = project.constraints.some((constraint) => constraint.isActive && constraint.constraintType === 'LockBeatGrid');
  const prompts = project.hypotheses.filter((hypothesis) => {
    if (hypothesis.targetType === 'Tuning') {
      return !tuningLocked;
    }
    if (hypothesis.targetType === 'Capo') {
      return !capoLocked;
    }
    if (hypothesis.targetType === 'BeatGrid') {
      return !beatLocked;
    }
    return false;
  });

  if (!showJob && !fallbackUsed && prompts.length === 0) {
    return null;
  }

  const backendBadges: Array<{ label: string; value: string; isFallback: boolean }> = [];
  if (activeBackends.NoteTranscription) {
    backendBadges.push({
      label: '採譜',
      value: activeBackends.NoteTranscription,
      isFallback:
        Boolean(job?.stageResults.NoteTranscription?.fallbackUsed) ||
        fallbackReasons.some((reason) => reason.startsWith('NoteTranscription:')),
    });
  }
  if (activeBackends.StemSeparation) {
    backendBadges.push({
      label: '分離',
      value: activeBackends.StemSeparation,
      isFallback:
        Boolean(job?.stageResults.StemSeparation?.fallbackUsed) ||
        fallbackReasons.some((reason) => reason.startsWith('StemSeparation:')),
    });
  }
  if (activeBackends.RhythmAndStructure) {
    backendBadges.push({
      label: 'リズム',
      value: activeBackends.RhythmAndStructure,
      isFallback: false,
    });
  }

  return (
    <div className="space-y-2 border-b border-studio-line bg-studio-panel-2 px-3 py-2 text-xs">
      {showJob && job ? (
        <div>
          <div className="mb-1 flex items-center justify-between gap-2">
            <p>
              {jobStatusLabel(job.status)} · {job.message}
            </p>
            {job.status === 'Queued' || job.status === 'Running' ? (
              <button type="button" className="rounded border border-studio-line px-2 py-0.5" onClick={() => void cancelJob()}>
                キャンセル
              </button>
            ) : null}
          </div>
          <div className="h-1.5 overflow-hidden rounded bg-studio-bg">
            <div className="h-full bg-studio-accent" style={{ width: `${Math.round(job.progress * 100)}%` }} />
          </div>
          <div className="mt-2 flex flex-wrap gap-1">
            {ANALYSIS_STAGES.filter((stage) => stage !== 'Completed').map((stage) => {
              const state = stageState(job.currentStage, job.status, stage);
              const className = state === 'done' ? 'text-studio-ok' : state === 'active' ? 'text-studio-accent' : 'text-studio-muted';
              return (
                <span key={stage} className={className}>
                  {analysisStageLabel(stage)}
                </span>
              );
            })}
          </div>
          {job.error ? <p className="mt-1 text-studio-danger">{job.error}</p> : null}
          {job.warnings
            .filter((warning) => !fallbackReasons.includes(warning))
            .map((warning) => (
              <p key={warning} className="mt-1 text-studio-muted">
                {warning}
              </p>
            ))}
        </div>
      ) : null}
      {fallbackUsed ? (
        <div
          role="status"
          data-testid="fallback-warning-banner"
          className="rounded-md border border-studio-warn/50 bg-studio-warn/10 px-2.5 py-1.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span
                data-testid="fallback-badge"
                className="inline-flex items-center gap-1 rounded-full bg-studio-warn/20 px-2 py-0.5 font-medium text-studio-warn"
              >
                <AlertTriangle size={12} />
                DSPフォールバック使用中
              </span>
              {backendBadges.map((item) => (
                <span
                  key={item.label}
                  className={`rounded border px-1.5 py-0.5 ${
                    item.isFallback
                      ? 'border-studio-warn/40 text-studio-warn'
                      : 'border-studio-line text-studio-muted'
                  }`}
                >
                  {item.label}: {item.value}
                </span>
              ))}
            </div>
            <button
              type="button"
              className="text-studio-muted hover:text-studio-text"
              onClick={() => setDetailsCollapsed((prev) => !prev)}
            >
              {detailsCollapsed ? '詳細を表示' : '詳細を隠す'}
            </button>
          </div>
          {!detailsCollapsed && fallbackReasons.length > 0 ? (
            <ul className="mt-1.5 space-y-0.5 text-studio-muted">
              {fallbackReasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}
      {prompts.map((hypothesis) => (
        <div key={hypothesis.hypothesisId} className="flex flex-wrap items-center gap-1">
          <span className="text-studio-muted">{hypothesis.targetType === 'Tuning' ? 'チューニング' : hypothesis.targetType === 'Capo' ? 'カポ' : 'BPM'}</span>
          {hypothesis.candidates
            .slice()
            .sort((a, b) => b.confidence - a.confidence)
            .map((candidate) => (
              <button
                key={candidate.candidateId}
                type="button"
                className="rounded-full border border-studio-line px-2 py-0.5 hover:border-studio-accent"
                onClick={() => void applyCandidate(hypothesis.hypothesisId, candidate.candidateId)}
              >
                {candidate.label} {Math.round(candidate.confidence * 100)}%
              </button>
            ))}
        </div>
      ))}
    </div>
  );
}
