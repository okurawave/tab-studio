import type {
  Project,
  TimelineSync,
  Track,
  TranscriptionHypothesis,
  UserConstraint,
} from '../types/domain';

export interface HistorySlice {
  tracks: Track[];
  constraints: UserConstraint[];
  hypotheses: TranscriptionHypothesis[];
  timelineSync: TimelineSync;
}

export function captureHistory(project: Project): HistorySlice {
  return {
    tracks: structuredClone(project.tracks),
    constraints: structuredClone(project.constraints),
    hypotheses: structuredClone(project.hypotheses),
    timelineSync: structuredClone(project.timelineSync),
  };
}

export function historyToSnapshot(slice: HistorySlice): Record<string, unknown> {
  return {
    tracks: slice.tracks,
    constraints: slice.constraints,
    hypotheses: slice.hypotheses,
    timelineSync: slice.timelineSync,
  };
}

export function applyHistory(project: Project, snapshot: Record<string, unknown>): Project {
  const tracks = Array.isArray(snapshot.tracks) ? (snapshot.tracks as Track[]) : project.tracks;
  const constraints = Array.isArray(snapshot.constraints) ? (snapshot.constraints as UserConstraint[]) : project.constraints;
  const hypotheses = Array.isArray(snapshot.hypotheses)
    ? (snapshot.hypotheses as TranscriptionHypothesis[])
    : project.hypotheses;
  const timelineSync =
    snapshot.timelineSync && typeof snapshot.timelineSync === 'object'
      ? (snapshot.timelineSync as TimelineSync)
      : project.timelineSync;
  return {
    ...project,
    tracks,
    constraints,
    hypotheses,
    timelineSync,
    updatedAt: new Date().toISOString(),
  };
}
