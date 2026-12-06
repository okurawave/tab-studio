import type { Project, ProjectSummary } from '../types/domain';

const INDEX_KEY = 'tabstudio.projectIndex.v1';

function projectKey(projectId: string): string {
  return `tabstudio.project.${projectId}`;
}

export function isProject(value: unknown): value is Project {
  if (!value || typeof value !== 'object') {
    return false;
  }
  const record = value as Partial<Project>;
  return (
    typeof record.projectId === 'string' &&
    typeof record.title === 'string' &&
    !!record.mediaAsset &&
    Array.isArray(record.stems) &&
    Array.isArray(record.tracks) &&
    !!record.timelineSync &&
    !!record.practiceState
  );
}

export function toSummary(project: Project): ProjectSummary {
  return {
    projectId: project.projectId,
    title: project.title,
    artist: project.artist,
    durationMs: project.mediaAsset.durationMs,
    sourceType: project.mediaAsset.sourceType,
    updatedAt: project.updatedAt,
    trackCount: project.tracks.length,
  };
}

export function readLocalIndex(): ProjectSummary[] {
  try {
    const raw = localStorage.getItem(INDEX_KEY);
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed.filter((item): item is ProjectSummary => {
      if (!item || typeof item !== 'object') {
        return false;
      }
      const summary = item as Partial<ProjectSummary>;
      return typeof summary.projectId === 'string' && typeof summary.title === 'string';
    });
  } catch {
    return [];
  }
}

export function readLocalProject(projectId: string): Project | null {
  try {
    const raw = localStorage.getItem(projectKey(projectId));
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw) as unknown;
    return isProject(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

export function writeLocalProject(project: Project): void {
  try {
    localStorage.setItem(projectKey(project.projectId), JSON.stringify(project));
    const index = readLocalIndex().filter((item) => item.projectId !== project.projectId);
    index.unshift(toSummary(project));
    localStorage.setItem(INDEX_KEY, JSON.stringify(index.slice(0, 40)));
  } catch {
    // Private mode or a full disk should not take down the editor.
  }
}

export function deleteLocalProject(projectId: string): void {
  try {
    localStorage.removeItem(projectKey(projectId));
    const index = readLocalIndex().filter((item) => item.projectId !== projectId);
    localStorage.setItem(INDEX_KEY, JSON.stringify(index));
  } catch {
    // Ignore storage failures.
  }
}
