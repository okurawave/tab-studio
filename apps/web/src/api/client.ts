import type {
  CreateProjectResponse,
  ExportFormat,
  GuitarStyleHint,
  HealthResponse,
  JobProgress,
  MediaAssetKind,
  ModelsResponse,
  Project,
  ProjectSummary,
  SaveToCorpusResponse,
  ScorePatchPayload,
} from '../types/api';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail || `API error (${status})`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      if (typeof data?.detail === 'string') {
        detail = data.detail;
      } else if (data?.detail) {
        detail = JSON.stringify(data.detail);
      } else if (typeof data?.message === 'string') {
        detail = data.message;
      }
    } catch {
      const text = await res.text().catch(() => '');
      if (text) detail = text;
    }
    throw new ApiError(res.status, detail);
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/api/health');
  },

  getModels(): Promise<ModelsResponse> {
    return requestJson<ModelsResponse>('/api/models');
  },

  async listProjects(): Promise<ProjectSummary[]> {
    const res = await requestJson<{ projects: ProjectSummary[] }>('/api/projects');
    return res.projects ?? [];
  },

  createFromUrl(payload: {
    url: string;
    style_hint: GuitarStyleHint;
    transcriber?: string | null;
  }): Promise<CreateProjectResponse> {
    return requestJson<CreateProjectResponse>('/api/projects/from-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        url: payload.url.trim(),
        style_hint: payload.style_hint,
        transcriber: payload.transcriber || null,
      }),
    });
  },

  createFromFile(payload: {
    file: File;
    style_hint: GuitarStyleHint;
    transcriber?: string | null;
  }): Promise<CreateProjectResponse> {
    const formData = new FormData();
    formData.append('file', payload.file);
    formData.append('style_hint', payload.style_hint);
    if (payload.transcriber) {
      formData.append('transcriber', payload.transcriber);
    }
    return requestJson<CreateProjectResponse>('/api/projects/from-file', {
      method: 'POST',
      body: formData,
    });
  },

  createDemo(style_hint: 'electric_band' | 'solo_guitar'): Promise<CreateProjectResponse> {
    return requestJson<CreateProjectResponse>('/api/projects/demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ style_hint }),
    });
  },

  getProject(projectId: string): Promise<Project> {
    return requestJson<Project>(`/api/projects/${encodeURIComponent(projectId)}`);
  },

  getJob(projectId: string): Promise<JobProgress> {
    return requestJson<JobProgress>(`/api/projects/${encodeURIComponent(projectId)}/job`);
  },

  patchScore(projectId: string, payload: ScorePatchPayload): Promise<Project> {
    return requestJson<Project>(`/api/projects/${encodeURIComponent(projectId)}/score`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  reanalyze(
    projectId: string,
    payload: { style_hint?: GuitarStyleHint; transcriber?: string | null }
  ): Promise<CreateProjectResponse> {
    return requestJson<CreateProjectResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/reanalyze`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    );
  },

  deleteProject(projectId: string): Promise<void> {
    return requestJson<void>(`/api/projects/${encodeURIComponent(projectId)}`, {
      method: 'DELETE',
    });
  },

  saveToCorpus(projectId: string): Promise<SaveToCorpusResponse> {
    return requestJson<SaveToCorpusResponse>(
      `/api/projects/${encodeURIComponent(projectId)}/save-to-corpus`,
      {
        method: 'POST',
      }
    );
  },

  getMediaUrl(projectId: string, asset: MediaAssetKind): string {
    return `/api/projects/${encodeURIComponent(projectId)}/media/${asset}`;
  },

  getExportUrl(projectId: string, fmt: ExportFormat): string {
    return `/api/projects/${encodeURIComponent(projectId)}/export/${fmt}`;
  },

  subscribeToJobEvents(
    projectId: string,
    callbacks: {
      onProgress: (progress: JobProgress) => void;
      onError?: (err: Event) => void;
    }
  ): () => void {
    const url = `/api/projects/${encodeURIComponent(projectId)}/events`;
    const source = new EventSource(url);

    const handleProgress = (event: MessageEvent) => {
      try {
        const parsed = JSON.parse(event.data) as JobProgress;
        callbacks.onProgress(parsed);
        if (parsed.stage === 'completed' || parsed.stage === 'failed') {
          source.close();
        }
      } catch {
        // ignore malformed frames
      }
    };

    source.addEventListener('progress', handleProgress as EventListener);
    source.onmessage = handleProgress;
    source.onerror = (ev) => {
      callbacks.onError?.(ev);
    };

    return () => {
      source.removeEventListener('progress', handleProgress as EventListener);
      source.close();
    };
  },
};
