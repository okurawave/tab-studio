import type {
  AdjustBeatGridRequest,
  AdjustBeatGridResponse,
  AnalysisJob,
  CreateDemoRequest,
  DeleteProjectResponse,
  ExportAudioRequest,
  HealthResponse,
  ImportFileFields,
  ImportYouTubeRequest,
  PeaksResponse,
  Project,
  ProjectJobResponse,
  ProjectListResponse,
  RecomputeFingeringRequest,
  RecomputeFingeringResponse,
  SpectrogramResponse,
} from '../types/domain';

const API_BASE = '/api/v1';

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function errorMessage(payload: unknown, fallback: string): string {
  if (!payload || typeof payload !== 'object') {
    return fallback;
  }
  const record = payload as { detail?: unknown; message?: unknown };
  if (typeof record.message === 'string' && record.message.trim()) {
    return record.message;
  }
  if (typeof record.detail === 'string' && record.detail.trim()) {
    return record.detail;
  }
  if (Array.isArray(record.detail)) {
    const text = record.detail
      .map((item) => {
        if (typeof item === 'string') {
          return item;
        }
        if (item && typeof item === 'object' && 'msg' in item && typeof item.msg === 'string') {
          return item.msg;
        }
        return '';
      })
      .filter(Boolean)
      .join(' ');
    if (text) {
      return text;
    }
  }
  return fallback;
}

async function parseJson<T>(response: Response): Promise<T> {
  return (await response.json()) as T;
}

export async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (init?.body && typeof init.body === 'string' && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch (error) {
    const message = error instanceof Error ? error.message : 'ネットワークに接続できません';
    throw new ApiError(0, message);
  }
  if (!response.ok) {
    let payload: unknown = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    throw new ApiError(response.status, errorMessage(payload, response.statusText || `HTTP ${response.status}`));
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return parseJson<T>(response);
}

export type ExportFormatHeader = 'wav' | 'mp3';

export interface DownloadResult {
  blob: Blob;
  filename: string;
  contentType: string;
  exportFormat: ExportFormatHeader | null;
  exportFallback: ExportFormatHeader | null;
}

function filenameFromDisposition(disposition: string): string {
  const encoded = /filename\*=UTF-8''([^;]+)/i.exec(disposition);
  if (encoded?.[1]) {
    try {
      return decodeURIComponent(encoded[1].trim().replace(/^"|"$/g, ''));
    } catch {
      return encoded[1].trim();
    }
  }
  const quoted = /filename="([^"]+)"/i.exec(disposition);
  if (quoted?.[1]) {
    return quoted[1];
  }
  const plain = /filename=([^;]+)/i.exec(disposition);
  return plain?.[1]?.trim() || 'download';
}

function readExportFormat(value: string | null): ExportFormatHeader | null {
  if (value === 'wav' || value === 'mp3') {
    return value;
  }
  return null;
}

export async function requestBlob(path: string, init?: RequestInit): Promise<DownloadResult> {
  const headers = new Headers(init?.headers);
  if (init?.body && typeof init.body === 'string' && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch (error) {
    const message = error instanceof Error ? error.message : 'ネットワークに接続できません';
    throw new ApiError(0, message);
  }
  if (!response.ok) {
    let payload: unknown = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    throw new ApiError(response.status, errorMessage(payload, response.statusText || `HTTP ${response.status}`));
  }
  const blob = await response.blob();
  const filename = filenameFromDisposition(response.headers.get('content-disposition') ?? '');
  return {
    blob,
    filename,
    contentType: response.headers.get('content-type') ?? blob.type,
    exportFormat: readExportFormat(response.headers.get('x-export-format')),
    exportFallback: readExportFormat(response.headers.get('x-export-fallback')),
  };
}

export function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/health', { signal });
}

export function listProjects(): Promise<ProjectListResponse> {
  return requestJson<ProjectListResponse>('/projects');
}

export function getProject(projectId: string): Promise<Project> {
  return requestJson<Project>(`/projects/${projectId}`);
}

export function saveProject(project: Project): Promise<Project> {
  return requestJson<Project>(`/projects/${project.projectId}`, {
    method: 'PUT',
    body: JSON.stringify(project),
  });
}

export function deleteProject(projectId: string): Promise<DeleteProjectResponse> {
  return requestJson<DeleteProjectResponse>(`/projects/${projectId}`, { method: 'DELETE' });
}

export function importProjectFile(file: File, fields: ImportFileFields): Promise<ProjectJobResponse> {
  const body = new FormData();
  body.append('file', file);
  if (fields.title) {
    body.append('title', fields.title);
  }
  if (fields.artist) {
    body.append('artist', fields.artist);
  }
  if (fields.instrumentKind) {
    body.append('instrumentKind', fields.instrumentKind);
  }
  if (fields.stringCount !== undefined) {
    body.append('stringCount', String(fields.stringCount));
  }
  if (fields.transcriptionBackend) {
    body.append('transcriptionBackend', fields.transcriptionBackend);
  }
  if (fields.separationBackend) {
    body.append('separationBackend', fields.separationBackend);
  }
  return requestJson<ProjectJobResponse>('/projects/import/file', { method: 'POST', body });
}

export function importYouTube(body: ImportYouTubeRequest): Promise<ProjectJobResponse> {
  return requestJson<ProjectJobResponse>('/projects/import/youtube', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export function createDemoProject(body: CreateDemoRequest = {}): Promise<ProjectJobResponse> {
  return requestJson<ProjectJobResponse>('/projects/demo', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export function getJob(projectId: string, jobId: string): Promise<AnalysisJob> {
  return requestJson<AnalysisJob>(`/projects/${projectId}/jobs/${jobId}`);
}

export function cancelJob(projectId: string, jobId: string): Promise<AnalysisJob> {
  return requestJson<AnalysisJob>(`/projects/${projectId}/jobs/${jobId}/cancel`, { method: 'POST' });
}

export function recomputeFingering(
  projectId: string,
  trackId: string,
  body: RecomputeFingeringRequest,
): Promise<RecomputeFingeringResponse> {
  return requestJson<RecomputeFingeringResponse>(`/projects/${projectId}/tracks/${trackId}/recompute-fingering`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export function adjustBeatGrid(projectId: string, body: AdjustBeatGridRequest): Promise<AdjustBeatGridResponse> {
  return requestJson<AdjustBeatGridResponse>(`/projects/${projectId}/timeline/adjust-beat-grid`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export function fetchPeaks(projectId: string, stemId: string, buckets = 1200): Promise<PeaksResponse> {
  return requestJson<PeaksResponse>(`/projects/${projectId}/stems/${stemId}/peaks?buckets=${buckets}`);
}

export function fetchSpectrogram(
  projectId: string,
  stemId: string,
  frames = 480,
  bins = 96,
): Promise<SpectrogramResponse> {
  return requestJson<SpectrogramResponse>(
    `/projects/${projectId}/stems/${stemId}/spectrogram?frames=${frames}&bins=${bins}`,
  );
}

export function stemAudioUrl(projectId: string, stemId: string): string {
  return `${API_BASE}/projects/${projectId}/stems/${stemId}/audio`;
}

export function originalMediaUrl(projectId: string): string {
  return `${API_BASE}/projects/${projectId}/media/original`;
}

export function exportGp5(projectId: string): Promise<DownloadResult> {
  return requestBlob(`/projects/${projectId}/export/gp5`, { method: 'POST' });
}

export function exportMidi(projectId: string): Promise<DownloadResult> {
  return requestBlob(`/projects/${projectId}/export/midi`, { method: 'POST' });
}

export function exportAudio(projectId: string, body: ExportAudioRequest): Promise<DownloadResult> {
  return requestBlob(`/projects/${projectId}/export/audio`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export function exportProjectJson(projectId: string): Promise<DownloadResult> {
  return requestBlob(`/projects/${projectId}/export/project`);
}

export interface JobSubscription {
  close: () => void;
}

export function subscribeJobEvents(
  projectId: string,
  jobId: string,
  onProgress: (job: AnalysisJob) => void,
  onError?: (message: string) => void,
): JobSubscription {
  if (typeof EventSource === 'undefined') {
    onError?.('この環境では進捗ストリームを購読できません');
    return { close: () => undefined };
  }
  const source = new EventSource(`${API_BASE}/projects/${projectId}/jobs/${jobId}/events`);
  let finished = false;
  const handleProgress = (event: Event) => {
    const message = event as MessageEvent<string>;
    try {
      const job = JSON.parse(message.data) as AnalysisJob;
      onProgress(job);
      if (job.status === 'Completed' || job.status === 'Failed' || job.status === 'Cancelled') {
        finished = true;
        source.close();
      }
    } catch {
      onError?.('進捗データの解釈に失敗しました');
    }
  };
  source.addEventListener('progress', handleProgress);
  source.onerror = () => {
    if (finished || source.readyState === EventSource.CLOSED) {
      source.close();
      return;
    }
    onError?.('進捗ストリームが切断されました');
    source.close();
  };
  return {
    close: () => source.close(),
  };
}
