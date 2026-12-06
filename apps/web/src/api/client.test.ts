import { afterEach, describe, expect, it, vi } from 'vitest';
import { exportAudio, importProjectFile, subscribeJobEvents } from './client';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function wavResponse(headers: Record<string, string>): Response {
  return new Response(new Uint8Array([82, 73, 70, 70]), {
    status: 200,
    headers,
  });
}

describe('export audio headers', () => {
  it('reads the wav fallback headers and keeps the real content type', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      wavResponse({
        'Content-Type': 'audio/wav',
        'Content-Disposition': 'attachment; filename="demo.wav"; filename*=UTF-8\'\'demo.wav',
        'X-Export-Fallback': 'wav',
        'X-Export-Format': 'wav',
      }),
    );
    const result = await exportAudio('project-1', { mode: 'backing_no_guitar', format: 'mp3' });
    expect(result.filename).toBe('demo.wav');
    expect(result.contentType).toBe('audio/wav');
    expect(result.exportFormat).toBe('wav');
    expect(result.exportFallback).toBe('wav');
  });

  it('prefers the UTF-8 filename over the ASCII placeholder', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      wavResponse({
        'Content-Type': 'application/octet-stream',
        'Content-Disposition': "attachment; filename=\"___.gp5\"; filename*=UTF-8''%E3%83%87%E3%83%A2%E6%9B%B2.gp5",
      }),
    );
    const result = await exportAudio('project-1', { mode: 'stem', format: 'wav' });
    expect(result.filename).toBe('デモ曲.gp5');
  });

  it('reads a real mp3 without a fallback header', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(new Uint8Array([73, 68, 51]), {
        status: 200,
        headers: {
          'Content-Type': 'audio/mpeg',
          'Content-Disposition': 'attachment; filename="demo.mp3"',
          'X-Export-Format': 'mp3',
        },
      }),
    );
    const result = await exportAudio('project-1', { mode: 'custom_mix', format: 'mp3' });
    expect(result.filename).toBe('demo.mp3');
    expect(result.contentType).toBe('audio/mpeg');
    expect(result.exportFormat).toBe('mp3');
    expect(result.exportFallback).toBeNull();
  });
});

describe('job event stream', () => {
  const sources: FakeEventSource[] = [];

  class FakeEventSource {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSED = 2;
    readyState = FakeEventSource.OPEN;
    onerror: (() => void) | null = null;
    listeners = new Map<string, (event: Event) => void>();
    constructor(readonly url: string) {
      sources.push(this);
    }
    addEventListener(type: string, listener: (event: Event) => void): void {
      this.listeners.set(type, listener);
    }
    close(): void {
      this.readyState = FakeEventSource.CLOSED;
    }
  }

  afterEach(() => {
    sources.length = 0;
  });

  it('ignores the browser reconnect that follows a completed progress event', () => {
    vi.stubGlobal('EventSource', FakeEventSource);
    const errors: string[] = [];
    const statuses: string[] = [];
    subscribeJobEvents(
      'project-1',
      'job-1',
      (job) => statuses.push(job.status),
      (message) => errors.push(message),
    );
    const source = sources[0];
    expect(source?.url).toBe('/api/v1/projects/project-1/jobs/job-1/events');
    source?.listeners.get('progress')?.(
      new MessageEvent('progress', {
        data: JSON.stringify({ status: 'Completed' }),
      }),
    );
    if (source) {
      source.readyState = FakeEventSource.CONNECTING;
      source.onerror?.();
    }
    expect(statuses).toEqual(['Completed']);
    expect(errors).toEqual([]);
    expect(source?.readyState).toBe(FakeEventSource.CLOSED);
  });

  it('reports a disconnect when the stream drops before a terminal event', () => {
    vi.stubGlobal('EventSource', FakeEventSource);
    const errors: string[] = [];
    subscribeJobEvents('project-1', 'job-1', () => undefined, (message) => errors.push(message));
    const source = sources[0];
    if (!source) {
      throw new Error('event source was not created');
    }
    source.readyState = FakeEventSource.CONNECTING;
    source.onerror?.();
    expect(errors).toEqual(['進捗ストリームが切断されました']);
    expect(source.readyState).toBe(FakeEventSource.CLOSED);
  });
});

describe('backend selection upload fields', () => {
  it('appends transcriptionBackend and separationBackend to multipart form data', async () => {
    const captured: FormData[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_input, init) => {
      if (init?.body instanceof FormData) {
        captured.push(init.body);
      }
      return new Response(JSON.stringify({ project: {}, job: {} }), {
        status: 201,
        headers: { 'Content-Type': 'application/json' },
      });
    });
    const file = new File([new Uint8Array([1, 2, 3])], 'riff.wav', { type: 'audio/wav' });
    await importProjectFile(file, {
      title: 'Riff',
      transcriptionBackend: 'basic-pitch-onnx',
      separationBackend: 'dsp',
    });
    const body = captured[0];
    expect(body).toBeDefined();
    expect(body?.get('transcriptionBackend')).toBe('basic-pitch-onnx');
    expect(body?.get('separationBackend')).toBe('dsp');
  });
});
