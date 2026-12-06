import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { buildDemoProject } from '../store/demoProject';
import { useStudioStore } from '../store/useStudioStore';
import { ExportModal } from './ExportModal';

describe('ExportModal', () => {
  beforeEach(() => {
    useStudioStore.getState().reset();
    useStudioStore.getState().hydrate(buildDemoProject());
    useStudioStore.setState({ backendOnline: true, exportOpen: true, lastError: null });
    Object.defineProperty(URL, 'createObjectURL', {
      configurable: true,
      writable: true,
      value: () => 'blob:export',
    });
    Object.defineProperty(URL, 'revokeObjectURL', {
      configurable: true,
      writable: true,
      value: () => undefined,
    });
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined);
  });

  it('tells the user when an MP3 request was delivered as WAV', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(new Uint8Array([82, 73, 70, 70]), {
        status: 200,
        headers: {
          'Content-Type': 'audio/wav',
          'Content-Disposition': 'attachment; filename="demo.wav"',
          'X-Export-Fallback': 'wav',
          'X-Export-Format': 'wav',
        },
      }),
    );
    render(<ExportModal />);
    fireEvent.change(screen.getByLabelText('音声形式'), { target: { value: 'mp3' } });
    fireEvent.click(screen.getByRole('button', { name: '音声を書き出す' }));
    expect(await screen.findByTestId('export-notice')).toHaveTextContent(
      'MP3 をエンコードできなかったため、WAV に切り替えて書き出しました。',
    );
    const init = vi.mocked(fetch).mock.calls[0]?.[1];
    expect(JSON.parse(String(init?.body))).toMatchObject({ mode: 'backing_no_guitar', format: 'mp3' });
  });

  it('sends audible gains for the current mix, including mute and solo', async () => {
    useStudioStore.getState().applyBackingNoGuitar();
    const calls: { url: string; body?: string }[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      const body = typeof init?.body === 'string' ? init.body : undefined;
      calls.push({ url, body });
      if ((init?.method ?? 'GET') === 'PUT') {
        return new Response(body ?? '{}', { status: 200, headers: { 'Content-Type': 'application/json' } });
      }
      return new Response(new Uint8Array([82, 73, 70, 70]), {
        status: 200,
        headers: {
          'Content-Type': 'audio/wav',
          'Content-Disposition': 'attachment; filename="mix.wav"',
        },
      });
    });
    render(<ExportModal />);
    fireEvent.change(screen.getByLabelText('書き出し内容'), { target: { value: 'custom_mix' } });
    fireEvent.click(screen.getByRole('button', { name: '音声を書き出す' }));
    await vi.waitFor(() => expect(calls.some((call) => call.url.includes('/export/audio'))).toBe(true));
    const exported = calls.find((call) => call.url.includes('/export/audio'));
    const gains = JSON.parse(exported?.body ?? '{}').stemGains as Record<string, number>;
    expect(gains.stem_backing).toBeGreaterThan(0);
    expect(gains.stem_guitar).toBe(0);
    expect(gains.stem_full).toBe(0);
    expect(gains.stem_bass).toBe(0);
    expect(calls[0]?.url).not.toContain('/export/');

    useStudioStore.getState().setStemMix('stem_drums', { solo: true, muted: false, gain: 0.33 });
    for (const stem of useStudioStore.getState().project?.stems ?? []) {
      if (stem.stemId !== 'stem_drums') {
        useStudioStore.getState().setStemMix(stem.stemId, { solo: false, muted: false });
      }
    }
    calls.length = 0;
    fireEvent.click(screen.getByRole('button', { name: '音声を書き出す' }));
    await vi.waitFor(() => expect(calls.some((call) => call.url.includes('/export/audio'))).toBe(true));
    const soloGains = JSON.parse(calls.find((call) => call.url.includes('/export/audio'))?.body ?? '{}').stemGains as Record<
      string,
      number
    >;
    expect(soloGains.stem_drums).toBe(0.33);
    expect(soloGains.stem_backing).toBe(0);
    expect(soloGains.stem_guitar).toBe(0);
  });
});
