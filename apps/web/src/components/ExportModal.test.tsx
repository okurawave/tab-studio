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
});
