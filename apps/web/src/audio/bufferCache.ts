const buffers = new Map<string, AudioBuffer>();
const mediaUrls = new Map<string, string>();

export function rememberStemBuffer(stemId: string, buffer: AudioBuffer): void {
  buffers.set(stemId, buffer);
}

export function recallStemBuffer(stemId: string): AudioBuffer | null {
  return buffers.get(stemId) ?? null;
}

export function forgetStemBuffers(): void {
  buffers.clear();
}

export function rememberMediaUrl(projectId: string, url: string): void {
  const previous = mediaUrls.get(projectId);
  if (previous && previous !== url && previous.startsWith('blob:')) {
    URL.revokeObjectURL(previous);
  }
  mediaUrls.set(projectId, url);
}

export function recallMediaUrl(projectId: string): string | null {
  return mediaUrls.get(projectId) ?? null;
}
