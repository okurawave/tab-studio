import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type WheelEvent } from 'react';
import { useStudioStore, type TimelineView } from '../store/useStudioStore';
import { sectionKindLabel } from '../utils/labels';
import { clamp, formatClock, midiToFrequency } from '../utils/music';

export function TimelineWavePane() {
  const project = useStudioStore((state) => state.project);
  const playheadMs = useStudioStore((state) => state.playheadMs);
  const view = useStudioStore((state) => state.timelineView);
  const setTimelineView = useStudioStore((state) => state.setTimelineView);
  const visibleStemId = useStudioStore((state) => state.visibleStemId);
  const setVisibleStem = useStudioStore((state) => state.setVisibleStem);
  const peaksByStem = useStudioStore((state) => state.peaksByStem);
  const spectrogramByStem = useStudioStore((state) => state.spectrogramByStem);
  const selectedEventId = useStudioStore((state) => state.selectedEventId);
  const requestSeek = useStudioStore((state) => state.requestSeek);
  const setLoopRange = useStudioStore((state) => state.setLoopRange);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [windowStart, setWindowStart] = useState(0);
  const [windowEnd, setWindowEnd] = useState(project?.mediaAsset.durationMs ?? 1000);
  const dragRef = useRef<{ startMs: number; pointer: number; moved: boolean } | null>(null);

  useEffect(() => {
    if (project) {
      setWindowStart(0);
      setWindowEnd(project.mediaAsset.durationMs);
    }
  }, [project?.projectId, project?.mediaAsset.durationMs]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !project) {
      return;
    }
    const context = canvas.getContext('2d');
    if (!context) {
      return;
    }
    const width = Math.max(1, Math.floor(canvas.clientWidth || 640));
    const height = Math.max(1, Math.floor(canvas.clientHeight || 120));
    canvas.width = width;
    canvas.height = height;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, width, height);
    const stem = project.stems.find((item) => item.stemId === visibleStemId) ?? project.stems[0];
    const duration = Math.max(1, project.mediaAsset.durationMs);
    const span = Math.max(1, windowEnd - windowStart);
    if (view !== 'waveform' && stem) {
      drawSpectrogram(context, width, height, spectrogramByStem[stem.stemId], windowStart, span, duration);
      drawPitchGuides(context, width, height, spectrogramByStem[stem.stemId], project, selectedEventId);
    }
    if (view !== 'spectrogram' && stem) {
      drawWaveform(context, width, height, peaksByStem[stem.stemId]?.peaks ?? [], windowStart, span, duration, view === 'both' ? 0.85 : 1);
    }
    drawBeatGrid(context, width, height, project.timelineSync.beatMarkers, windowStart, span);
  }, [project, view, visibleStemId, peaksByStem, spectrogramByStem, windowStart, windowEnd, selectedEventId]);

  if (!project) {
    return null;
  }
  const span = Math.max(1, windowEnd - windowStart);
  const practice = project.practiceState;
  const percent = (ms: number): number => ((ms - windowStart) / span) * 100;

  const timeAt = (clientX: number, element: HTMLDivElement): number => {
    const rect = element.getBoundingClientRect();
    const ratio = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    return windowStart + ratio * span;
  };

  const onWheel = (event: WheelEvent<HTMLDivElement>): void => {
    event.preventDefault();
    const rect = event.currentTarget.getBoundingClientRect();
    const ratio = clamp((event.clientX - rect.left) / Math.max(1, rect.width), 0, 1);
    const nextSpan = clamp(span * (event.deltaY > 0 ? 1.18 : 0.84), 800, project.mediaAsset.durationMs);
    const focus = windowStart + span * ratio;
    let start = focus - nextSpan * ratio;
    let end = start + nextSpan;
    if (start < 0) {
      end -= start;
      start = 0;
    }
    if (end > project.mediaAsset.durationMs) {
      start -= end - project.mediaAsset.durationMs;
      end = project.mediaAsset.durationMs;
    }
    setWindowStart(Math.max(0, start));
    setWindowEnd(end);
  };

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>): void => {
    dragRef.current = { startMs: timeAt(event.clientX, event.currentTarget), pointer: event.clientX, moved: false };
    event.currentTarget.setPointerCapture(event.pointerId);
  };
  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>): void => {
    const drag = dragRef.current;
    if (!drag) {
      return;
    }
    if (Math.abs(event.clientX - drag.pointer) > 4) {
      drag.moved = true;
    }
  };
  const onPointerUp = (event: ReactPointerEvent<HTMLDivElement>): void => {
    const drag = dragRef.current;
    dragRef.current = null;
    if (!drag) {
      return;
    }
    const end = timeAt(event.clientX, event.currentTarget);
    if (drag.moved) {
      setLoopRange(drag.startMs, end);
    } else {
      requestSeek(end);
    }
  };

  return (
    <section className="flex min-h-0 flex-col border-b border-studio-line bg-studio-bg">
      <div className="flex flex-wrap items-center gap-1 px-2 py-1 text-xs">
        {(['waveform', 'spectrogram', 'both'] as const).map((mode) => (
          <button key={mode} type="button" aria-pressed={view === mode} className={`rounded px-2 py-0.5 ${view === mode ? 'bg-studio-accent text-studio-bg' : 'bg-studio-panel'}`} onClick={() => setTimelineView(mode)}>
            {viewLabel(mode)}
          </button>
        ))}
        <span className="mx-1 text-studio-muted">表示</span>
        {project.stems.map((stem) => (
          <button key={stem.stemId} type="button" aria-pressed={stem.stemId === visibleStemId} className={`rounded px-2 py-0.5 ${stem.stemId === visibleStemId ? 'bg-studio-accent-2 text-studio-bg' : 'bg-studio-panel'}`} onClick={() => setVisibleStem(stem.stemId)}>
            {stem.label}
          </button>
        ))}
        <span className="ml-auto text-studio-muted">ホイールでズーム · ドラッグで A-B</span>
      </div>
      <div className="relative h-6 overflow-hidden">
        {project.timelineSync.sections.map((section) => (
          <div key={section.sectionId} className="absolute top-0 h-full" style={{ left: `${percent(section.startMs)}%`, width: `${Math.max(2, percent(section.endMs) - percent(section.startMs))}%` }}>
            <button type="button" className="h-full w-full truncate bg-studio-accent/15 px-1 text-left text-[11px]" onClick={() => requestSeek(section.startMs)}>
              {section.label || sectionKindLabel(section.kind)}
            </button>
            <button type="button" aria-label={`${section.label}をループ`} className="absolute top-0 right-0 h-full px-1 text-[10px] text-studio-accent" onClick={() => setLoopRange(section.startMs, section.endMs)}>
              A-B
            </button>
          </div>
        ))}
      </div>
      <div className="relative h-5 overflow-hidden text-[11px]">
        {project.timelineSync.chords.map((chord) => (
          <button key={chord.chordId} type="button" className="absolute top-0 h-full truncate text-left text-studio-muted" style={{ left: `${percent(chord.startMs)}%`, width: `${Math.max(3, percent(chord.endMs) - percent(chord.startMs))}%` }} onClick={() => requestSeek(chord.startMs)}>
            {chord.symbol}
          </button>
        ))}
      </div>
      <div className="relative min-h-24 flex-1" onWheel={onWheel} onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp}>
        <canvas ref={canvasRef} className="h-full w-full" />
        {practice.loopEnabled ? (
          <div
            className="pointer-events-none absolute top-0 h-full bg-studio-accent/20"
            style={{ left: `${percent(practice.loopStartMs)}%`, width: `${Math.max(0, percent(practice.loopEndMs) - percent(practice.loopStartMs))}%` }}
          />
        ) : null}
        <div className="pointer-events-none absolute top-0 h-full w-px bg-white" style={{ left: `${percent(playheadMs)}%` }} />
      </div>
      <div className="flex justify-between px-2 py-0.5 text-[10px] text-studio-muted">
        <span>{formatClock(windowStart)}</span>
        <span>{formatClock(windowEnd)}</span>
      </div>
    </section>
  );
}

function viewLabel(view: TimelineView): string {
  switch (view) {
    case 'waveform':
      return '波形';
    case 'spectrogram':
      return 'スペクトログラム';
    case 'both':
      return '重ね表示';
    default: {
      const _exhaustive: never = view;
      return _exhaustive;
    }
  }
}

function drawWaveform(
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
  peaks: number[],
  windowStart: number,
  span: number,
  duration: number,
  alpha: number,
): void {
  if (peaks.length === 0) {
    return;
  }
  context.save();
  context.globalAlpha = alpha;
  context.strokeStyle = '#e0a15a';
  context.beginPath();
  const mid = height / 2;
  for (let x = 0; x < width; x += 1) {
    const time = windowStart + (x / width) * span;
    const index = Math.max(0, Math.min(peaks.length - 1, Math.floor((time / duration) * peaks.length)));
    const peak = peaks[index] ?? 0;
    const amp = peak * (height * 0.46);
    context.moveTo(x, mid - amp);
    context.lineTo(x, mid + amp);
  }
  context.stroke();
  context.restore();
}

function drawSpectrogram(
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
  data: { frames: number; bins: number; magnitudes: number[][] } | undefined,
  windowStart: number,
  span: number,
  duration: number,
): void {
  if (!data) {
    return;
  }
  const image = context.createImageData(width, height);
  for (let x = 0; x < width; x += 1) {
    const time = windowStart + (x / width) * span;
    const frame = Math.max(0, Math.min(data.frames - 1, Math.floor((time / duration) * data.frames)));
    const column = data.magnitudes[frame] ?? [];
    for (let y = 0; y < height; y += 1) {
      const bin = Math.max(0, Math.min(data.bins - 1, data.bins - 1 - Math.floor((y / height) * data.bins)));
      const magnitude = column[bin] ?? 0;
      const offset = (y * width + x) * 4;
      image.data[offset] = Math.round(40 + magnitude * 200);
      image.data[offset + 1] = Math.round(50 + magnitude * 90);
      image.data[offset + 2] = Math.round(70 + magnitude * 40);
      image.data[offset + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
}

function drawPitchGuides(
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
  data: { minFreqHz: number; maxFreqHz: number } | undefined,
  project: NonNullable<ReturnType<typeof useStudioStore.getState>['project']>,
  selectedEventId: string | null,
): void {
  const min = data?.minFreqHz ?? 55;
  const max = data?.maxFreqHz ?? 2400;
  const yFor = (frequency: number): number => {
    const ratio = (Math.log(frequency) - Math.log(min)) / (Math.log(max) - Math.log(min));
    return height - ratio * height;
  };
  context.save();
  context.strokeStyle = 'rgba(255,255,255,0.18)';
  context.fillStyle = 'rgba(232,238,246,0.7)';
  context.font = '10px sans-serif';
  for (let midi = 36; midi <= 84; midi += 12) {
    const y = yFor(midiToFrequency(midi));
    context.beginPath();
    context.moveTo(0, y);
    context.lineTo(width, y);
    context.stroke();
    context.fillText(['C2', 'C3', 'C4', 'C5', 'C6'][Math.round((midi - 36) / 12)] ?? 'C', 4, y - 2);
  }
  const event = project.tracks.flatMap((track) => track.events).find((item) => item.eventId === selectedEventId);
  if (event?.pitchMidi !== null && event?.pitchMidi !== undefined) {
    const y = yFor(midiToFrequency(event.pitchMidi + project.practiceState.transposeSemitones));
    context.strokeStyle = '#79b8ff';
    context.beginPath();
    context.moveTo(0, y);
    context.lineTo(width, y);
    context.stroke();
  }
  context.restore();
}

function drawBeatGrid(
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
  markers: { realTimeMs: number; beatIndex: number }[],
  windowStart: number,
  span: number,
): void {
  context.save();
  for (const marker of markers) {
    if (marker.realTimeMs < windowStart || marker.realTimeMs > windowStart + span) {
      continue;
    }
    const x = ((marker.realTimeMs - windowStart) / span) * width;
    const downbeat = marker.beatIndex % 4 === 0;
    context.strokeStyle = downbeat ? 'rgba(255,255,255,0.28)' : 'rgba(255,255,255,0.1)';
    context.beginPath();
    context.moveTo(x, 0);
    context.lineTo(x, height);
    context.stroke();
  }
  context.restore();
}
