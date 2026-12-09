import { PPQ, type BeatAnchor, type GuitarScore, type ScoreBeat, type ScoreMeasure } from '../types/api';

function fallbackTickToMs(tick: number, bpm: number, ppq: number): number {
  const safeBpm = bpm > 0 ? bpm : 120;
  const safePpq = ppq > 0 ? ppq : PPQ;
  return (tick / safePpq) * (60000 / safeBpm);
}

function fallbackMsToTick(timeMs: number, bpm: number, ppq: number): number {
  const safeBpm = bpm > 0 ? bpm : 120;
  const safePpq = ppq > 0 ? ppq : PPQ;
  return (timeMs / (60000 / safeBpm)) * safePpq;
}

function sortedAnchors(anchors: BeatAnchor[]): BeatAnchor[] {
  if (anchors.length <= 1) return anchors;
  let isSorted = true;
  for (let i = 1; i < anchors.length; i += 1) {
    if (anchors[i].tick < anchors[i - 1].tick) {
      isSorted = false;
      break;
    }
  }
  if (isSorted) return anchors;
  return [...anchors].sort((a, b) => a.tick - b.tick);
}

/**
 * Piecewise-linear interpolation from score tick to real audio milliseconds.
 */
export function tickToMs(
  tick: number,
  anchors: BeatAnchor[],
  bpm = 120,
  ppq = PPQ
): number {
  const clampedTick = Math.max(0, tick);
  const list = sortedAnchors(anchors);
  if (list.length === 0) {
    return fallbackTickToMs(clampedTick, bpm, ppq);
  }
  if (list.length === 1) {
    const a = list[0];
    return Math.max(0, a.time_ms + fallbackTickToMs(clampedTick - a.tick, bpm, ppq));
  }

  // Before first anchor: extrapolate using first segment slope (or BPM if degenerate)
  if (clampedTick <= list[0].tick) {
    const a = list[0];
    const b = list[1];
    const dt = b.tick - a.tick;
    const msPerTick = dt > 0 ? (b.time_ms - a.time_ms) / dt : 60000 / ((bpm || 120) * (ppq || PPQ));
    return Math.max(0, a.time_ms + (clampedTick - a.tick) * msPerTick);
  }

  // After last anchor: extrapolate using last segment slope
  const lastIdx = list.length - 1;
  if (clampedTick >= list[lastIdx].tick) {
    const a = list[lastIdx - 1];
    const b = list[lastIdx];
    const dt = b.tick - a.tick;
    const msPerTick = dt > 0 ? (b.time_ms - a.time_ms) / dt : 60000 / ((bpm || 120) * (ppq || PPQ));
    return Math.max(0, b.time_ms + (clampedTick - b.tick) * msPerTick);
  }

  // Binary search for bracketing segment
  let lo = 0;
  let hi = lastIdx;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (list[mid].tick <= clampedTick) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const a = list[lo];
  const b = list[hi];
  const span = b.tick - a.tick;
  if (span <= 0) return a.time_ms;
  const ratio = (clampedTick - a.tick) / span;
  return a.time_ms + ratio * (b.time_ms - a.time_ms);
}

/**
 * Piecewise-linear interpolation from real audio milliseconds to score tick.
 */
export function msToTick(
  timeMs: number,
  anchors: BeatAnchor[],
  bpm = 120,
  ppq = PPQ
): number {
  const clampedMs = Math.max(0, timeMs);
  const list = sortedAnchors(anchors);
  if (list.length === 0) {
    return fallbackMsToTick(clampedMs, bpm, ppq);
  }
  if (list.length === 1) {
    const a = list[0];
    return Math.max(0, a.tick + fallbackMsToTick(clampedMs - a.time_ms, bpm, ppq));
  }

  if (clampedMs <= list[0].time_ms) {
    const a = list[0];
    const b = list[1];
    const dms = b.time_ms - a.time_ms;
    const tickPerMs = dms > 0 ? (b.tick - a.tick) / dms : ((bpm || 120) * (ppq || PPQ)) / 60000;
    return Math.max(0, a.tick + (clampedMs - a.time_ms) * tickPerMs);
  }

  const lastIdx = list.length - 1;
  if (clampedMs >= list[lastIdx].time_ms) {
    const a = list[lastIdx - 1];
    const b = list[lastIdx];
    const dms = b.time_ms - a.time_ms;
    const tickPerMs = dms > 0 ? (b.tick - a.tick) / dms : ((bpm || 120) * (ppq || PPQ)) / 60000;
    return Math.max(0, b.tick + (clampedMs - b.time_ms) * tickPerMs);
  }

  let lo = 0;
  let hi = lastIdx;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (list[mid].time_ms <= clampedMs) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const a = list[lo];
  const b = list[hi];
  const span = b.time_ms - a.time_ms;
  if (span <= 0) return a.tick;
  const ratio = (clampedMs - a.time_ms) / span;
  return a.tick + ratio * (b.tick - a.tick);
}

export function getMeasureDurationTicks(measure: ScoreMeasure, ppq = PPQ): number {
  const denom = measure.denominator > 0 ? measure.denominator : 4;
  const numer = measure.numerator > 0 ? measure.numerator : 4;
  return Math.round(numer * (ppq * (4 / denom)));
}

export function getMeasureTimeRangeMs(
  score: GuitarScore,
  measureIndex: number
): { startMs: number; endMs: number } {
  const measure = score.measures.find((m) => m.index === measureIndex) ?? score.measures[measureIndex];
  if (!measure) {
    return { startMs: 0, endMs: 0 };
  }
  const startTick = measure.start_tick;
  const nextMeasure = score.measures.find((m) => m.index === measure.index + 1);
  const endTick = nextMeasure
    ? nextMeasure.start_tick
    : startTick + getMeasureDurationTicks(measure, score.ppq);

  return {
    startMs: tickToMs(startTick, score.beat_anchors, score.bpm, score.ppq),
    endMs: tickToMs(endTick, score.beat_anchors, score.bpm, score.ppq),
  };
}

export function getScoreTotalDurationMs(score: GuitarScore): number {
  if (score.measures.length === 0) {
    if (score.beat_anchors.length > 0) {
      return score.beat_anchors[score.beat_anchors.length - 1].time_ms;
    }
    return 0;
  }
  const last = score.measures[score.measures.length - 1];
  const endTick = last.start_tick + getMeasureDurationTicks(last, score.ppq);
  return tickToMs(endTick, score.beat_anchors, score.bpm, score.ppq);
}

export interface PlaybackLocation {
  measureIndex: number;
  beatIndex: number;
  beatId: string | null;
  tick: number;
  progressInMeasure: number;
}

export function findPlaybackLocation(score: GuitarScore, timeMs: number): PlaybackLocation {
  if (score.measures.length === 0) {
    return { measureIndex: 0, beatIndex: 0, beatId: null, tick: 0, progressInMeasure: 0 };
  }
  const tick = msToTick(timeMs, score.beat_anchors, score.bpm, score.ppq);

  let measure = score.measures[0];
  for (let i = 0; i < score.measures.length; i += 1) {
    const m = score.measures[i];
    if (m.start_tick <= tick) {
      measure = m;
    } else {
      break;
    }
  }

  const measureDur = Math.max(1, getMeasureDurationTicks(measure, score.ppq));
  const progressInMeasure = Math.max(0, Math.min(1, (tick - measure.start_tick) / measureDur));

  let beatIndex = 0;
  let activeBeat: ScoreBeat | undefined = measure.beats[0];
  for (let i = 0; i < measure.beats.length; i += 1) {
    const b = measure.beats[i];
    if (b.start_tick <= tick) {
      beatIndex = i;
      activeBeat = b;
    } else {
      break;
    }
  }

  return {
    measureIndex: measure.index,
    beatIndex,
    beatId: activeBeat?.beat_id ?? null,
    tick,
    progressInMeasure,
  };
}

export function formatTimeMs(ms: number): string {
  const safe = Math.max(0, Math.floor(ms / 1000));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}
