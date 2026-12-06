import type { AdjustBeatGridRequest, BeatMarker, Project, TempoPoint, TimelineSync, Track } from '../types/domain';
import { clamp, measureBeatAtMs, msToTick } from '../utils/music';

function scaledTempoMap(sync: TimelineSync, multiplier: number, offsetMs: number): TempoPoint[] {
  const source = sync.tempoMap.length > 0 ? sync.tempoMap : [{ realTimeMs: 0, musicalTick: 0, bpm: 120 }];
  const shifted = source.map((point) => ({
    realTimeMs: Math.max(0, point.realTimeMs + offsetMs),
    bpm: clamp(point.bpm * multiplier, 30, 320),
  }));
  const tempoMap: TempoPoint[] = [];
  shifted.forEach((point, index) => {
    if (index === 0) {
      tempoMap.push({ realTimeMs: point.realTimeMs, musicalTick: 0, bpm: point.bpm });
      return;
    }
    const previous = tempoMap[index - 1];
    if (!previous) {
      return;
    }
    const elapsed = Math.max(0, point.realTimeMs - previous.realTimeMs);
    const ticks = (elapsed * previous.bpm * sync.ppq) / 60000;
    tempoMap.push({
      realTimeMs: point.realTimeMs,
      musicalTick: previous.musicalTick + ticks,
      bpm: point.bpm,
    });
  });
  return tempoMap;
}

function rebuildBeatMarkers(sync: TimelineSync, previous: readonly BeatMarker[], durationMs: number): BeatMarker[] {
  const bpm = sync.tempoMap[0]?.bpm ?? 120;
  const beatMs = 60000 / bpm;
  const origin = sync.tempoMap[0]?.realTimeMs ?? 0;
  const locked = previous.filter((marker) => marker.isUserLocked);
  const markers: BeatMarker[] = [];
  const end = Math.max(durationMs, origin);
  for (let time = origin, index = 0; time <= end + beatMs * 0.25 && index < 4096; time += beatMs, index += 1) {
    const lockedHit = locked.find((marker) => Math.abs(marker.realTimeMs - time) <= beatMs * 0.25);
    if (lockedHit) {
      markers.push({ ...lockedHit, beatIndex: index });
    } else {
      markers.push({ realTimeMs: time, beatIndex: index, isUserLocked: false });
    }
  }
  for (const marker of locked) {
    if (!markers.some((existing) => Math.abs(existing.realTimeMs - marker.realTimeMs) < 8)) {
      markers.push(marker);
    }
  }
  markers.sort((a, b) => a.realTimeMs - b.realTimeMs);
  return markers;
}

export function adjustTimeline(sync: TimelineSync, durationMs: number, request: AdjustBeatGridRequest): TimelineSync {
  const multiplier = request.tempoMultiplier && request.tempoMultiplier > 0 ? request.tempoMultiplier : 1;
  const offsetMs = request.firstBeatOffsetMs ?? 0;
  const tempoMap = scaledTempoMap(sync, multiplier, offsetMs);
  const timeSignatureMap = request.timeSignature
    ? [{ measureIndex: 0, numerator: request.timeSignature.numerator, denominator: request.timeSignature.denominator }]
    : sync.timeSignatureMap;
  const draft: TimelineSync = {
    ...sync,
    tempoMap,
    timeSignatureMap,
    beatMarkers: [],
  };
  const withBeats: TimelineSync = {
    ...draft,
    beatMarkers: rebuildBeatMarkers(draft, sync.beatMarkers, durationMs),
  };
  return {
    ...withBeats,
    sections: sync.sections.map((section) => {
      const startMeasure = measureBeatAtMs(section.startMs, withBeats).measure;
      const endMeasure = Math.max(
        startMeasure,
        measureBeatAtMs(Math.max(section.startMs, section.endMs - 1), withBeats).measure,
      );
      return { ...section, startMeasure, endMeasure };
    }),
    chords: sync.chords.map((chord) => ({
      ...chord,
      startTick: Math.max(0, msToTick(chord.startMs, withBeats)),
      endTick: Math.max(0, msToTick(chord.endMs, withBeats)),
    })),
  };
}

export function retickTracks(tracks: readonly Track[], sync: TimelineSync): Track[] {
  return tracks.map((track) => ({
    ...track,
    events: track.events.map((event) => {
      const rawOnset = msToTick(event.onsetMs, sync);
      const rawEnd = msToTick(event.onsetMs + event.durationMs, sync);
      return {
        ...event,
        onsetMs: event.onsetMs,
        durationMs: event.durationMs,
        onsetTick: Math.max(0, rawOnset),
        durationTick: Math.max(1, rawEnd - rawOnset),
      };
    }),
  }));
}

export function adjustProjectBeatGrid(project: Project, request: AdjustBeatGridRequest): Project {
  const timelineSync = adjustTimeline(project.timelineSync, project.mediaAsset.durationMs, request);
  return {
    ...project,
    timelineSync,
    tracks: retickTracks(project.tracks, timelineSync),
  };
}
