import type { Project, RecomputeFingeringResponse, Track } from '../types/domain';
import { TAB_GENERATION_MODES } from '../types/domain';

export function mergeServerFingering(local: Project, response: RecomputeFingeringResponse): Project {
  return {
    ...local,
    tracks: local.tracks.map((track) => {
      if (track.trackId !== response.track.trackId) {
        return track;
      }
      const mode = track.activeGenerationMode;
      const localLayer = track.fingeringLayers[mode];
      const assignments = { ...response.fingeringLayer.assignments };
      for (const event of track.events) {
        if (event.reviewStatus !== 'UserConfirmed') {
          continue;
        }
        const kept = localLayer.assignments[event.eventId];
        if (kept) {
          assignments[event.eventId] = kept;
        } else {
          delete assignments[event.eventId];
        }
      }
      return {
        ...track,
        events: track.events.map((event) => ({ ...event, onsetMs: event.onsetMs, durationMs: event.durationMs })),
        fingeringLayers: {
          ...track.fingeringLayers,
          [mode]: {
            ...localLayer,
            assignments,
          },
        },
      };
    }),
  };
}

function restoreTrack(original: Track, incoming: Track): Track {
  const events = incoming.events.map((event) => {
    const previous = original.events.find((item) => item.eventId === event.eventId);
    if (!previous) {
      return event;
    }
    if (previous.reviewStatus === 'UserConfirmed') {
      return {
        ...previous,
        onsetMs: previous.onsetMs,
        durationMs: previous.durationMs,
        onsetTick: event.onsetTick,
        durationTick: event.durationTick,
      };
    }
    return {
      ...event,
      onsetMs: previous.onsetMs,
      durationMs: previous.durationMs,
    };
  });
  for (const previous of original.events) {
    if (previous.reviewStatus === 'UserConfirmed' && !events.some((event) => event.eventId === previous.eventId)) {
      events.push(previous);
    }
  }
  const fingeringLayers = { ...incoming.fingeringLayers };
  for (const mode of TAB_GENERATION_MODES) {
    const incomingLayer = fingeringLayers[mode] ?? original.fingeringLayers[mode];
    const previousLayer = original.fingeringLayers[mode];
    const assignments = { ...incomingLayer.assignments };
    for (const previous of original.events) {
      if (previous.reviewStatus === 'UserConfirmed' && previousLayer.assignments[previous.eventId]) {
        assignments[previous.eventId] = previousLayer.assignments[previous.eventId];
      }
    }
    fingeringLayers[mode] = { ...incomingLayer, assignments };
  }
  return {
    ...incoming,
    instrumentProfile: original.instrumentProfile,
    events,
    fingeringLayers,
  };
}

export function preservePerformance(original: Project, adjusted: Project): Project {
  const tracks = adjusted.tracks.map((track) => {
    const previous = original.tracks.find((item) => item.trackId === track.trackId);
    return previous ? restoreTrack(previous, track) : track;
  });
  for (const previous of original.tracks) {
    if (!tracks.some((track) => track.trackId === previous.trackId)) {
      const confirmed = previous.events.some((event) => event.reviewStatus === 'UserConfirmed');
      if (confirmed) {
        tracks.push(previous);
      }
    }
  }
  return { ...adjusted, tracks };
}
