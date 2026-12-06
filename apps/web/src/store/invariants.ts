import type { AdjustBeatGridResponse, Project, RecomputeFingeringResponse, Track } from '../types/domain';
import { TAB_GENERATION_MODES } from '../types/domain';
import { retickTracks } from './beatGrid';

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

function sameJson(left: unknown, right: unknown): boolean {
  return JSON.stringify(left) === JSON.stringify(right);
}

function restoreUntouchedAssignments(sent: Track, latest: Track, merged: Track): Track {
  const mode = latest.activeGenerationMode;
  const sentLayer = sent.fingeringLayers[mode];
  const latestLayer = latest.fingeringLayers[mode];
  const mergedLayer = merged.fingeringLayers[mode];
  if (!sentLayer || !latestLayer || !mergedLayer) {
    return latest;
  }
  const assignments = { ...mergedLayer.assignments };
  const eventIds = new Set<string>([
    ...Object.keys(sentLayer.assignments),
    ...Object.keys(latestLayer.assignments),
    ...sent.events.map((event) => event.eventId),
    ...latest.events.map((event) => event.eventId),
  ]);
  for (const eventId of eventIds) {
    const sentEvent = sent.events.find((event) => event.eventId === eventId) ?? null;
    const latestEvent = latest.events.find((event) => event.eventId === eventId) ?? null;
    const eventChanged = !sameJson(sentEvent, latestEvent);
    const assignmentChanged = !sameJson(sentLayer.assignments[eventId] ?? null, latestLayer.assignments[eventId] ?? null);
    if (!eventChanged && !assignmentChanged && latestEvent?.reviewStatus !== 'UserConfirmed') {
      continue;
    }
    const kept = latestLayer.assignments[eventId];
    if (kept) {
      assignments[eventId] = kept;
    } else {
      delete assignments[eventId];
    }
  }
  return {
    ...latest,
    events: latest.events.map((event) => ({ ...event, onsetMs: event.onsetMs, durationMs: event.durationMs })),
    fingeringLayers: {
      ...latest.fingeringLayers,
      [mode]: { ...latestLayer, assignments },
    },
  };
}

export function integrateServerFingering(
  sent: Project,
  latest: Project,
  response: RecomputeFingeringResponse,
  localProgressed: boolean,
): Project | null {
  if (latest.projectId !== sent.projectId) {
    return null;
  }
  const trackId = response.track.trackId;
  const sentTrack = sent.tracks.find((track) => track.trackId === trackId);
  const latestTrack = latest.tracks.find((track) => track.trackId === trackId);
  if (!sentTrack || !latestTrack) {
    return null;
  }
  if (
    localProgressed &&
    (sentTrack.activeGenerationMode !== latestTrack.activeGenerationMode ||
      !sameJson(sentTrack.instrumentProfile, latestTrack.instrumentProfile))
  ) {
    return null;
  }
  const merged = mergeServerFingering(latest, response);
  if (!localProgressed) {
    return merged;
  }
  const mergedTrack = merged.tracks.find((track) => track.trackId === trackId);
  if (!mergedTrack) {
    return latest;
  }
  return {
    ...latest,
    tracks: latest.tracks.map((track) =>
      track.trackId === trackId ? restoreUntouchedAssignments(sentTrack, track, mergedTrack) : track,
    ),
  };
}

export function integrateServerBeatGrid(
  sent: Project,
  latest: Project,
  response: AdjustBeatGridResponse,
  localProgressed: boolean,
): Project | null {
  if (latest.projectId !== sent.projectId) {
    return null;
  }
  if (localProgressed && !sameJson(sent.timelineSync, latest.timelineSync)) {
    return null;
  }
  return preservePerformance(latest, {
    ...latest,
    timelineSync: response.timelineSync,
    tracks: retickTracks(latest.tracks, response.timelineSync),
  });
}
