import type {
  FingeringAssignment,
  FingeringLayer,
  InstrumentProfile,
  MusicalEvent,
  TabGenerationMode,
  Track,
  UserConstraint,
} from '../types/domain';
import { TAB_GENERATION_MODES } from '../types/domain';
import { createId } from '../utils/ids';
import { positionsForPitch, type StringFretPosition } from '../utils/music';

const SIMULTANEOUS_MS = 40;

export function lockedEventIds(events: readonly MusicalEvent[], constraints: readonly UserConstraint[]): Set<string> {
  const locked = new Set<string>();
  for (const event of events) {
    if (event.reviewStatus === 'UserConfirmed') {
      locked.add(event.eventId);
    }
  }
  for (const constraint of constraints) {
    if (!constraint.isActive || constraint.scope !== 'SingleEvent' || !constraint.targetId) {
      continue;
    }
    if (constraint.constraintType === 'LockFingering') {
      locked.add(constraint.targetId);
    }
  }
  return locked;
}

function positionCost(
  position: StringFretPosition,
  previous: StringFretPosition | null,
  profile: InstrumentProfile,
): number {
  let cost = position.fret * 0.12;
  if (position.fret === profile.capoFret) {
    cost -= profile.openStringPreference * 2.5;
  }
  const range = profile.preferredPositionRange;
  if (range) {
    const [start, end] = range;
    if (position.fret < start) {
      cost += (start - position.fret) * 0.5;
    }
    if (position.fret > end) {
      cost += (position.fret - end) * 0.5;
    }
  }
  if (previous) {
    cost += Math.abs(position.fret - previous.fret) * 0.4;
    cost += Math.abs(position.stringIndex - previous.stringIndex) * 0.22;
  }
  return cost;
}

function groupEvents(events: readonly MusicalEvent[]): MusicalEvent[][] {
  const sorted = [...events].sort((a, b) => a.onsetMs - b.onsetMs || (b.pitchMidi ?? 0) - (a.pitchMidi ?? 0));
  const groups: MusicalEvent[][] = [];
  for (const event of sorted) {
    const current = groups[groups.length - 1];
    const head = current?.[0];
    if (current && head && event.onsetMs - head.onsetMs <= SIMULTANEOUS_MS) {
      current.push(event);
    } else {
      groups.push([event]);
    }
  }
  return groups;
}

function suggestFinger(fret: number, capoFret: number): number | null {
  const relative = fret - capoFret;
  if (relative <= 0) {
    return null;
  }
  return ((relative - 1) % 4) + 1;
}

function assignGroup(
  events: readonly MusicalEvent[],
  profile: InstrumentProfile,
  usedStrings: ReadonlySet<number>,
  previous: StringFretPosition | null,
): Map<string, StringFretPosition> {
  const ordered = [...events].sort((a, b) => (b.pitchMidi ?? 0) - (a.pitchMidi ?? 0));
  let bestCost = Number.POSITIVE_INFINITY;
  let best = new Map<string, StringFretPosition>();
  const current = new Map<string, StringFretPosition>();

  const visit = (index: number, taken: Set<number>, cost: number, last: StringFretPosition | null): void => {
    if (cost >= bestCost) {
      return;
    }
    if (index >= ordered.length) {
      bestCost = cost;
      best = new Map(current);
      return;
    }
    const event = ordered[index];
    if (!event || event.pitchMidi === null) {
      visit(index + 1, taken, cost, last);
      return;
    }
    const positions = positionsForPitch(event.pitchMidi, profile)
      .filter((position) => !taken.has(position.stringIndex))
      .sort((a, b) => positionCost(a, last ?? previous, profile) - positionCost(b, last ?? previous, profile))
      .slice(0, 4);
    if (positions.length === 0) {
      visit(index + 1, taken, cost + 6, last);
      return;
    }
    for (const position of positions) {
      current.set(event.eventId, position);
      taken.add(position.stringIndex);
      visit(index + 1, taken, cost + positionCost(position, last ?? previous, profile), position);
      taken.delete(position.stringIndex);
      current.delete(event.eventId);
    }
  };

  visit(0, new Set(usedStrings), 0, previous);
  return best;
}

export function optimizeAssignments(
  events: readonly MusicalEvent[],
  profile: InstrumentProfile,
  existing: Record<string, FingeringAssignment>,
  locked: ReadonlySet<string>,
): Record<string, FingeringAssignment> {
  const assignments: Record<string, FingeringAssignment> = {};
  for (const eventId of Object.keys(existing)) {
    if (locked.has(eventId) && existing[eventId]) {
      assignments[eventId] = existing[eventId];
    }
  }
  let previous: StringFretPosition | null = null;
  for (const group of groupEvents(events)) {
    const used = new Set<number>();
    const pending: MusicalEvent[] = [];
    for (const event of group) {
      const current = assignments[event.eventId];
      if (locked.has(event.eventId) && current) {
        used.add(current.stringIndex);
        previous = {
          stringIndex: current.stringIndex,
          fret: current.fret,
          relativeFret: current.fret - profile.capoFret,
        };
      } else if (!locked.has(event.eventId)) {
        pending.push(event);
      }
    }
    const chosen = assignGroup(pending, profile, used, previous);
    for (const [eventId, position] of chosen) {
      const event = pending.find((item) => item.eventId === eventId);
      assignments[eventId] = {
        eventId,
        stringIndex: position.stringIndex,
        fret: position.fret,
        finger: suggestFinger(position.fret, profile.capoFret),
        source: 'AutoEstimated',
        confidence: event?.confidence ?? 0.5,
      };
      previous = position;
    }
  }
  return assignments;
}

export function recomputeActiveLayer(track: Track, constraints: readonly UserConstraint[]): Track {
  const mode = track.activeGenerationMode;
  const layer = track.fingeringLayers[mode];
  if (!layer) {
    return { ...track };
  }
  const locked = lockedEventIds(track.events, constraints);
  const assignments = optimizeAssignments(track.events, track.instrumentProfile, layer.assignments, locked);
  return {
    ...track,
    fingeringLayers: {
      ...track.fingeringLayers,
      [mode]: {
        ...layer,
        assignments,
      },
    },
  };
}

function profileForMode(profile: InstrumentProfile, mode: TabGenerationMode): InstrumentProfile {
  switch (mode) {
    case 'OriginalReproduction':
      return profile;
    case 'OptimizedFingering':
      return {
        ...profile,
        openStringPreference: Math.min(profile.openStringPreference, 0.2),
        preferredPositionRange: profile.preferredPositionRange ?? [5, 12],
      };
    case 'Simplified':
      return {
        ...profile,
        openStringPreference: 1,
        preferredPositionRange: [0, 7],
      };
    default: {
      const _exhaustive: never = mode;
      return _exhaustive;
    }
  }
}

export function createFingeringLayers(
  trackId: string,
  events: readonly MusicalEvent[],
  profile: InstrumentProfile,
): Record<TabGenerationMode, FingeringLayer> {
  const layers = {} as Record<TabGenerationMode, FingeringLayer>;
  for (const mode of TAB_GENERATION_MODES) {
    const tuned = profileForMode(profile, mode);
    layers[mode] = {
      layerId: createId('layer'),
      trackId,
      mode,
      assignments: optimizeAssignments(events, tuned, {}, new Set()),
    };
  }
  return layers;
}

export function emptyFingeringLayers(trackId: string): Record<TabGenerationMode, FingeringLayer> {
  const layers = {} as Record<TabGenerationMode, FingeringLayer>;
  for (const mode of TAB_GENERATION_MODES) {
    layers[mode] = {
      layerId: createId('layer'),
      trackId,
      mode,
      assignments: {},
    };
  }
  return layers;
}
