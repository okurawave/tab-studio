import type {
  Articulation,
  FingeringAssignment,
  InstrumentProfile,
  MusicalEvent,
  Project,
  TabGenerationMode,
  Track,
  TranscriptionHypothesis,
  UserConstraint,
} from '../types/domain';
import { TAB_GENERATION_MODES } from '../types/domain';
import { readCandidatePayload } from '../utils/hypothesis';
import { createId } from '../utils/ids';
import {
  absoluteFret,
  clamp,
  createInstrumentProfile,
  defaultTuning,
  normalizeStringCount,
  pitchAtFret,
  positionsForPitch,
  shiftStringPosition,
  tickToMs,
  type StringShiftDirection,
} from '../utils/music';
import { recomputeActiveLayer } from './fingering';

export interface LocatedEvent {
  track: Track;
  event: MusicalEvent;
}

export function findEvent(project: Project, eventId: string): LocatedEvent | null {
  for (const track of project.tracks) {
    const event = track.events.find((item) => item.eventId === eventId);
    if (event) {
      return { track, event };
    }
  }
  return null;
}

function replaceTrack(project: Project, track: Track): Project {
  return {
    ...project,
    tracks: project.tracks.map((item) => (item.trackId === track.trackId ? track : item)),
  };
}

function confirmEvent(event: MusicalEvent, patch: Partial<MusicalEvent> = {}): MusicalEvent {
  return {
    ...event,
    ...patch,
    reviewStatus: 'UserConfirmed',
    confidence: 1,
  };
}

function activeAssignment(track: Track, eventId: string): FingeringAssignment | undefined {
  return track.fingeringLayers[track.activeGenerationMode]?.assignments[eventId];
}

function writeAssignment(track: Track, assignment: FingeringAssignment): Track {
  const mode = track.activeGenerationMode;
  const layer = track.fingeringLayers[mode] ?? {
    layerId: createId('layer'),
    trackId: track.trackId,
    mode,
    assignments: {},
  };
  return {
    ...track,
    fingeringLayers: {
      ...track.fingeringLayers,
      [mode]: {
        ...layer,
        assignments: {
          ...layer.assignments,
          [assignment.eventId]: assignment,
        },
      },
    },
  };
}

function writeEvent(track: Track, event: MusicalEvent): Track {
  return {
    ...track,
    events: track.events.map((item) => (item.eventId === event.eventId ? event : item)),
  };
}

export function upsertConstraint(
  constraints: readonly UserConstraint[],
  draft: Omit<UserConstraint, 'constraintId' | 'isActive'>,
): UserConstraint[] {
  const existing = constraints.find(
    (constraint) =>
      constraint.constraintType === draft.constraintType &&
      constraint.scope === draft.scope &&
      constraint.targetId === draft.targetId,
  );
  if (existing) {
    return constraints.map((constraint) =>
      constraint.constraintId === existing.constraintId
        ? { ...existing, ...draft, constraintId: existing.constraintId, isActive: true }
        : constraint,
    );
  }
  return [...constraints, { ...draft, constraintId: createId('cst'), isActive: true }];
}

function lockEvent(
  constraints: readonly UserConstraint[],
  eventId: string,
  constraintType: UserConstraint['constraintType'],
  payload: Record<string, unknown>,
): UserConstraint[] {
  return upsertConstraint(constraints, {
    scope: 'SingleEvent',
    constraintType,
    targetId: eventId,
    startMs: null,
    endMs: null,
    payload,
  });
}

function selectHypothesis(hypotheses: readonly TranscriptionHypothesis[], hypothesisId: string, candidateId: string): TranscriptionHypothesis[] {
  return hypotheses.map((hypothesis) =>
    hypothesis.hypothesisId === hypothesisId ? { ...hypothesis, selectedCandidateId: candidateId } : hypothesis,
  );
}

export function changeEventFret(project: Project, eventId: string, displayedFret: number, fallbackString: number): Project | null {
  const located = findEvent(project, eventId);
  if (!located) {
    return null;
  }
  const { track, event } = located;
  const profile = track.instrumentProfile;
  const current = activeAssignment(track, eventId);
  const stringIndex = current?.stringIndex ?? fallbackString;
  const fret = clamp(absoluteFret(displayedFret, profile.capoFret), profile.capoFret, profile.fretCount);
  const pitchMidi = pitchAtFret(profile, stringIndex, fret);
  if (pitchMidi === null) {
    return null;
  }
  const nextEvent = confirmEvent(event, { pitchMidi });
  let nextTrack = writeEvent(track, nextEvent);
  nextTrack = writeAssignment(nextTrack, {
    eventId,
    stringIndex,
    fret,
    finger: current?.finger ?? null,
    source: 'UserConfirmed',
    confidence: 1,
  });
  const constraints = lockEvent(
    lockEvent(project.constraints, eventId, 'LockFingering', { stringIndex, fret }),
    eventId,
    'LockPitch',
    { pitchMidi },
  );
  return { ...replaceTrack(project, nextTrack), constraints };
}

export function shiftEventString(project: Project, eventId: string, direction: StringShiftDirection): Project | null {
  const located = findEvent(project, eventId);
  if (!located) {
    return null;
  }
  const { track, event } = located;
  const current = activeAssignment(track, eventId);
  if (!current || event.pitchMidi === null) {
    return null;
  }
  const next = shiftStringPosition(event.pitchMidi, current.stringIndex, direction, track.instrumentProfile);
  if (!next) {
    return null;
  }
  const nextTrack = writeAssignment(writeEvent(track, confirmEvent(event)), {
    eventId,
    stringIndex: next.stringIndex,
    fret: next.fret,
    finger: current.finger,
    source: 'UserConfirmed',
    confidence: 1,
  });
  const constraints = lockEvent(
    lockEvent(project.constraints, eventId, 'LockFingering', { stringIndex: next.stringIndex, fret: next.fret }),
    eventId,
    'LockPitch',
    { pitchMidi: event.pitchMidi },
  );
  return { ...replaceTrack(project, nextTrack), constraints };
}

export function retargetDuration(project: Project, eventId: string, durationTick: number): Project | null {
  const located = findEvent(project, eventId);
  if (!located) {
    return null;
  }
  const safeTicks = Math.max(1, Math.round(durationTick));
  const startMs = tickToMs(located.event.onsetTick, project.timelineSync);
  const endMs = tickToMs(located.event.onsetTick + safeTicks, project.timelineSync);
  const nextEvent = confirmEvent(located.event, {
    durationTick: safeTicks,
    durationMs: Math.max(30, endMs - startMs),
    onsetMs: located.event.onsetMs,
  });
  return replaceTrack(project, writeEvent(located.track, nextEvent));
}

export function toggleEventArticulation(project: Project, eventId: string, articulation: Articulation): Project | null {
  const located = findEvent(project, eventId);
  if (!located) {
    return null;
  }
  const has = located.event.articulations.includes(articulation);
  const articulations = has
    ? located.event.articulations.filter((item) => item !== articulation)
    : [...located.event.articulations, articulation];
  const nextEvent = confirmEvent(located.event, { articulations });
  const constraints = lockEvent(project.constraints, eventId, 'LockArticulation', { articulations });
  return { ...replaceTrack(project, writeEvent(located.track, nextEvent)), constraints };
}

export function setEventRest(project: Project, eventId: string): Project | null {
  const located = findEvent(project, eventId);
  if (!located) {
    return null;
  }
  const nextEvent = confirmEvent(located.event, { pitchMidi: null, articulations: [] });
  const constraints = lockEvent(project.constraints, eventId, 'LockPitch', { pitchMidi: null });
  return { ...replaceTrack(project, writeEvent(located.track, nextEvent)), constraints };
}

export function tieEvent(project: Project, eventId: string): Project | null {
  const located = findEvent(project, eventId);
  if (!located) {
    return null;
  }
  const { track, event } = located;
  const endTick = event.onsetTick + event.durationTick;
  const partner = track.events.find(
    (item) =>
      item.eventId !== event.eventId &&
      item.pitchMidi === event.pitchMidi &&
      item.onsetTick >= endTick - 1 &&
      item.onsetTick <= endTick + Math.round(project.timelineSync.ppq / 8),
  );
  if (!partner) {
    return retargetDuration(project, eventId, event.durationTick * 2);
  }
  const merged = confirmEvent(event, {
    durationTick: partner.onsetTick + partner.durationTick - event.onsetTick,
    durationMs: partner.onsetMs + partner.durationMs - event.onsetMs,
  });
  let nextTrack = writeEvent(track, merged);
  nextTrack = removeEventFromTrack(nextTrack, partner.eventId);
  const constraints = project.constraints.map((constraint) =>
    constraint.targetId === partner.eventId ? { ...constraint, isActive: false } : constraint,
  );
  const hypotheses = project.hypotheses.filter((hypothesis) => hypothesis.targetId !== partner.eventId);
  return { ...replaceTrack(project, nextTrack), constraints, hypotheses };
}

function removeEventFromTrack(track: Track, eventId: string): Track {
  const fingeringLayers = { ...track.fingeringLayers };
  for (const mode of TAB_GENERATION_MODES) {
    const layer = fingeringLayers[mode];
    if (!layer) {
      continue;
    }
    const assignments = { ...layer.assignments };
    delete assignments[eventId];
    fingeringLayers[mode] = { ...layer, assignments };
  }
  return {
    ...track,
    events: track.events.filter((event) => event.eventId !== eventId),
    fingeringLayers,
  };
}

export function deleteEvents(project: Project, eventIds: readonly string[]): Project | null {
  if (eventIds.length === 0) {
    return null;
  }
  const idSet = new Set(eventIds);
  const tracks = project.tracks.map((track) => {
    const has = track.events.some((event) => idSet.has(event.eventId));
    if (!has) {
      return track;
    }
    return eventIds.reduce((next, eventId) => removeEventFromTrack(next, eventId), track);
  });
  return {
    ...project,
    tracks,
    constraints: project.constraints.map((constraint) =>
      constraint.targetId && idSet.has(constraint.targetId) ? { ...constraint, isActive: false } : constraint,
    ),
    hypotheses: project.hypotheses.filter((hypothesis) => !idSet.has(hypothesis.targetId)),
  };
}

export function addEventAt(
  project: Project,
  trackId: string,
  stringIndex: number,
  displayedFret: number,
  tick: number,
): Project | null {
  const track = project.tracks.find((item) => item.trackId === trackId);
  if (!track) {
    return null;
  }
  const existing = track.events.find((event) => {
    const assignment = activeAssignment(track, event.eventId);
    return assignment?.stringIndex === stringIndex && Math.abs(event.onsetTick - tick) <= project.timelineSync.ppq / 8;
  });
  if (existing) {
    return changeEventFret(project, existing.eventId, displayedFret, stringIndex);
  }
  const profile = track.instrumentProfile;
  const fret = clamp(absoluteFret(displayedFret, profile.capoFret), profile.capoFret, profile.fretCount);
  const pitchMidi = pitchAtFret(profile, stringIndex, fret);
  if (pitchMidi === null) {
    return null;
  }
  const eventId = createId('evt');
  const durationTick = project.timelineSync.ppq;
  const onsetMs = tickToMs(tick, project.timelineSync);
  const durationMs = Math.max(30, tickToMs(tick + durationTick, project.timelineSync) - onsetMs);
  const event: MusicalEvent = {
    eventId,
    trackId,
    onsetMs: Math.max(0, onsetMs),
    durationMs,
    onsetTick: Math.max(0, Math.round(tick)),
    durationTick,
    pitchMidi,
    pitchContour: [],
    velocity: 100,
    articulations: [],
    reviewStatus: 'UserConfirmed',
    confidence: 1,
  };
  let nextTrack: Track = { ...track, events: [...track.events, event].sort((a, b) => a.onsetTick - b.onsetTick) };
  nextTrack = writeAssignment(nextTrack, {
    eventId,
    stringIndex,
    fret,
    finger: null,
    source: 'UserConfirmed',
    confidence: 1,
  });
  const constraints = lockEvent(
    lockEvent(project.constraints, eventId, 'LockFingering', { stringIndex, fret }),
    eventId,
    'LockPitch',
    { pitchMidi },
  );
  return { ...replaceTrack(project, nextTrack), constraints };
}

export function applyCandidate(project: Project, hypothesisId: string, candidateId: string): Project | null {
  const hypothesis = project.hypotheses.find((item) => item.hypothesisId === hypothesisId);
  const candidate = hypothesis?.candidates.find((item) => item.candidateId === candidateId);
  if (!hypothesis || !candidate) {
    return null;
  }
  const payload = readCandidatePayload(candidate.payload);
  const hypotheses = selectHypothesis(project.hypotheses, hypothesisId, candidateId);
  if (hypothesis.targetType === 'Tuning' && payload.tuningPitches) {
    return applyTuning(withHypotheses(project, hypotheses), hypothesis.targetId, payload.tuningPitches);
  }
  if (hypothesis.targetType === 'Capo' && payload.capoFret !== undefined) {
    return applyCapo(withHypotheses(project, hypotheses), hypothesis.targetId, payload.capoFret);
  }
  if (hypothesis.targetType === 'BeatGrid') {
    return null;
  }
  const eventId = hypothesis.targetId;
  const located = findEvent(project, eventId);
  if (!located) {
    return null;
  }
  let { track, event } = located;
  const current = activeAssignment(track, eventId);
  const stringIndex = payload.stringIndex ?? current?.stringIndex ?? 1;
  let fret = payload.fret;
  let pitchMidi = payload.pitchMidi ?? event.pitchMidi;
  if (fret === undefined && pitchMidi !== null) {
    const position =
      positionsForPitch(pitchMidi, track.instrumentProfile).find((item) => item.stringIndex === stringIndex) ??
      positionsForPitch(pitchMidi, track.instrumentProfile)[0];
    if (position) {
      fret = position.fret;
    }
  }
  if (fret !== undefined) {
    const sounded = pitchAtFret(track.instrumentProfile, stringIndex, fret);
    if (payload.pitchMidi === undefined && sounded !== null) {
      pitchMidi = sounded;
    }
  }
  event = confirmEvent(event, {
    pitchMidi,
    articulations: payload.articulations ?? event.articulations,
  });
  track = writeEvent(track, event);
  if (fret !== undefined) {
    track = writeAssignment(track, {
      eventId,
      stringIndex,
      fret,
      finger: current?.finger ?? null,
      source: 'UserConfirmed',
      confidence: 1,
    });
  }
  let constraints = project.constraints;
  if (pitchMidi !== undefined) {
    constraints = lockEvent(constraints, eventId, 'LockPitch', { pitchMidi });
  }
  if (fret !== undefined) {
    constraints = lockEvent(constraints, eventId, 'LockFingering', { stringIndex, fret });
  }
  return { ...replaceTrack(project, track), constraints, hypotheses };
}

function withHypotheses(project: Project, hypotheses: TranscriptionHypothesis[]): Project {
  return { ...project, hypotheses };
}

export function applyTuning(project: Project, trackId: string, tuningPitches: readonly number[]): Project {
  const track = project.tracks.find((item) => item.trackId === trackId) ?? project.tracks[0];
  if (!track) {
    return project;
  }
  const profile: InstrumentProfile = {
    ...track.instrumentProfile,
    stringCount: normalizeStringCount(tuningPitches.length),
    tuningPitches: [...tuningPitches],
  };
  const retuned: Track = recomputeActiveLayer({ ...track, instrumentProfile: profile }, project.constraints);
  const constraints = upsertConstraint(project.constraints, {
    scope: 'GlobalTrack',
    constraintType: 'LockTuning',
    targetId: retuned.trackId,
    startMs: null,
    endMs: null,
    payload: { tuningPitches: [...tuningPitches] },
  });
  return { ...replaceTrack(project, retuned), constraints };
}

export function applyCapo(project: Project, trackId: string, capoFret: number): Project {
  const track = project.tracks.find((item) => item.trackId === trackId) ?? project.tracks[0];
  if (!track) {
    return project;
  }
  const profile: InstrumentProfile = {
    ...track.instrumentProfile,
    capoFret: clamp(Math.round(capoFret), 0, track.instrumentProfile.fretCount),
  };
  const retuned = recomputeActiveLayer({ ...track, instrumentProfile: profile }, project.constraints);
  const constraints = upsertConstraint(project.constraints, {
    scope: 'GlobalTrack',
    constraintType: 'LockCapo',
    targetId: retuned.trackId,
    startMs: null,
    endMs: null,
    payload: { capoFret: profile.capoFret },
  });
  return { ...replaceTrack(project, retuned), constraints };
}

export function patchInstrument(project: Project, trackId: string, patch: Partial<InstrumentProfile>): Project | null {
  const track = project.tracks.find((item) => item.trackId === trackId);
  if (!track) {
    return null;
  }
  const kind = patch.instrumentKind ?? track.instrumentProfile.instrumentKind;
  const stringCount = normalizeStringCount(patch.stringCount ?? track.instrumentProfile.stringCount);
  const tuning =
    patch.tuningPitches && patch.tuningPitches.length === stringCount
      ? patch.tuningPitches
      : stringCount === track.instrumentProfile.stringCount
        ? track.instrumentProfile.tuningPitches
        : defaultTuning(kind, stringCount);
  const profile: InstrumentProfile = {
    ...track.instrumentProfile,
    ...patch,
    instrumentKind: kind,
    stringCount,
    tuningPitches: tuning,
    fretCount: patch.fretCount ?? track.instrumentProfile.fretCount,
    capoFret: clamp(patch.capoFret ?? track.instrumentProfile.capoFret, 0, patch.fretCount ?? track.instrumentProfile.fretCount),
  };
  let next = recomputeActiveLayer({ ...track, instrumentProfile: profile }, project.constraints);
  let constraints = project.constraints;
  if (patch.tuningPitches) {
    constraints = upsertConstraint(constraints, {
      scope: 'GlobalTrack',
      constraintType: 'LockTuning',
      targetId: trackId,
      startMs: null,
      endMs: null,
      payload: { tuningPitches: profile.tuningPitches },
    });
  }
  if (patch.capoFret !== undefined) {
    constraints = upsertConstraint(constraints, {
      scope: 'GlobalTrack',
      constraintType: 'LockCapo',
      targetId: trackId,
      startMs: null,
      endMs: null,
      payload: { capoFret: profile.capoFret },
    });
  }
  next = { ...next };
  return { ...replaceTrack(project, next), constraints };
}

export function setGenerationMode(project: Project, trackId: string, mode: TabGenerationMode): Project | null {
  const track = project.tracks.find((item) => item.trackId === trackId);
  if (!track || !track.fingeringLayers[mode]) {
    return null;
  }
  return replaceTrack(project, { ...track, activeGenerationMode: mode });
}

export function renameTrack(project: Project, trackId: string, name: string): Project | null {
  const track = project.tracks.find((item) => item.trackId === trackId);
  if (!track) {
    return null;
  }
  return replaceTrack(project, { ...track, name: name.trim() || track.name });
}

export function addTrack(project: Project, kind: InstrumentProfile['instrumentKind']): Project {
  const trackId = createId('track');
  const profile = createInstrumentProfile(kind, kind === 'Bass' ? 4 : 6);
  const track: Track = {
    trackId,
    name: kind === 'Bass' ? 'ベース' : 'ギター',
    linkedStemId: null,
    instrumentProfile: profile,
    activeGenerationMode: 'OriginalReproduction',
    events: [],
    fingeringLayers: {
      OriginalReproduction: { layerId: createId('layer'), trackId, mode: 'OriginalReproduction', assignments: {} },
      OptimizedFingering: { layerId: createId('layer'), trackId, mode: 'OptimizedFingering', assignments: {} },
      Simplified: { layerId: createId('layer'), trackId, mode: 'Simplified', assignments: {} },
    },
  };
  return { ...project, tracks: [...project.tracks, track] };
}

export function deleteTrack(project: Project, trackId: string): Project {
  return {
    ...project,
    tracks: project.tracks.filter((track) => track.trackId !== trackId),
    hypotheses: project.hypotheses.filter((hypothesis) => hypothesis.targetId !== trackId),
    constraints: project.constraints.map((constraint) =>
      constraint.targetId === trackId ? { ...constraint, isActive: false } : constraint,
    ),
  };
}

function cloneEvent(event: MusicalEvent, trackId: string, eventId: string): MusicalEvent {
  return {
    ...event,
    eventId,
    trackId,
    pitchContour: event.pitchContour.map((point) => ({ ...point })),
    articulations: [...event.articulations],
  };
}

export function duplicateTrack(project: Project, trackId: string): Project | null {
  const track = project.tracks.find((item) => item.trackId === trackId);
  if (!track) {
    return null;
  }
  const nextId = createId('track');
  const idMap = new Map(track.events.map((event) => [event.eventId, createId('evt')]));
  const events = track.events.map((event) => cloneEvent(event, nextId, idMap.get(event.eventId) ?? createId('evt')));
  const fingeringLayers = { ...track.fingeringLayers };
  for (const mode of TAB_GENERATION_MODES) {
    const layer = track.fingeringLayers[mode];
    const assignments: Record<string, FingeringAssignment> = {};
    for (const [eventId, assignment] of Object.entries(layer.assignments)) {
      const mapped = idMap.get(eventId);
      if (!mapped) {
        continue;
      }
      assignments[mapped] = { ...assignment, eventId: mapped };
    }
    fingeringLayers[mode] = { ...layer, layerId: createId('layer'), trackId: nextId, assignments };
  }
  const copy: Track = {
    ...track,
    trackId: nextId,
    name: `${track.name} コピー`,
    events,
    fingeringLayers,
    instrumentProfile: { ...track.instrumentProfile, tuningPitches: [...track.instrumentProfile.tuningPitches] },
  };
  return { ...project, tracks: [...project.tracks, copy] };
}

export function copyEventsToTrack(project: Project, eventIds: readonly string[], targetTrackId: string): Project | null {
  const target = project.tracks.find((track) => track.trackId === targetTrackId);
  if (!target || eventIds.length === 0) {
    return null;
  }
  const additions: MusicalEvent[] = [];
  let nextTarget = target;
  for (const eventId of eventIds) {
    const located = findEvent(project, eventId);
    if (!located || located.event.pitchMidi === null) {
      continue;
    }
    const nextEventId = createId('evt');
    const event = confirmEvent(cloneEvent(located.event, targetTrackId, nextEventId));
    additions.push(event);
    const position =
      positionsForPitch(located.event.pitchMidi, target.instrumentProfile)[0] ??
      null;
    if (position) {
      nextTarget = writeAssignment(nextTarget, {
        eventId: nextEventId,
        stringIndex: position.stringIndex,
        fret: position.fret,
        finger: null,
        source: 'UserConfirmed',
        confidence: 1,
      });
    }
  }
  if (additions.length === 0) {
    return null;
  }
  nextTarget = {
    ...nextTarget,
    events: [...nextTarget.events, ...additions].sort((a, b) => a.onsetTick - b.onsetTick),
  };
  return replaceTrack(project, nextTarget);
}

export function moveEventsToTrack(project: Project, eventIds: readonly string[], targetTrackId: string): Project | null {
  const copied = copyEventsToTrack(project, eventIds, targetTrackId);
  if (!copied) {
    return null;
  }
  return deleteEvents(copied, eventIds);
}
