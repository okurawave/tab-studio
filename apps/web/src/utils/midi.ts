import type { Project, Track } from '../types/domain';

function writeString(bytes: number[], value: string): void {
  for (let index = 0; index < value.length; index += 1) {
    bytes.push(value.charCodeAt(index));
  }
}

function writeUint32(bytes: number[], value: number): void {
  bytes.push((value >>> 24) & 0xff, (value >>> 16) & 0xff, (value >>> 8) & 0xff, value & 0xff);
}

function writeUint16(bytes: number[], value: number): void {
  bytes.push((value >>> 8) & 0xff, value & 0xff);
}

function writeVarLen(bytes: number[], value: number): void {
  let remaining = Math.max(0, Math.round(value));
  const stack = [remaining & 0x7f];
  remaining >>= 7;
  while (remaining > 0) {
    stack.push((remaining & 0x7f) | 0x80);
    remaining >>= 7;
  }
  for (let index = stack.length - 1; index >= 0; index -= 1) {
    const byte = stack[index];
    if (byte !== undefined) {
      bytes.push(byte);
    }
  }
}

interface MidiNote {
  tick: number;
  duration: number;
  pitch: number;
  velocity: number;
}

function trackNotes(track: Track): MidiNote[] {
  return track.events
    .filter((event) => event.pitchMidi !== null && !event.articulations.includes('DeadNote'))
    .map((event) => ({
      tick: Math.max(0, event.onsetTick),
      duration: Math.max(1, event.durationTick),
      pitch: Math.max(0, Math.min(127, Math.round(event.pitchMidi ?? 60))),
      velocity: Math.max(1, Math.min(127, event.velocity)),
    }))
    .sort((a, b) => a.tick - b.tick || a.pitch - b.pitch);
}

function utf8Bytes(value: string): number[] {
  return [...new TextEncoder().encode(value)];
}

function encodeTrack(notes: MidiNote[], channel: number, name: string): number[] {
  const events: { tick: number; bytes: number[] }[] = [];
  const nameBytes = utf8Bytes(name.slice(0, 48));
  events.push({ tick: 0, bytes: [0xff, 0x03, nameBytes.length, ...nameBytes] });
  for (const note of notes) {
    events.push({
      tick: note.tick,
      bytes: [0x90 | (channel & 0x0f), note.pitch, note.velocity],
    });
    events.push({
      tick: note.tick + note.duration,
      bytes: [0x80 | (channel & 0x0f), note.pitch, 0],
    });
  }
  events.sort((a, b) => a.tick - b.tick);
  const body: number[] = [];
  let lastTick = 0;
  for (const event of events) {
    writeVarLen(body, event.tick - lastTick);
    body.push(...event.bytes);
    lastTick = event.tick;
  }
  writeVarLen(body, 0);
  body.push(0xff, 0x2f, 0x00);
  return body;
}

function encodeTempoTrack(project: Project): number[] {
  const body: number[] = [];
  const nameBytes = utf8Bytes('Tempo');
  writeVarLen(body, 0);
  body.push(0xff, 0x03, nameBytes.length, ...nameBytes);
  const points = project.timelineSync.tempoMap.length > 0
    ? project.timelineSync.tempoMap
    : [{ realTimeMs: 0, musicalTick: 0, bpm: 120 }];
  let lastTick = 0;
  points.forEach((point, index) => {
    const tick = Math.max(0, Math.round(point.musicalTick));
    const microseconds = Math.round(60000000 / Math.max(1, point.bpm));
    writeVarLen(body, Math.max(0, tick - lastTick));
    body.push(0xff, 0x51, 0x03, (microseconds >>> 16) & 0xff, (microseconds >>> 8) & 0xff, microseconds & 0xff);
    lastTick = tick;
    if (index === 0) {
      const signature = project.timelineSync.timeSignatureMap[0] ?? {
        measureIndex: 0,
        numerator: 4,
        denominator: 4,
      };
      const denominatorPower = Math.round(Math.log2(signature.denominator));
      writeVarLen(body, 0);
      body.push(0xff, 0x58, 0x04, signature.numerator & 0xff, denominatorPower & 0xff, 24, 8);
    }
  });
  writeVarLen(body, 0);
  body.push(0xff, 0x2f, 0x00);
  return body;
}

function wrapChunk(type: string, body: number[]): number[] {
  const chunk: number[] = [];
  writeString(chunk, type);
  writeUint32(chunk, body.length);
  chunk.push(...body);
  return chunk;
}

export function projectToMidi(project: Project): Uint8Array {
  const ppq = project.timelineSync.ppq || 480;
  const header: number[] = [];
  writeUint16(header, 1);
  writeUint16(header, 1 + project.tracks.length);
  writeUint16(header, ppq);
  const chunks = [wrapChunk('MThd', header), wrapChunk('MTrk', encodeTempoTrack(project))];
  project.tracks.forEach((track, index) => {
    const channel = track.instrumentProfile.instrumentKind === 'Bass' ? 1 : 0;
    chunks.push(wrapChunk('MTrk', encodeTrack(trackNotes(track), channel + index, track.name.slice(0, 40) || 'Track')));
  });
  const bytes = chunks.flat();
  return Uint8Array.from(bytes);
}

export function midiBlob(project: Project): Blob {
  const bytes = projectToMidi(project);
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Blob([copy], { type: 'audio/midi' });
}
