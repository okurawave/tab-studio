import {
  PPQ,
  type ArticulationKind,
  type GuitarScore,
  type ScoreBeat,
  type ScoreMeasure,
  type ScoreTrack,
  type TabNote,
} from '../types/api';
import { midiToAlphaTexPitch } from './fingeringUtils';

export interface AlphaTexOptions {
  title?: string;
  artist?: string;
  showChords?: boolean;
}

const VALID_DURATIONS = [1, 2, 4, 8, 16, 32, 64] as const;

function escapeAlphaTexString(raw: string): string {
  return raw.replace(/\\/g, '\\\\').replace(/"/g, "'").replace(/\r?\n/g, ' ').trim();
}

/**
 * Converts a beat's duration_tick (with optional dotted/tuplet metadata) into an
 * alphaTex rhythmic denominator (1=whole, 2=half, 4=quarter, 8=8th, 16=16th, 32=32nd).
 */
export function resolveAlphaTexDuration(beat: ScoreBeat, ppq = PPQ): {
  denominator: number;
  dotted: boolean;
  tupletNumerator: number | null;
} {
  const safePpq = ppq > 0 ? ppq : PPQ;
  let effectiveTicks = Math.max(1, beat.duration_tick);
  let tupletNumerator: number | null = null;
  let dotted = Boolean(beat.dotted);

  if (beat.tuplet && beat.tuplet[0] > 0 && beat.tuplet[1] > 0) {
    tupletNumerator = beat.tuplet[0];
    // For a 3:2 triplet, each note's nominal (written) duration is 3/2 of its actual ticks
    effectiveTicks = (effectiveTicks * beat.tuplet[0]) / beat.tuplet[1];
  }

  if (dotted) {
    effectiveTicks = effectiveTicks / 1.5;
  }

  const wholeTicks = safePpq * 4;
  const rawDenom = wholeTicks / Math.max(1, effectiveTicks);

  // Choose closest standard power-of-2 duration
  let best: number = 4;
  let bestDiff = Number.POSITIVE_INFINITY;
  for (const cand of VALID_DURATIONS) {
    const diff = Math.abs(Math.log2(cand) - Math.log2(Math.max(0.5, rawDenom)));
    if (diff < bestDiff) {
      bestDiff = diff;
      best = cand;
    }
  }

  // If caller didn't explicitly set dotted, detect exact dotted value (within 3%)
  if (!dotted && !tupletNumerator) {
    const dottedCandidates = [2, 4, 8, 16];
    for (const cand of dottedCandidates) {
      const expectedDottedTicks = (wholeTicks / cand) * 1.5;
      if (Math.abs(beat.duration_tick - expectedDottedTicks) <= safePpq * 0.04) {
        best = cand;
        dotted = true;
        break;
      }
    }
  }

  return { denominator: best, dotted, tupletNumerator };
}

function formatBendEffect(note: TabNote): string {
  const semi = note.bend_semitones;
  let quarterSteps: number;
  if (semi === null || semi === undefined) {
    quarterSteps = 4; // default full-step bend
  } else if (semi <= 0.75) {
    quarterSteps = 2; // half-step bend
  } else if (semi <= 1.25) {
    quarterSteps = 4; // full-step bend
  } else {
    quarterSteps = 6; // 1.5+ step bend
  }
  return note.bend_release ? `b (0 ${quarterSteps} 0)` : `b (0 ${quarterSteps})`;
}

function formatSlideEffect(note: TabNote, hasNextSameString: boolean): string {
  if (note.slide_type === 'in_up') return 'sib';
  if (note.slide_type === 'out_down') return 'sod';
  if (note.slide_type === 'shift') return 'sl';
  return hasNextSameString ? 'sl' : 'sou';
}

function formatNoteEffects(note: TabNote, hasNextSameString: boolean): string {
  const effects: string[] = [];
  const arts = new Set<ArticulationKind>(note.articulations ?? []);

  if (arts.has('hammer_on') || arts.has('pull_off')) {
    effects.push('h');
  }
  if (arts.has('slide')) {
    effects.push(formatSlideEffect(note, hasNextSameString));
  }
  if (arts.has('harmonic')) {
    effects.push('nh');
  }
  if (arts.has('palm_mute')) {
    effects.push('pm');
  }
  if (arts.has('vibrato')) {
    effects.push('v');
  }
  if (arts.has('bend')) {
    effects.push(formatBendEffect(note));
  }

  return effects.length > 0 ? `{${effects.join(' ')}}` : '';
}

function formatSingleNoteToken(note: TabNote, nextBeatStrings: Set<number>): string {
  const str = Math.max(1, Math.min(6, Math.round(note.string_number)));
  const isDead = note.articulations?.includes('dead_note');

  let fretToken: string;
  if (note.tied_from_prev) {
    fretToken = '-';
  } else if (isDead) {
    fretToken = 'x';
  } else {
    fretToken = String(Math.max(0, Math.min(24, Math.round(note.fret))));
  }

  const effects = formatNoteEffects(note, nextBeatStrings.has(str));
  return `${fretToken}.${str}${effects}`;
}

function findChordLabelForBeat(measure: ScoreMeasure, beat: ScoreBeat, beatIdx: number): string | null {
  if (!measure.chords || measure.chords.length === 0) return null;
  const nextBeat = measure.beats[beatIdx + 1];
  const beatEnd = nextBeat ? nextBeat.start_tick : beat.start_tick + beat.duration_tick;

  for (const chord of measure.chords) {
    if (chord.tick >= beat.start_tick && chord.tick < beatEnd) {
      return chord.label;
    }
  }
  // If chord is placed at or before beat 0 of the measure, attach to beat 0
  if (beatIdx === 0) {
    const firstChord = measure.chords.find((c) => c.tick <= beat.start_tick);
    if (firstChord) return firstChord.label;
  }
  return null;
}

function formatBeatEffects(
  beat: ScoreBeat,
  dotted: boolean,
  tupletNumerator: number | null,
  chordLabel: string | null,
  hasTap: boolean
): string {
  const effects: string[] = [];
  if (dotted) {
    effects.push('d');
  }
  if (tupletNumerator && tupletNumerator > 1) {
    effects.push(`tu ${tupletNumerator}`);
  }
  if (hasTap) {
    effects.push('tt');
  }
  if (chordLabel) {
    effects.push(`ch "${escapeAlphaTexString(chordLabel)}"`);
  }
  if (beat.strum_direction === 'down') {
    effects.push('ad');
  } else if (beat.strum_direction === 'up') {
    effects.push('au');
  }

  return effects.length > 0 ? `{${effects.join(' ')}}` : '';
}

function appendTrackSetupAndMeasures(
  lines: string[],
  score: GuitarScore,
  showChords: boolean,
  songBpm: number
): void {
  const setup = score.setup;
  // GM instrument: 25 = Acoustic Guitar (steel), 27 = Electric Guitar (clean)
  lines.push(`\\instrument ${setup.is_acoustic ? 25 : 27}`);

  const tuningPitches = (setup.open_strings_midi?.length === 6
    ? setup.open_strings_midi
    : [64, 59, 55, 50, 45, 40]
  ).map(midiToAlphaTexPitch);
  lines.push(`\\tuning ${tuningPitches.join(' ')}`);

  if (setup.capo_fret > 0) {
    lines.push(`\\capo ${Math.min(12, Math.round(setup.capo_fret))}`);
  }

  lines.push('.');

  const measures = score.measures ?? [];
  if (measures.length === 0) {
    const [num, den] = score.time_signature ?? [4, 4];
    lines.push(`\\ts ${num} ${den} r.1 |`);
    return;
  }

  let prevNum = -1;
  let prevDen = -1;
  let prevBpm = songBpm;

  const measureStrings: string[] = [];

  for (const measure of measures) {
    const tokens: string[] = [];

    const num = measure.numerator || score.time_signature?.[0] || 4;
    const den = measure.denominator || score.time_signature?.[1] || 4;
    if (num !== prevNum || den !== prevDen) {
      tokens.push(`\\ts ${num} ${den}`);
      prevNum = num;
      prevDen = den;
    }

    const measureBpm = Math.round(measure.bpm || songBpm);
    if (Math.abs(measureBpm - prevBpm) >= 2) {
      tokens.push(`\\tempo ${measureBpm}`);
      prevBpm = measureBpm;
    }

    const beats = measure.beats ?? [];
    if (beats.length === 0) {
      const firstChord = showChords && measure.chords?.[0]?.label ? measure.chords[0].label : null;
      const fx = firstChord ? `{ch "${escapeAlphaTexString(firstChord)}"}` : '';
      tokens.push(`r.1${fx}`);
    } else {
      for (let bIdx = 0; bIdx < beats.length; bIdx += 1) {
        const beat = beats[bIdx];
        const { denominator, dotted, tupletNumerator } = resolveAlphaTexDuration(beat, score.ppq);
        const chordLabel = showChords ? findChordLabelForBeat(measure, beat, bIdx) : null;

        if (beat.is_rest || !beat.notes || beat.notes.length === 0) {
          const restFx = formatBeatEffects(beat, dotted, tupletNumerator, chordLabel, false);
          tokens.push(`r.${denominator}${restFx}`);
          continue;
        }

        // Deduplicate strings within a single beat (AlphaTab requires unique strings per chord)
        const byString = new Map<number, TabNote>();
        for (const n of beat.notes) {
          if (!byString.has(n.string_number)) {
            byString.set(n.string_number, n);
          }
        }
        const uniqueNotes = Array.from(byString.values()).sort(
          (a, b) => b.string_number - a.string_number
        );
        const hasTap = uniqueNotes.some((n) => n.articulations?.includes('tap'));
        const beatFx = formatBeatEffects(beat, dotted, tupletNumerator, chordLabel, hasTap);

        const nextBeat = beats[bIdx + 1];
        const nextBeatStrings = new Set<number>(
          nextBeat && !nextBeat.is_rest ? nextBeat.notes.map((n) => n.string_number) : []
        );

        if (uniqueNotes.length === 1) {
          tokens.push(`${formatSingleNoteToken(uniqueNotes[0], nextBeatStrings)}.${denominator}${beatFx}`);
        } else {
          const chordBody = uniqueNotes
            .map((n) => formatSingleNoteToken(n, nextBeatStrings))
            .join(' ');
          tokens.push(`(${chordBody}).${denominator}${beatFx}`);
        }
      }
    }

    measureStrings.push(`${tokens.join(' ')} |`);
  }

  lines.push(measureStrings.join('\n'));
}

/**
 * Converts Tab Studio's canonical `GuitarScore` JSON into clean, valid alphaTex
 * consumable by `@coderline/alphatab`.
 */
export function guitarScoreToAlphaTex(
  score: GuitarScore,
  options: AlphaTexOptions = {}
): string {
  const lines: string[] = [];
  const title = escapeAlphaTexString(options.title || 'Untitled Tab');
  const artist = escapeAlphaTexString(options.artist || '');
  const bpm = Math.max(20, Math.min(360, Math.round(score.bpm || 120)));
  const showChords = options.showChords ?? true;

  lines.push(`\\title "${title}"`);
  if (artist) {
    lines.push(`\\artist "${artist}"`);
  }
  lines.push(`\\tempo ${bpm}`);

  appendTrackSetupAndMeasures(lines, score, showChords, bpm);
  return lines.join('\n');
}

/**
 * Converts multiple `ScoreTrack` entries (e.g. Lead Guitar + Rhythm Guitar) into
 * a multi-track alphaTex document for dual-staff AlphaTab rendering.
 */
export function multiTrackScoresToAlphaTex(
  tracks: ScoreTrack[],
  options: AlphaTexOptions = {}
): string {
  if (!tracks || tracks.length === 0) return '';
  if (tracks.length === 1) {
    return guitarScoreToAlphaTex(tracks[0].score, options);
  }

  const lines: string[] = [];
  const title = escapeAlphaTexString(options.title || 'Untitled Tab');
  const artist = escapeAlphaTexString(options.artist || '');
  const baseBpm = Math.max(20, Math.min(360, Math.round(tracks[0].score.bpm || 120)));
  const showChords = options.showChords ?? true;

  lines.push(`\\title "${title}"`);
  if (artist) {
    lines.push(`\\artist "${artist}"`);
  }
  lines.push(`\\tempo ${baseBpm}`);

  tracks.forEach((track, idx) => {
    const trackName = escapeAlphaTexString(track.name || `Track ${idx + 1}`);
    lines.push(`\\track "${trackName}"`);
    appendTrackSetupAndMeasures(lines, track.score, showChords && idx === 0, baseBpm);
  });

  return lines.join('\n');
}
