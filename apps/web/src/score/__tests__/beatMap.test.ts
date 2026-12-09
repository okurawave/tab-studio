import { describe, expect, it } from 'vitest';
import { PPQ, type BeatAnchor, type GuitarScore } from '../../types/api';
import {
  findPlaybackLocation,
  formatTimeMs,
  getMeasureTimeRangeMs,
  msToTick,
  tickToMs,
} from '../beatMap';
import { getSamePitchPositions } from '../fingeringUtils';

describe('beatMap interpolation', () => {
  const rubatoAnchors: BeatAnchor[] = [
    { tick: 0, time_ms: 0 },
    { tick: 960, time_ms: 500 }, // 120 BPM
    { tick: 1920, time_ms: 1100 }, // slows down to 100 BPM (600ms/beat)
    { tick: 3840, time_ms: 2100 }, // speeds back up to 120 BPM (500ms/beat)
  ];

  it('interpolates tickToMs and msToTick accurately across tempo changes', () => {
    expect(tickToMs(480, rubatoAnchors)).toBeCloseTo(250, 4);
    expect(tickToMs(1440, rubatoAnchors)).toBeCloseTo(800, 4);
    expect(tickToMs(2880, rubatoAnchors)).toBeCloseTo(1600, 4);

    // Round-trip inverse check
    for (const ms of [0, 250, 500, 800, 1100, 1600, 2100, 2600]) {
      const tick = msToTick(ms, rubatoAnchors);
      expect(tickToMs(tick, rubatoAnchors)).toBeCloseTo(ms, 3);
    }
  });

  it('falls back cleanly to constant BPM when beat_anchors is empty', () => {
    expect(tickToMs(960, [], 120, PPQ)).toBeCloseTo(500, 4);
    expect(msToTick(1000, [], 120, PPQ)).toBeCloseTo(1920, 4);
  });

  it('computes measure time ranges and playback location accurately', () => {
    const score: GuitarScore = {
      ppq: PPQ,
      bpm: 120,
      time_signature: [4, 4],
      tempo_multiplier: 1,
      beat_offset: 0,
      setup: {
        tuning_name: 'Standard',
        open_strings_midi: [64, 59, 55, 50, 45, 40],
        capo_fret: 0,
        is_acoustic: false,
        fingering_mode: 'standard',
      },
      beat_anchors: rubatoAnchors,
      measures: [
        {
          index: 0,
          start_tick: 0,
          numerator: 4,
          denominator: 4,
          bpm: 120,
          chords: [],
          beats: [
            {
              beat_id: 'b0',
              start_tick: 0,
              duration_tick: 960,
              tuplet: null,
              dotted: false,
              is_rest: false,
              strum_direction: null,
              notes: [],
            },
            {
              beat_id: 'b1',
              start_tick: 960,
              duration_tick: 960,
              tuplet: null,
              dotted: false,
              is_rest: false,
              strum_direction: null,
              notes: [],
            },
          ],
        },
        {
          index: 1,
          start_tick: 3840,
          numerator: 4,
          denominator: 4,
          bpm: 120,
          chords: [],
          beats: [],
        },
      ],
    };

    const m0 = getMeasureTimeRangeMs(score, 0);
    expect(m0.startMs).toBeCloseTo(0, 3);
    expect(m0.endMs).toBeCloseTo(2100, 3);

    const loc = findPlaybackLocation(score, 800);
    expect(loc.measureIndex).toBe(0);
    expect(loc.beatId).toBe('b1');
    expect(loc.progressInMeasure).toBeCloseTo(1440 / 3840, 3);

    expect(formatTimeMs(65_000)).toBe('1:05');
  });

  it('finds all valid same-pitch guitar neck positions respecting capo', () => {
    // High E4 (MIDI 64) in Standard tuning with Capo 0 -> 1st str 0f, 2nd str 5f, 3rd str 9f, 4th str 14f, 5th str 19f, 6th str 24f
    const positions = getSamePitchPositions(
      { pitch_midi: 64, string_number: 1 },
      { open_strings_midi: [64, 59, 55, 50, 45, 40], capo_fret: 0 }
    );
    expect(positions.map((p) => p.label)).toEqual([
      '1弦 0f',
      '2弦 5f',
      '3弦 9f',
      '4弦 14f',
      '5弦 19f',
      '6弦 24f',
    ]);
    expect(positions[0].isCurrent).toBe(true);

    // With Capo 2, E4 (MIDI 64) is below 1st string open (F#4=66), so starts on 2nd string 3f
    const capoPositions = getSamePitchPositions(
      { pitch_midi: 64, string_number: 2 },
      { open_strings_midi: [64, 59, 55, 50, 45, 40], capo_fret: 2 }
    );
    expect(capoPositions[0]).toMatchObject({ string_number: 2, fret: 3, isCurrent: true });
    expect(capoPositions[1]).toMatchObject({ string_number: 3, fret: 7, isCurrent: false });
  });
});
