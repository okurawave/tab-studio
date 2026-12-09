import * as alphaTab from '@coderline/alphatab';
import { describe, expect, it } from 'vitest';
import { PPQ, type GuitarScore } from '../../types/api';
import { guitarScoreToAlphaTex, resolveAlphaTexDuration } from '../alphaTabAdapter';

function makeSampleScore(): GuitarScore {
  return {
    ppq: PPQ,
    bpm: 118,
    time_signature: [4, 4],
    tempo_multiplier: 1.0,
    beat_offset: 0,
    setup: {
      tuning_name: 'Standard',
      open_strings_midi: [64, 59, 55, 50, 45, 40],
      capo_fret: 2,
      is_acoustic: true,
      fingering_mode: 'ergonomic',
    },
    beat_anchors: [
      { tick: 0, time_ms: 0 },
      { tick: 960, time_ms: 508.5 },
      { tick: 1920, time_ms: 1017 },
      { tick: 3840, time_ms: 2034 },
    ],
    measures: [
      {
        index: 0,
        start_tick: 0,
        numerator: 4,
        denominator: 4,
        bpm: 118,
        chords: [{ tick: 0, label: 'Em7', root_pc: 4, quality: 'm7', confidence: 0.92 }],
        beats: [
          {
            beat_id: 'b0',
            start_tick: 0,
            duration_tick: 960,
            tuplet: null,
            dotted: false,
            is_rest: false,
            strum_direction: 'down',
            notes: [
              {
                note_id: 'n1',
                pitch_midi: 42,
                string_number: 6,
                fret: 0,
                velocity: 95,
                confidence: 0.9,
                tied_from_prev: false,
                articulations: [],
                user_locked: false,
              },
              {
                note_id: 'n2',
                pitch_midi: 49,
                string_number: 5,
                fret: 2,
                velocity: 92,
                confidence: 0.88,
                tied_from_prev: false,
                articulations: [],
                user_locked: false,
              },
            ],
          },
          {
            beat_id: 'b1',
            start_tick: 960,
            duration_tick: 480,
            tuplet: null,
            dotted: false,
            is_rest: false,
            strum_direction: null,
            notes: [
              {
                note_id: 'n3',
                pitch_midi: 66,
                string_number: 1,
                fret: 0,
                velocity: 88,
                confidence: 0.85,
                tied_from_prev: false,
                articulations: ['hammer_on'],
                user_locked: false,
              },
            ],
          },
          {
            beat_id: 'b2',
            start_tick: 1440,
            duration_tick: 480,
            tuplet: null,
            dotted: false,
            is_rest: false,
            strum_direction: null,
            notes: [
              {
                note_id: 'n4',
                pitch_midi: 68,
                string_number: 1,
                fret: 2,
                velocity: 85,
                confidence: 0.84,
                tied_from_prev: false,
                articulations: ['slide'],
                user_locked: false,
              },
            ],
          },
          {
            beat_id: 'b3',
            start_tick: 1920,
            duration_tick: 480,
            tuplet: null,
            dotted: false,
            is_rest: false,
            strum_direction: null,
            notes: [
              {
                note_id: 'n5',
                pitch_midi: 52,
                string_number: 4,
                fret: 0,
                velocity: 70,
                confidence: 0.78,
                tied_from_prev: false,
                articulations: ['dead_note'],
                user_locked: false,
              },
            ],
          },
          {
            beat_id: 'b4',
            start_tick: 2400,
            duration_tick: 1440,
            tuplet: null,
            dotted: true,
            is_rest: true,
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
        bpm: 118,
        chords: [{ tick: 3840, label: 'G', root_pc: 7, quality: 'maj', confidence: 0.91 }],
        beats: [
          {
            beat_id: 'b5',
            start_tick: 3840,
            duration_tick: 320,
            tuplet: [3, 2],
            dotted: false,
            is_rest: false,
            strum_direction: null,
            notes: [
              {
                note_id: 'n6',
                pitch_midi: 57,
                string_number: 3,
                fret: 0,
                velocity: 90,
                confidence: 0.9,
                tied_from_prev: false,
                articulations: [],
                user_locked: false,
              },
            ],
          },
          {
            beat_id: 'b6',
            start_tick: 4160,
            duration_tick: 320,
            tuplet: [3, 2],
            dotted: false,
            is_rest: false,
            strum_direction: null,
            notes: [
              {
                note_id: 'n7',
                pitch_midi: 59,
                string_number: 3,
                fret: 2,
                velocity: 90,
                confidence: 0.9,
                tied_from_prev: false,
                articulations: [],
                user_locked: false,
              },
            ],
          },
          {
            beat_id: 'b7',
            start_tick: 4480,
            duration_tick: 320,
            tuplet: [3, 2],
            dotted: false,
            is_rest: false,
            strum_direction: null,
            notes: [
              {
                note_id: 'n8',
                pitch_midi: 61,
                string_number: 2,
                fret: 0,
                velocity: 90,
                confidence: 0.9,
                tied_from_prev: false,
                articulations: [],
                user_locked: false,
              },
            ],
          },
          {
            beat_id: 'b8',
            start_tick: 4800,
            duration_tick: 960,
            tuplet: null,
            dotted: false,
            is_rest: false,
            strum_direction: null,
            notes: [
              {
                note_id: 'n9',
                pitch_midi: 61,
                string_number: 2,
                fret: 0,
                velocity: 90,
                confidence: 0.9,
                tied_from_prev: true,
                articulations: [],
                user_locked: false,
              },
            ],
          },
        ],
      },
    ],
  };
}

describe('alphaTabAdapter', () => {
  it('resolves standard, dotted, and triplet durations accurately', () => {
    expect(
      resolveAlphaTexDuration({
        beat_id: 'q',
        start_tick: 0,
        duration_tick: 960,
        tuplet: null,
        dotted: false,
        is_rest: false,
        strum_direction: null,
        notes: [],
      })
    ).toEqual({ denominator: 4, dotted: false, tupletNumerator: null });

    expect(
      resolveAlphaTexDuration({
        beat_id: 'dq',
        start_tick: 0,
        duration_tick: 1440,
        tuplet: null,
        dotted: true,
        is_rest: false,
        strum_direction: null,
        notes: [],
      })
    ).toEqual({ denominator: 4, dotted: true, tupletNumerator: null });

    expect(
      resolveAlphaTexDuration({
        beat_id: 't8',
        start_tick: 0,
        duration_tick: 320,
        tuplet: [3, 2],
        dotted: false,
        is_rest: false,
        strum_direction: null,
        notes: [],
      })
    ).toEqual({ denominator: 8, dotted: false, tupletNumerator: 3 });
  });

  it('generates valid alphaTex parsed cleanly by AlphaTab AlphaTexImporter', () => {
    const score = makeSampleScore();
    const tex = guitarScoreToAlphaTex(score, { title: 'Demo Acoustic', artist: 'Tab Studio' });

    expect(tex).toContain('\\capo 2');
    expect(tex).toContain('\\tuning E4 B3 G3 D3 A2 E2');
    expect(tex).toContain('ch "Em7"');
    expect(tex).toContain('tu 3');

    const importer = new alphaTab.importer.AlphaTexImporter();
    importer.initFromString(tex, new alphaTab.Settings());
    const parsed = importer.readScore();

    expect(parsed.tracks.length).toBe(1);
    expect(parsed.masterBars.length).toBe(2);
    expect(parsed.tracks[0].staves[0].capo).toBe(2);

    const bar0Beats = parsed.tracks[0].staves[0].bars[0].voices[0].beats;
    expect(bar0Beats.length).toBe(5);
    expect(bar0Beats[0].notes.length).toBe(2);
    expect(bar0Beats[0].chordId).toBeTruthy();
    expect(bar0Beats[1].notes[0].isHammerPullOrigin).toBe(true);
    expect(bar0Beats[2].notes[0].slideOutType).not.toBe(alphaTab.model.SlideOutType.None);
    expect(bar0Beats[3].notes[0].isDead).toBe(true);
    expect(bar0Beats[4].isRest).toBe(true);
    expect(bar0Beats[4].dots).toBe(1);

    const bar1Beats = parsed.tracks[0].staves[0].bars[1].voices[0].beats;
    expect(bar1Beats[0].tupletNumerator).toBe(3);
    expect(bar1Beats[3].notes[0].isTieDestination).toBe(true);
  });
});
