import type { AudioStem, PracticeState, Project, Track } from '../types/domain';
import { bpmAtMs, midiToFrequency } from '../utils/music';
import { recallStemBuffer } from './bufferCache';
import { createPluckBuffer, hashSeed } from './TabSynth';

export interface EngineBinding {
  getProject: () => Project | null;
  getPlayhead: () => number;
  onTime: (ms: number) => void;
  onPlaying: (playing: boolean) => void;
}

interface ScheduledVoice {
  stop: () => void;
}

function requestFrame(callback: FrameRequestCallback): number {
  if (typeof requestAnimationFrame === 'function') {
    return requestAnimationFrame(callback);
  }
  return setTimeout(() => callback(performance.now()), 16) as unknown as number;
}

function cancelFrame(handle: number): void {
  if (typeof cancelAnimationFrame === 'function') {
    cancelAnimationFrame(handle);
    return;
  }
  clearTimeout(handle);
}

function stemAudible(stemId: string, practice: PracticeState): boolean {
  const mix = practice.stemMix;
  const entry = mix[stemId] ?? { gain: 1, muted: false, solo: false };
  if (entry.muted) {
    return false;
  }
  const anySolo = Object.values(mix).some((item) => item.solo);
  return !anySolo || entry.solo;
}

export class AudioEngine {
  private binding: EngineBinding | null = null;
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private stemGains = new Map<string, GainNode>();
  private tabGain: GainNode | null = null;
  private voices: ScheduledVoice[] = [];
  private video: HTMLVideoElement | null = null;
  private playing = false;
  private frame = 0;
  private anchorProjectMs = 0;
  private anchorClockSec = 0;
  private rate = 1;
  private transpose = 0;
  private loopGeneration = 0;
  private scheduledNotes = new Set<string>();
  private grainCursor = new Map<string, number>();
  private metronomeUntilMs = 0;
  private countInEndsAt: number | null = null;
  private audioArmed = false;
  private lastEmit = 0;

  bind(binding: EngineBinding): void {
    this.binding = binding;
  }

  attachVideo(video: HTMLVideoElement | null): void {
    this.video = video;
    if (video) {
      video.muted = true;
    }
  }

  peekContext(): AudioContext | null {
    return this.ensureContext();
  }

  play(): void {
    const project = this.binding?.getProject() ?? null;
    if (!project) {
      return;
    }
    const context = this.ensureContext();
    if (context) {
      void context.resume().catch(() => undefined);
    }
    this.playing = true;
    this.capturePractice(project.practiceState);
    this.anchorProjectMs = this.binding?.getPlayhead() ?? this.anchorProjectMs;
    this.anchorClockSec = this.clock();
    this.loopGeneration += 1;
    this.scheduledNotes.clear();
    this.grainCursor.clear();
    this.metronomeUntilMs = this.anchorProjectMs;
    this.stopVoices();
    const countIn = project.practiceState.countInBeats;
    if (countIn > 0) {
      this.audioArmed = false;
      this.armCountIn(project, this.anchorProjectMs, countIn);
    } else {
      this.audioArmed = true;
      this.countInEndsAt = null;
      this.rebuildGains(project);
      this.refill(project, this.anchorProjectMs);
    }
    this.binding?.onPlaying(true);
    this.pump();
  }

  pause(): void {
    this.playing = false;
    this.countInEndsAt = null;
    this.audioArmed = false;
    cancelFrame(this.frame);
    this.stopVoices();
    this.syncVideo(this.anchorProjectMs, false);
    this.binding?.onPlaying(false);
  }

  stop(): void {
    this.pause();
    this.anchorProjectMs = 0;
    this.binding?.onTime(0);
  }

  seek(ms: number): void {
    const project = this.binding?.getProject() ?? null;
    const duration = project?.mediaAsset.durationMs ?? ms;
    const next = Math.max(0, Math.min(duration, ms));
    this.anchorProjectMs = next;
    this.anchorClockSec = this.clock();
    this.loopGeneration += 1;
    this.scheduledNotes.clear();
    this.grainCursor.clear();
    this.metronomeUntilMs = next;
    this.binding?.onTime(next);
    if (!this.playing || !project) {
      this.syncVideo(next, false);
      return;
    }
    this.stopVoices();
    if (this.audioArmed) {
      this.rebuildGains(project);
      this.refill(project, next);
    }
    this.syncVideo(next, true);
  }

  dispose(): void {
    this.pause();
    const context = this.context;
    this.context = null;
    this.master = null;
    this.tabGain = null;
    this.stemGains.clear();
    if (context) {
      void context.close().catch(() => undefined);
    }
  }

  private capturePractice(practice: PracticeState): void {
    this.rate = practice.playbackRate > 0 ? practice.playbackRate : 1;
    this.transpose = practice.transposeSemitones;
  }

  private adoptPractice(project: Project, now: number): void {
    const nextRate = project.practiceState.playbackRate > 0 ? project.practiceState.playbackRate : 1;
    const nextTranspose = project.practiceState.transposeSemitones;
    if (nextRate === this.rate && nextTranspose === this.transpose) {
      return;
    }
    const projectMs = this.audioArmed ? this.projectMsAt(now) : this.anchorProjectMs;
    this.anchorProjectMs = projectMs;
    this.anchorClockSec = now;
    this.rate = nextRate;
    this.transpose = nextTranspose;
    this.loopGeneration += 1;
    this.scheduledNotes.clear();
    this.grainCursor.clear();
    this.metronomeUntilMs = projectMs;
    this.stopVoices();
    if (this.audioArmed) {
      this.rebuildGains(project);
      this.refill(project, projectMs);
    }
  }

  private ensureContext(): AudioContext | null {
    if (this.context && this.context.state !== 'closed') {
      return this.context;
    }
    const Ctx = window.AudioContext ?? (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctx) {
      return null;
    }
    try {
      this.context = new Ctx();
      this.master = this.context.createGain();
      this.master.gain.value = 0.9;
      this.master.connect(this.context.destination);
      this.tabGain = this.context.createGain();
      this.tabGain.connect(this.master);
      return this.context;
    } catch {
      this.context = null;
      return null;
    }
  }

  private clock(): number {
    return performance.now() / 1000;
  }

  private audioTime(transportSec: number): number | null {
    const context = this.context;
    if (!context || context.state !== 'running') {
      return null;
    }
    return context.currentTime + (transportSec - this.clock());
  }

  private projectMsAt(clockSec: number): number {
    return this.anchorProjectMs + (clockSec - this.anchorClockSec) * 1000 * this.rate;
  }

  private clockForProjectMs(ms: number): number {
    return this.anchorClockSec + (ms - this.anchorProjectMs) / 1000 / Math.max(0.05, this.rate);
  }

  private pump = (): void => {
    if (!this.playing) {
      return;
    }
    const project = this.binding?.getProject() ?? null;
    if (!project) {
      this.pause();
      return;
    }
    const now = this.clock();
    this.adoptPractice(project, now);
    if (this.countInEndsAt !== null && now >= this.countInEndsAt) {
      this.countInEndsAt = null;
      this.audioArmed = true;
      this.anchorClockSec = now;
      this.anchorProjectMs = this.binding ? this.anchorProjectMs : 0;
      this.metronomeUntilMs = this.anchorProjectMs;
      this.rebuildGains(project);
      this.refill(project, this.anchorProjectMs);
    }
    if (this.audioArmed) {
      let projectMs = this.projectMsAt(now);
      const practice = project.practiceState;
      const loopReady = practice.loopEnabled && practice.loopEndMs > practice.loopStartMs + 20;
      if (loopReady && projectMs >= practice.loopEndMs) {
        const restartAt = practice.loopStartMs;
        if (practice.countInBeats > 0) {
          this.anchorProjectMs = restartAt;
          this.audioArmed = false;
          this.stopVoices();
          this.armCountIn(project, restartAt, practice.countInBeats);
          this.binding?.onTime(restartAt);
        } else {
          this.seek(restartAt);
        }
        this.frame = requestFrame(this.pump);
        return;
      }
      if (projectMs >= project.mediaAsset.durationMs) {
        this.binding?.onTime(project.mediaAsset.durationMs);
        this.pause();
        return;
      }
      if (now - this.lastEmit > 0.03) {
        this.lastEmit = now;
        this.binding?.onTime(projectMs);
      }
      this.applyMix(project);
      this.refill(project, projectMs);
      this.syncVideo(projectMs, true);
    } else {
      this.syncVideo(this.anchorProjectMs, false);
    }
    this.frame = requestFrame(this.pump);
  };

  private armCountIn(project: Project, startMs: number, beats: number): void {
    const bpm = bpmAtMs(project.timelineSync, startMs);
    const beatSec = 60 / bpm / Math.max(0.05, this.rate);
    const start = this.clock();
    for (let index = 0; index < beats; index += 1) {
      const accent = index % Math.max(1, project.timelineSync.timeSignatureMap[0]?.numerator ?? 4) === 0;
      this.blip(start + index * beatSec, accent ? 1760 : 1180, accent ? 0.2 : 0.11);
    }
    this.countInEndsAt = start + beats * beatSec;
  }

  private rebuildGains(project: Project): void {
    const context = this.context;
    const master = this.master;
    if (!context || !master) {
      return;
    }
    if (!this.tabGain) {
      this.tabGain = context.createGain();
      this.tabGain.connect(master);
    }
    for (const stem of project.stems) {
      if (this.stemGains.has(stem.stemId)) {
        continue;
      }
      const gain = context.createGain();
      gain.connect(master);
      this.stemGains.set(stem.stemId, gain);
    }
    this.applyMix(project);
  }

  private applyMix(project: Project): void {
    const practice = project.practiceState;
    for (const stem of project.stems) {
      const gain = this.stemGains.get(stem.stemId);
      const entry = practice.stemMix[stem.stemId];
      if (!gain || !entry) {
        continue;
      }
      gain.gain.value = stemAudible(stem.stemId, practice) ? entry.gain : 0;
    }
    if (this.tabGain) {
      this.tabGain.gain.value = practice.tabSynthMuted ? 0 : practice.tabSynthGain;
    }
  }

  private refill(project: Project, projectMs: number): void {
    const horizon = projectMs + 450;
    this.scheduleMetronome(project, projectMs, horizon);
    this.scheduleTab(project, projectMs, horizon);
    this.scheduleStems(project, projectMs, horizon);
  }

  private scheduleMetronome(project: Project, projectMs: number, horizon: number): void {
    if (!project.practiceState.metronomeEnabled || !this.context) {
      this.metronomeUntilMs = horizon;
      return;
    }
    const signature = project.timelineSync.timeSignatureMap[0]?.numerator ?? 4;
    let cursor = Math.max(this.metronomeUntilMs, projectMs);
    const bpm = bpmAtMs(project.timelineSync, cursor);
    const beatMs = 60000 / bpm;
    if (cursor === projectMs) {
      cursor = Math.ceil(projectMs / beatMs) * beatMs;
    }
    while (cursor < horizon) {
      const beatIndex = Math.round(cursor / beatMs);
      this.blip(this.clockForProjectMs(cursor), beatIndex % signature === 0 ? 1760 : 1120, beatIndex % signature === 0 ? 0.16 : 0.08);
      cursor += beatMs;
    }
    this.metronomeUntilMs = cursor;
  }

  private scheduleTab(project: Project, projectMs: number, horizon: number): void {
    const context = this.context;
    const tabGain = this.tabGain;
    if (!context || !tabGain || project.practiceState.tabSynthMuted) {
      return;
    }
    for (const track of project.tracks) {
      this.scheduleTrackNotes(context, tabGain, track, projectMs, horizon);
    }
  }

  private scheduleTrackNotes(
    context: AudioContext,
    destination: AudioNode,
    track: Track,
    projectMs: number,
    horizon: number,
  ): void {
    const brightness = track.instrumentProfile.instrumentKind === 'Bass' ? 0.28 : 0.74;
    for (const event of track.events) {
      if (event.pitchMidi === null) {
        continue;
      }
      if (event.onsetMs < projectMs - 30 || event.onsetMs > horizon) {
        continue;
      }
      const key = `${this.loopGeneration}:${event.eventId}`;
      if (this.scheduledNotes.has(key)) {
        continue;
      }
      const whenTransport = this.clockForProjectMs(event.onsetMs);
      if (whenTransport < this.clock() - 0.08) {
        this.scheduledNotes.add(key);
        continue;
      }
      const when = this.audioTime(whenTransport);
      if (when === null) {
        continue;
      }
      this.scheduledNotes.add(key);
      const buffer = createPluckBuffer(context, {
        frequency: midiToFrequency(event.pitchMidi + this.transpose),
        sampleRate: context.sampleRate,
        durationSec: Math.min(2.5, Math.max(0.08, event.durationMs / 1000 / Math.max(0.05, this.rate))),
        velocity: event.velocity,
        brightness,
        seed: hashSeed(event.eventId),
      });
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(destination);
      source.start(Math.max(when, context.currentTime));
      this.voices.push({
        stop: () => {
          try {
            source.stop();
          } catch {
            // Already stopped.
          }
        },
      });
    }
  }

  private scheduleStems(project: Project, projectMs: number, horizon: number): void {
    const context = this.context;
    if (!context) {
      return;
    }
    const direct = Math.abs(this.rate - 1) < 0.001 && this.transpose === 0;
    for (const stem of project.stems) {
      const buffer = recallStemBuffer(stem.stemId);
      const gain = this.stemGains.get(stem.stemId);
      if (!buffer || !gain || !stemAudible(stem.stemId, project.practiceState)) {
        continue;
      }
      if (direct) {
        this.scheduleDirectStem(context, gain, stem, buffer, projectMs);
      } else {
        this.scheduleGrains(context, gain, stem, buffer, projectMs, horizon);
      }
    }
  }

  private scheduleDirectStem(
    context: AudioContext,
    gain: GainNode,
    stem: AudioStem,
    buffer: AudioBuffer,
    projectMs: number,
  ): void {
    const key = `${this.loopGeneration}:stem:${stem.stemId}`;
    if (this.scheduledNotes.has(key)) {
      return;
    }
    if (context.state !== 'running') {
      return;
    }
    this.scheduledNotes.add(key);
    const offset = Math.max(0, projectMs / 1000 + stem.timeOffsetMs / 1000);
    if (offset >= buffer.duration) {
      return;
    }
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(gain);
    source.start(context.currentTime, offset);
    this.voices.push({
      stop: () => {
        try {
          source.stop();
        } catch {
          // Already stopped.
        }
      },
    });
  }

  private scheduleGrains(
    context: AudioContext,
    gain: GainNode,
    stem: AudioStem,
    buffer: AudioBuffer,
    projectMs: number,
    horizon: number,
  ): void {
    const pitchRatio = 2 ** (this.transpose / 12);
    const grainSec = 0.08;
    const sourceHop = 0.04 * this.rate;
    let cursor = this.grainCursor.get(stem.stemId) ?? Math.max(0, projectMs / 1000 + stem.timeOffsetMs / 1000);
    const limit = Math.min(buffer.duration, horizon / 1000 + stem.timeOffsetMs / 1000);
    while (cursor < limit) {
      const projectTime = (cursor - stem.timeOffsetMs / 1000) * 1000;
      const whenTransport = this.clockForProjectMs(projectTime);
      const when = this.audioTime(whenTransport);
      if (when === null) {
        this.grainCursor.set(stem.stemId, cursor);
        return;
      }
      if (when > context.currentTime - 0.02) {
        const source = context.createBufferSource();
        const grainGain = context.createGain();
        source.buffer = buffer;
        source.playbackRate.value = pitchRatio;
        const sounding = grainSec / pitchRatio;
        grainGain.gain.setValueAtTime(0.0001, when);
        grainGain.gain.linearRampToValueAtTime(1, when + 0.008);
        grainGain.gain.linearRampToValueAtTime(0.0001, when + sounding);
        source.connect(grainGain);
        grainGain.connect(gain);
        try {
          source.start(Math.max(when, context.currentTime), cursor, grainSec);
          source.stop(Math.max(when, context.currentTime) + sounding + 0.02);
        } catch {
          // Ignore grains that fall outside the buffer.
        }
        this.voices.push({
          stop: () => {
            try {
              source.stop();
            } catch {
              // Already stopped.
            }
          },
        });
      }
      cursor += sourceHop;
    }
    this.grainCursor.set(stem.stemId, cursor);
  }

  private blip(transportWhen: number, frequency: number, amount: number): void {
    const context = this.context;
    const master = this.master;
    const when = this.audioTime(transportWhen);
    if (!context || !master || when === null || when < context.currentTime - 0.05) {
      return;
    }
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.type = 'square';
    oscillator.frequency.setValueAtTime(frequency, when);
    gain.gain.setValueAtTime(amount, when);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + 0.045);
    oscillator.connect(gain);
    gain.connect(master);
    oscillator.start(when);
    oscillator.stop(when + 0.05);
    this.voices.push({
      stop: () => {
        try {
          oscillator.stop();
        } catch {
          // Already stopped.
        }
      },
    });
  }

  private stopVoices(): void {
    for (const voice of this.voices) {
      voice.stop();
    }
    this.voices = [];
    this.scheduledNotes.clear();
    this.grainCursor.clear();
  }

  private syncVideo(projectMs: number, playing: boolean): void {
    const video = this.video;
    if (!video) {
      return;
    }
    const target = projectMs / 1000;
    if (Number.isFinite(video.duration) && Math.abs(video.currentTime - target) > 0.12) {
      try {
        video.currentTime = target;
      } catch {
        // The element may not have metadata yet.
      }
    }
    if (video.playbackRate !== this.rate) {
      video.playbackRate = this.rate;
    }
    video.muted = true;
    if (playing && video.paused) {
      void video.play().catch(() => undefined);
    } else if (!playing && !video.paused) {
      video.pause();
    }
  }
}

let engine: AudioEngine | null = null;

export function getAudioEngine(): AudioEngine {
  if (!engine) {
    engine = new AudioEngine();
  }
  return engine;
}
