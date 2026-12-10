import type { GuitarScore, MediaAssets } from '../types/api';
import { getScoreTotalDurationMs, tickToMs } from '../score/beatMap';

export type AudioSourceMode = 'full_mix' | 'backing' | 'guitar' | 'tab_synth';

export interface SyncPlayerState {
  isPlaying: boolean;
  currentTimeMs: number;
  durationMs: number;
  playbackRate: number;
  sourceMode: AudioSourceMode;
  tabSynthMix: number; // 0..1 overlay level when playing audio stems
  loopEnabled: boolean;
  loopStartMs: number;
  loopEndMs: number;
  countInEnabled: boolean;
  isCountingIn: boolean;
  countInBeat: number;
  loadedTracks: Record<'full_mix' | 'guitar' | 'backing', boolean>;
  isLoadingAudio: boolean;
}

type StateListener = (state: SyncPlayerState) => void;

export interface SynthArticulationOptions {
  bendSemitones?: number;
  bendRelease?: boolean;
  isPalmMute?: boolean;
  isVibrato?: boolean;
}

interface ScheduledSynthNote {
  timeMs: number;
  durationMs: number;
  pitchMidi: number;
  velocity: number;
  isDead: boolean;
  bendSemitones: number;
  bendRelease: boolean;
  isPalmMute: boolean;
  isVibrato: boolean;
}

function midiToFreq(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

/**
 * Master synchronized audio engine for Tab Studio:
 * - Plays real WebAudio decoded stems (`full_mix`, `guitar`, `backing`) with instant glitch-free switching.
 * - Built-in plucked-guitar TAB Synth (harmonic Karplus-inspired WebAudio pluck) so users can audibly verify transcriptions
 *   or blend TAB notes on top of original audio (`tabSynthMix`).
 * - Supports playback rate (0.5x - 1.25x), A-B measure looping, optional 4-beat count-in metronome,
 *   and exposes an authoritative master clock (`currentTimeMs`) for AlphaTab cursor & Video PiP drift correction.
 */
export class SyncPlayerEngine {
  private ctx: AudioContext | null = null;
  private buffers: Partial<Record<'full_mix' | 'guitar' | 'backing', AudioBuffer>> = {};
  private sourceNodes: Partial<Record<'full_mix' | 'guitar' | 'backing', AudioBufferSourceNode>> = {};
  private gainNodes: Partial<Record<'full_mix' | 'guitar' | 'backing', GainNode>> = {};
  private masterGain: GainNode | null = null;
  private synthGain: GainNode | null = null;

  private score: GuitarScore | null = null;
  private synthNotes: ScheduledSynthNote[] = [];
  private nextSynthNoteIdx = 0;

  private state: SyncPlayerState = {
    isPlaying: false,
    currentTimeMs: 0,
    durationMs: 0,
    playbackRate: 1.0,
    sourceMode: 'full_mix',
    tabSynthMix: 0,
    loopEnabled: false,
    loopStartMs: 0,
    loopEndMs: 0,
    countInEnabled: false,
    isCountingIn: false,
    countInBeat: 0,
    loadedTracks: {
      full_mix: false,
      guitar: false,
      backing: false,
    },
    isLoadingAudio: false,
  };

  private anchorCtxTime = 0;
  private anchorTrackTimeMs = 0;
  private rafId: number | null = null;
  private countInTimerId: number | null = null;
  private listeners = new Set<StateListener>();
  private loadGeneration = 0;

  subscribe(listener: StateListener): () => void {
    this.listeners.add(listener);
    listener({ ...this.state });
    return () => {
      this.listeners.delete(listener);
    };
  }

  getState(): SyncPlayerState {
    return { ...this.state };
  }

  private emit(): void {
    const snapshot = { ...this.state, loadedTracks: { ...this.state.loadedTracks } };
    this.listeners.forEach((fn) => fn(snapshot));
  }

  private ensureContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return null;

    if (!this.ctx) {
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.92;
      this.masterGain.connect(this.ctx.destination);

      this.synthGain = this.ctx.createGain();
      this.synthGain.gain.value = 0.85;
      this.synthGain.connect(this.masterGain);
    }
    return this.ctx;
  }

  setScore(score: GuitarScore | null): void {
    this.score = score;
    this.rebuildSynthSchedule();
    if (score) {
      const scoreDuration = getScoreTotalDurationMs(score);
      if (scoreDuration > this.state.durationMs) {
        this.state.durationMs = scoreDuration;
        this.emit();
      }
    }
  }

  private rebuildSynthSchedule(): void {
    if (!this.score) {
      this.synthNotes = [];
      this.nextSynthNoteIdx = 0;
      return;
    }

    const notes: ScheduledSynthNote[] = [];
    const { beat_anchors, bpm, ppq, measures } = this.score;

    for (const measure of measures) {
      for (const beat of measure.beats) {
        if (beat.is_rest || beat.notes.length === 0) continue;
        const startMs = tickToMs(beat.start_tick, beat_anchors, bpm, ppq);
        const endMs = tickToMs(beat.start_tick + beat.duration_tick, beat_anchors, bpm, ppq);
        const durMs = Math.max(80, endMs - startMs);

        for (const note of beat.notes) {
          if (note.tied_from_prev) continue;
          const hasBend = note.articulations.includes('bend');
          notes.push({
            timeMs: startMs,
            durationMs: durMs,
            pitchMidi: note.pitch_midi,
            velocity: note.velocity ?? 90,
            isDead: note.articulations.includes('dead_note'),
            bendSemitones: hasBend ? (note.bend_semitones ?? 1.0) : 0,
            bendRelease: hasBend && Boolean(note.bend_release),
            isPalmMute: note.articulations.includes('palm_mute'),
            isVibrato: note.articulations.includes('vibrato'),
          });
        }
      }
    }

    notes.sort((a, b) => a.timeMs - b.timeMs);
    this.synthNotes = notes;
    this.syncSynthCursor(this.state.currentTimeMs);
  }

  private syncSynthCursor(timeMs: number): void {
    let idx = 0;
    while (idx < this.synthNotes.length && this.synthNotes[idx].timeMs < timeMs - 20) {
      idx += 1;
    }
    this.nextSynthNoteIdx = idx;
  }

  async loadProjectAudio(
    projectId: string,
    media: MediaAssets,
    getUrl: (projectId: string, kind: 'full_mix' | 'guitar' | 'backing') => string
  ): Promise<void> {
    this.stop();
    const gen = ++this.loadGeneration;
    this.buffers = {};
    this.state.loadedTracks = { full_mix: false, guitar: false, backing: false };
    this.state.isLoadingAudio = true;
    this.state.durationMs = Math.max(media.duration_ms || 0, this.score ? getScoreTotalDurationMs(this.score) : 0);
    this.emit();

    const ctx = this.ensureContext();
    if (!ctx) {
      this.state.isLoadingAudio = false;
      this.emit();
      return;
    }

    const kinds: Array<'full_mix' | 'guitar' | 'backing'> = [];
    if (media.has_full_mix) kinds.push('full_mix');
    if (media.has_guitar) kinds.push('guitar');
    if (media.has_backing) kinds.push('backing');

    await Promise.all(
      kinds.map(async (kind) => {
        try {
          const res = await fetch(getUrl(projectId, kind));
          if (!res.ok) return;
          const arrayBuf = await res.arrayBuffer();
          const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
          if (gen !== this.loadGeneration) return;
          this.buffers[kind] = decoded;
          this.state.loadedTracks[kind] = true;
          const ms = decoded.duration * 1000;
          if (ms > this.state.durationMs) {
            this.state.durationMs = ms;
          }
          this.emit();
        } catch {
          // Graceful fallback to TAB synth if audio fails to decode
        }
      })
    );

    if (gen !== this.loadGeneration) return;
    this.state.isLoadingAudio = false;
    // If no audio stems loaded, default to tab_synth so play works audibly
    if (
      !this.state.loadedTracks.full_mix &&
      !this.state.loadedTracks.guitar &&
      !this.state.loadedTracks.backing
    ) {
      this.state.sourceMode = 'tab_synth';
    } else if (!this.state.loadedTracks[this.state.sourceMode === 'tab_synth' ? 'full_mix' : this.state.sourceMode]) {
      if (this.state.loadedTracks.full_mix) {
        this.state.sourceMode = 'full_mix';
      }
    }
    this.emit();
  }

  setSourceMode(mode: AudioSourceMode): void {
    this.state.sourceMode = mode;
    this.applyTrackGains();
    this.emit();
  }

  setTabSynthMix(mix: number): void {
    this.state.tabSynthMix = Math.max(0, Math.min(1, mix));
    this.applyTrackGains();
    this.emit();
  }

  setPlaybackRate(rate: number): void {
    const clamped = Math.max(0.5, Math.min(1.5, Math.round(rate * 100) / 100));
    if (clamped === this.state.playbackRate) return;
    const wasPlaying = this.state.isPlaying;
    const nowMs = this.getCurrentTimeMs();
    this.state.playbackRate = clamped;
    if (wasPlaying) {
      this.restartStreamsAt(nowMs);
    }
    this.emit();
  }

  setLoopRange(enabled: boolean, startMs: number, endMs: number): void {
    this.state.loopEnabled = enabled && endMs > startMs;
    this.state.loopStartMs = Math.max(0, startMs);
    this.state.loopEndMs = Math.max(this.state.loopStartMs, endMs);
    this.emit();
  }

  setCountInEnabled(enabled: boolean): void {
    this.state.countInEnabled = enabled;
    this.emit();
  }

  getCurrentTimeMs(): number {
    if (!this.state.isPlaying || !this.ctx) {
      return this.state.currentTimeMs;
    }
    const elapsedSec = Math.max(0, this.ctx.currentTime - this.anchorCtxTime);
    return Math.min(
      this.state.durationMs || Number.MAX_SAFE_INTEGER,
      this.anchorTrackTimeMs + elapsedSec * 1000 * this.state.playbackRate
    );
  }

  seek(timeMs: number): void {
    const clamped = Math.max(0, Math.min(this.state.durationMs || timeMs, timeMs));
    this.state.currentTimeMs = clamped;
    this.syncSynthCursor(clamped);
    if (this.state.isPlaying) {
      this.restartStreamsAt(clamped);
    }
    this.emit();
  }

  async play(): Promise<void> {
    if (this.state.isPlaying || this.state.isCountingIn) return;
    const ctx = this.ensureContext();
    if (ctx && ctx.state === 'suspended') {
      await ctx.resume().catch(() => undefined);
    }

    let startMs = this.state.currentTimeMs;
    if (this.state.loopEnabled && (startMs < this.state.loopStartMs || startMs >= this.state.loopEndMs)) {
      startMs = this.state.loopStartMs;
      this.state.currentTimeMs = startMs;
    } else if (this.state.durationMs > 0 && startMs >= this.state.durationMs - 40) {
      startMs = 0;
      this.state.currentTimeMs = 0;
    }

    if (this.state.countInEnabled) {
      this.runCountInThenStart(startMs);
      return;
    }

    this.beginPlaybackAt(startMs);
  }

  pause(): void {
    this.cancelCountIn();
    if (!this.state.isPlaying) return;
    this.state.currentTimeMs = this.getCurrentTimeMs();
    this.stopSourceNodes();
    this.stopRaf();
    this.state.isPlaying = false;
    this.emit();
  }

  stop(): void {
    this.cancelCountIn();
    this.stopSourceNodes();
    this.stopRaf();
    this.state.isPlaying = false;
    this.state.currentTimeMs = 0;
    this.syncSynthCursor(0);
    this.emit();
  }

  togglePlayPause(): void {
    if (this.state.isPlaying || this.state.isCountingIn) {
      this.pause();
    } else {
      void this.play();
    }
  }

  /**
   * Preview a single guitar note immediately (used when editing frets or shifting strings).
   * Routes directly to `masterGain` so previews stay audible even when `tabSynthMix === 0`.
   */
  previewNote(
    pitchMidi: number,
    isDead = false,
    options?: SynthArticulationOptions
  ): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => undefined);
    }
    this.triggerPluckedGuitarNote(
      ctx,
      ctx.currentTime + 0.005,
      pitchMidi,
      0.55,
      0.7,
      isDead,
      this.masterGain,
      options
    );
  }

  dispose(): void {
    this.stop();
    this.listeners.clear();
    if (this.ctx) {
      void this.ctx.close().catch(() => undefined);
      this.ctx = null;
    }
  }

  private cancelCountIn(): void {
    if (this.countInTimerId !== null) {
      window.clearTimeout(this.countInTimerId);
      this.countInTimerId = null;
    }
    if (this.state.isCountingIn) {
      this.state.isCountingIn = false;
      this.state.countInBeat = 0;
      this.emit();
    }
  }

  private runCountInThenStart(startMs: number): void {
    const bpm = (this.score?.bpm || 120) * this.state.playbackRate;
    const beatMs = Math.max(200, Math.round(60000 / bpm));
    const totalBeats = this.score?.time_signature?.[0] || 4;
    let beat = 1;

    this.state.isCountingIn = true;
    this.state.countInBeat = beat;
    this.emit();
    this.playMetronomeClick(true);

    const tick = () => {
      beat += 1;
      if (beat > totalBeats) {
        this.state.isCountingIn = false;
        this.state.countInBeat = 0;
        this.countInTimerId = null;
        this.beginPlaybackAt(startMs);
        return;
      }
      this.state.countInBeat = beat;
      this.emit();
      this.playMetronomeClick(false);
      this.countInTimerId = window.setTimeout(tick, beatMs);
    };

    this.countInTimerId = window.setTimeout(tick, beatMs);
  }

  private playMetronomeClick(accent: boolean): void {
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(accent ? 1320 : 880, now);
    gain.gain.setValueAtTime(accent ? 0.28 : 0.16, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.055);
    osc.connect(gain);
    gain.connect(this.masterGain);
    osc.start(now);
    osc.stop(now + 0.06);
  }

  private beginPlaybackAt(startMs: number): void {
    this.state.isPlaying = true;
    this.restartStreamsAt(startMs);
    this.startRaf();
    this.emit();
  }

  private restartStreamsAt(startMs: number): void {
    this.stopSourceNodes();
    const ctx = this.ensureContext();
    if (!ctx || !this.masterGain) return;

    const now = ctx.currentTime;
    this.anchorCtxTime = now;
    this.anchorTrackTimeMs = startMs;
    this.syncSynthCursor(startMs);

    const kinds: Array<'full_mix' | 'guitar' | 'backing'> = ['full_mix', 'guitar', 'backing'];
    const offsetSec = Math.max(0, startMs / 1000);

    for (const kind of kinds) {
      const buf = this.buffers[kind];
      if (!buf || offsetSec >= buf.duration) continue;
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.playbackRate.value = this.state.playbackRate;

      const gain = ctx.createGain();
      src.connect(gain);
      gain.connect(this.masterGain);

      this.sourceNodes[kind] = src;
      this.gainNodes[kind] = gain;
      src.start(now, offsetSec);
    }

    this.applyTrackGains();
  }

  private applyTrackGains(): void {
    const mode = this.state.sourceMode;
    const kinds: Array<'full_mix' | 'guitar' | 'backing'> = ['full_mix', 'guitar', 'backing'];

    for (const kind of kinds) {
      const gain = this.gainNodes[kind];
      if (!gain) continue;
      let target = 0;
      if (mode === kind) {
        target = 1.0;
      } else if (mode === 'backing' && !this.buffers.backing && kind === 'full_mix') {
        target = 0.25;
      } else if (mode === 'guitar' && !this.buffers.guitar && kind === 'full_mix') {
        target = 0.7;
      }
      if (this.ctx) {
        gain.gain.setTargetAtTime(target, this.ctx.currentTime, 0.015);
      } else {
        gain.gain.value = target;
      }
    }

    if (this.synthGain) {
      const synthLevel = mode === 'tab_synth' ? 0.9 : this.state.tabSynthMix * 0.75;
      if (this.ctx) {
        this.synthGain.gain.setTargetAtTime(synthLevel, this.ctx.currentTime, 0.015);
      } else {
        this.synthGain.gain.value = synthLevel;
      }
    }
  }

  private stopSourceNodes(): void {
    const kinds: Array<'full_mix' | 'guitar' | 'backing'> = ['full_mix', 'guitar', 'backing'];
    for (const kind of kinds) {
      const src = this.sourceNodes[kind];
      if (src) {
        try {
          src.stop();
          src.disconnect();
        } catch {
          // ignore
        }
        delete this.sourceNodes[kind];
      }
      const g = this.gainNodes[kind];
      if (g) {
        try {
          g.disconnect();
        } catch {
          // ignore
        }
        delete this.gainNodes[kind];
      }
    }
  }

  private startRaf(): void {
    this.stopRaf();
    const step = () => {
      if (!this.state.isPlaying) return;
      const nowMs = this.getCurrentTimeMs();

      // Handle A-B loop wraparound
      if (this.state.loopEnabled && nowMs >= this.state.loopEndMs) {
        this.state.currentTimeMs = this.state.loopStartMs;
        this.restartStreamsAt(this.state.loopStartMs);
        this.emit();
        this.rafId = window.requestAnimationFrame(step);
        return;
      }

      // Handle end of song
      if (this.state.durationMs > 0 && nowMs >= this.state.durationMs) {
        this.state.currentTimeMs = this.state.durationMs;
        this.stopSourceNodes();
        this.state.isPlaying = false;
        this.rafId = null;
        this.emit();
        return;
      }

      this.state.currentTimeMs = nowMs;
      this.scheduleUpcomingSynthNotes(nowMs);
      this.emit();
      this.rafId = window.requestAnimationFrame(step);
    };
    this.rafId = window.requestAnimationFrame(step);
  }

  private stopRaf(): void {
    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private scheduleUpcomingSynthNotes(currentTrackMs: number): void {
    const ctx = this.ctx;
    if (!ctx || !this.synthGain) return;
    const shouldPlaySynth = this.state.sourceMode === 'tab_synth' || this.state.tabSynthMix > 0.01;
    const lookaheadMs = 120 * this.state.playbackRate;

    while (this.nextSynthNoteIdx < this.synthNotes.length) {
      const note = this.synthNotes[this.nextSynthNoteIdx];
      if (note.timeMs > currentTrackMs + lookaheadMs) break;
      this.nextSynthNoteIdx += 1;

      if (!shouldPlaySynth) continue;
      const deltaMs = note.timeMs - currentTrackMs;
      if (deltaMs < -50) continue;

      const scheduleAt = ctx.currentTime + Math.max(0, deltaMs / (1000 * this.state.playbackRate));
      const durSec = Math.max(0.08, Math.min(2.2, note.durationMs / (1000 * this.state.playbackRate)));
      const gainLevel = Math.max(0.08, Math.min(0.45, (note.velocity / 127) * 0.36));
      this.triggerPluckedGuitarNote(
        ctx,
        scheduleAt,
        note.pitchMidi,
        gainLevel,
        durSec,
        note.isDead,
        undefined,
        {
          bendSemitones: note.bendSemitones,
          bendRelease: note.bendRelease,
          isPalmMute: note.isPalmMute,
          isVibrato: note.isVibrato,
        }
      );
    }
  }

  /**
   * Warm plucked-guitar voice using dual-harmonic oscillators + resonant lowpass pluck envelope
   * (sounds acoustic/clean electric rather than harsh square beeps).
   */
  private triggerPluckedGuitarNote(
    ctx: AudioContext,
    startTime: number,
    pitchMidi: number,
    amplitude: number,
    durationSec: number,
    isDead: boolean,
    destinationOverride?: AudioNode,
    options?: SynthArticulationOptions
  ): void {
    const destination = destinationOverride ?? this.synthGain ?? this.masterGain;
    if (!destination) return;

    if (isDead) {
      // Short percussive muted string thump
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(140, startTime);
      osc.frequency.exponentialRampToValueAtTime(55, startTime + 0.045);
      gain.gain.setValueAtTime(amplitude * 0.5, startTime);
      gain.gain.exponentialRampToValueAtTime(0.0008, startTime + 0.05);
      osc.connect(gain);
      gain.connect(destination);
      osc.start(startTime);
      osc.stop(startTime + 0.055);
      return;
    }

    const bendSemitones = Math.max(0, options?.bendSemitones ?? 0);
    const bendRelease = Boolean(options?.bendRelease);
    const isPalmMute = Boolean(options?.isPalmMute);
    const isVibrato = Boolean(options?.isVibrato);

    const freq = midiToFreq(pitchMidi);
    const oscFund = ctx.createOscillator();
    const oscHarm = ctx.createOscillator();
    const filter = ctx.createBiquadFilter();
    const env = ctx.createGain();

    oscFund.type = 'sawtooth';
    oscFund.frequency.setValueAtTime(freq, startTime);

    oscHarm.type = 'triangle';
    oscHarm.frequency.setValueAtTime(freq * 2, startTime);

    // Bend pitch envelope (up and optional release back to base pitch)
    if (bendSemitones > 0) {
      const targetFreq = midiToFreq(pitchMidi + bendSemitones);
      const attackOffset = Math.min(0.04, durationSec * 0.15);
      const bendPeakTime = startTime + Math.max(attackOffset + 0.06, Math.min(0.32, durationSec * (bendRelease ? 0.45 : 0.55)));
      oscFund.frequency.setValueAtTime(freq, startTime + attackOffset);
      oscHarm.frequency.setValueAtTime(freq * 2, startTime + attackOffset);

      if (typeof oscFund.frequency.linearRampToValueAtTime === 'function') {
        oscFund.frequency.linearRampToValueAtTime(targetFreq, bendPeakTime);
        oscHarm.frequency.linearRampToValueAtTime(targetFreq * 2, bendPeakTime);
        if (bendRelease) {
          const holdEnd = startTime + Math.max(bendPeakTime - startTime + 0.04, durationSec * 0.58);
          const releaseEnd = startTime + Math.max(holdEnd - startTime + 0.05, durationSec * 0.92);
          oscFund.frequency.setValueAtTime(targetFreq, holdEnd);
          oscHarm.frequency.setValueAtTime(targetFreq * 2, holdEnd);
          oscFund.frequency.linearRampToValueAtTime(freq, releaseEnd);
          oscHarm.frequency.linearRampToValueAtTime(freq * 2, releaseEnd);
        }
      }
    }

    // Vibrato LFO (5.5Hz sine, ±25 cents after initial 80ms attack)
    let lfoOsc: OscillatorNode | null = null;
    const stopTail = isPalmMute ? 0.05 : 0.18;
    const noteEndTime = startTime + (isPalmMute ? Math.min(0.22, durationSec * 0.65) : durationSec) + stopTail;
    if (isVibrato && durationSec > 0.1) {
      lfoOsc = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      lfoOsc.type = 'sine';
      lfoOsc.frequency.setValueAtTime(5.5, startTime);

      const vibratoDelay = startTime + 0.08;
      const hasDetune = Boolean(oscFund.detune && oscHarm.detune);
      const depth = hasDetune ? 25 : freq * (Math.pow(2, 25 / 1200) - 1);

      lfoGain.gain.setValueAtTime(0, startTime);
      lfoGain.gain.setValueAtTime(0, vibratoDelay);
      if (typeof lfoGain.gain.linearRampToValueAtTime === 'function') {
        lfoGain.gain.linearRampToValueAtTime(depth, vibratoDelay + 0.04);
      } else {
        lfoGain.gain.setValueAtTime(depth, vibratoDelay + 0.04);
      }

      lfoOsc.connect(lfoGain);
      if (hasDetune) {
        lfoGain.connect(oscFund.detune);
        lfoGain.connect(oscHarm.detune);
      } else {
        lfoGain.connect(oscFund.frequency);
      }
      lfoOsc.start(startTime);
      lfoOsc.stop(noteEndTime);
    }

    // Filter & amplitude envelope (palm mute uses damped 650Hz cutoff & short decay)
    filter.type = 'lowpass';
    if (isPalmMute) {
      filter.Q.value = 1.1;
      const pmStartCutoff = Math.min(650, Math.max(280, freq * 3.5));
      const pmEndCutoff = Math.max(180, Math.min(340, freq * 1.3));
      const pmDecay = Math.min(0.12, durationSec * 0.45);
      filter.frequency.setValueAtTime(pmStartCutoff, startTime);
      filter.frequency.exponentialRampToValueAtTime(pmEndCutoff, startTime + pmDecay);

      const envDur = Math.min(0.18, durationSec * 0.55);
      env.gain.setValueAtTime(0.0008, startTime);
      env.gain.linearRampToValueAtTime(amplitude * 0.85, startTime + 0.006);
      env.gain.exponentialRampToValueAtTime(0.0008, startTime + envDur + 0.03);
    } else {
      // Guitar string brightness decays rapidly after the pick attack
      filter.Q.value = 1.4;
      filter.frequency.setValueAtTime(Math.min(7200, freq * 8), startTime);
      filter.frequency.exponentialRampToValueAtTime(
        Math.max(380, freq * 1.9),
        startTime + Math.min(0.35, durationSec)
      );

      env.gain.setValueAtTime(0.0008, startTime);
      env.gain.linearRampToValueAtTime(amplitude, startTime + 0.008);
      env.gain.exponentialRampToValueAtTime(amplitude * 0.38, startTime + Math.min(0.18, durationSec * 0.5));
      env.gain.exponentialRampToValueAtTime(0.0008, startTime + durationSec + 0.14);
    }

    const harmGain = ctx.createGain();
    harmGain.gain.value = isPalmMute ? 0.08 : 0.25;

    oscFund.connect(filter);
    oscHarm.connect(harmGain);
    harmGain.connect(filter);
    filter.connect(env);
    env.connect(destination);

    oscFund.start(startTime);
    oscHarm.start(startTime);
    oscFund.stop(noteEndTime);
    oscHarm.stop(noteEndTime);
  }
}

export const syncPlayer = new SyncPlayerEngine();
