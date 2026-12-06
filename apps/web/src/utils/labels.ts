import type {
  AnalysisStage,
  Articulation,
  ConstraintType,
  HypothesisTargetType,
  InstrumentKind,
  JobStatus,
  ReviewStatus,
  SectionKind,
  SeparationBackend,
  SourceType,
  StemRole,
  TabGenerationMode,
  TranscriptionBackend,
} from '../types/domain';

export type ConfidenceTone = 'low' | 'mid' | 'high' | 'confirmed';

export function sectionKindLabel(kind: SectionKind): string {
  switch (kind) {
    case 'Intro':
      return 'イントロ';
    case 'Verse':
      return 'Aメロ';
    case 'PreChorus':
      return 'Bメロ';
    case 'Chorus':
      return 'サビ';
    case 'Solo':
      return 'ソロ';
    case 'Bridge':
      return 'ブリッジ';
    case 'Outro':
      return 'アウトロ';
    case 'Custom':
      return 'カスタム';
    default: {
      const _exhaustive: never = kind;
      return _exhaustive;
    }
  }
}

export function stemRoleLabel(role: StemRole): string {
  switch (role) {
    case 'FullMix':
      return '原曲';
    case 'Guitar':
      return 'ギター';
    case 'GuitarLead':
      return 'リード';
    case 'GuitarRhythm':
      return 'バッキングギター';
    case 'Bass':
      return 'ベース';
    case 'Drums':
      return 'ドラム';
    case 'Vocals':
      return 'ボーカル';
    case 'Other':
      return 'その他';
    case 'BackingNoGuitar':
      return 'ギター抜き';
    default: {
      const _exhaustive: never = role;
      return _exhaustive;
    }
  }
}

export function sourceTypeLabel(source: SourceType): string {
  switch (source) {
    case 'AudioFile':
      return '音声ファイル';
    case 'VideoFile':
      return '動画ファイル';
    case 'YouTubeReference':
      return 'YouTube';
    case 'DirectRecording':
      return '直接録音';
    default: {
      const _exhaustive: never = source;
      return _exhaustive;
    }
  }
}

export function articulationLabel(articulation: Articulation): string {
  switch (articulation) {
    case 'Bend':
      return 'ベンド';
    case 'Vibrato':
      return 'ビブラート';
    case 'HammerOn':
      return 'ハンマリング';
    case 'PullOff':
      return 'プリング';
    case 'Slide':
      return 'スライド';
    case 'Tap':
      return 'タッピング';
    case 'Harmonic':
      return 'ハーモニクス';
    case 'PalmMute':
      return 'パームミュート';
    case 'DeadNote':
      return 'デッドノート';
    case 'TremoloPicking':
      return 'トレモロ';
    case 'WhammyBar':
      return 'アーム';
    default: {
      const _exhaustive: never = articulation;
      return _exhaustive;
    }
  }
}

export function articulationSymbol(articulation: Articulation): string {
  switch (articulation) {
    case 'Bend':
      return 'b';
    case 'Vibrato':
      return '~';
    case 'HammerOn':
      return 'h';
    case 'PullOff':
      return 'p';
    case 'Slide':
      return '/';
    case 'Tap':
      return 't';
    case 'Harmonic':
      return '◇';
    case 'PalmMute':
      return 'PM';
    case 'DeadNote':
      return 'x';
    case 'TremoloPicking':
      return 'tr';
    case 'WhammyBar':
      return 'w';
    default: {
      const _exhaustive: never = articulation;
      return _exhaustive;
    }
  }
}

export function reviewStatusLabel(status: ReviewStatus): string {
  switch (status) {
    case 'AutoEstimated':
      return '自動推定';
    case 'NeedsReview':
      return '要確認';
    case 'UserConfirmed':
      return '確定';
    default: {
      const _exhaustive: never = status;
      return _exhaustive;
    }
  }
}

export function jobStatusLabel(status: JobStatus): string {
  switch (status) {
    case 'Queued':
      return '待機中';
    case 'Running':
      return '解析中';
    case 'Completed':
      return '完了';
    case 'Failed':
      return '失敗';
    case 'Cancelled':
      return 'キャンセル';
    default: {
      const _exhaustive: never = status;
      return _exhaustive;
    }
  }
}

export function analysisStageLabel(stage: AnalysisStage): string {
  switch (stage) {
    case 'Ingest':
      return '取り込み';
    case 'StemSeparation':
      return '音源分離';
    case 'RhythmAndStructure':
      return 'リズム・コード';
    case 'NoteTranscription':
      return '音符認識';
    case 'FingeringOptimization':
      return '運指';
    case 'Completed':
      return '完了';
    default: {
      const _exhaustive: never = stage;
      return _exhaustive;
    }
  }
}

export function instrumentKindLabel(kind: InstrumentKind): string {
  switch (kind) {
    case 'Guitar':
      return 'ギター';
    case 'Bass':
      return 'ベース';
    default: {
      const _exhaustive: never = kind;
      return _exhaustive;
    }
  }
}

export function generationModeLabel(mode: TabGenerationMode): string {
  switch (mode) {
    case 'OriginalReproduction':
      return '原曲再現';
    case 'OptimizedFingering':
      return '運指最適化';
    case 'Simplified':
      return '簡略化';
    default: {
      const _exhaustive: never = mode;
      return _exhaustive;
    }
  }
}

export function hypothesisTargetLabel(target: HypothesisTargetType): string {
  switch (target) {
    case 'MusicalEvent':
      return '音程';
    case 'Fingering':
      return '運指';
    case 'Tuning':
      return 'チューニング';
    case 'Capo':
      return 'カポ';
    case 'BeatGrid':
      return '拍グリッド';
    case 'TrackAssignment':
      return 'トラック';
    default: {
      const _exhaustive: never = target;
      return _exhaustive;
    }
  }
}

export function constraintTypeLabel(type: ConstraintType): string {
  switch (type) {
    case 'LockTuning':
      return 'チューニング固定';
    case 'LockCapo':
      return 'カポ固定';
    case 'LockBeatGrid':
      return '拍グリッド固定';
    case 'LockPitch':
      return '音程固定';
    case 'LockFingering':
      return '運指固定';
    case 'LockArticulation':
      return '奏法固定';
    case 'ExcludeRegion':
      return '区間除外';
    default: {
      const _exhaustive: never = type;
      return _exhaustive;
    }
  }
}

export function confidenceTone(
  status: ReviewStatus,
  confidence: number,
  threshold: number,
): ConfidenceTone {
  if (status === 'UserConfirmed') {
    return 'confirmed';
  }
  if (status === 'NeedsReview' || confidence < threshold * 0.55) {
    return 'low';
  }
  if (confidence < threshold) {
    return 'mid';
  }
  return 'high';
}

export function confidenceToneClass(tone: ConfidenceTone, highlight: boolean): string {
  if (!highlight) {
    return 'fill-studio-text text-studio-text';
  }
  switch (tone) {
    case 'low':
      return 'fill-studio-danger text-studio-danger';
    case 'mid':
      return 'fill-studio-warn text-studio-warn';
    case 'high':
      return 'fill-studio-ok text-studio-ok';
    case 'confirmed':
      return 'fill-studio-text text-studio-text';
    default: {
      const _exhaustive: never = tone;
      return _exhaustive;
    }
  }
}

export function transcriptionBackendLabel(backend: TranscriptionBackend): string {
  switch (backend) {
    case 'auto':
      return '自動 (ONNX 優先)';
    case 'basic-pitch-onnx':
      return 'Basic Pitch (ONNX)';
    case 'dsp':
      return 'DSP (フォールバック)';
    default: {
      const _exhaustive: never = backend;
      return _exhaustive;
    }
  }
}

export function separationBackendLabel(backend: SeparationBackend): string {
  switch (backend) {
    case 'auto':
      return '自動 (Demucs 優先)';
    case 'demucs':
      return 'Demucs (ML)';
    case 'dsp':
      return 'DSP (Mid/Side HPSS)';
    case 'none':
      return '分離なし (原音をギター)';
    default: {
      const _exhaustive: never = backend;
      return _exhaustive;
    }
  }
}
