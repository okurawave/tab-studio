# Tab Studio Phase 1 技術アーキテクチャ・API契約仕様

本ドキュメントは、`docs/concept.md`、`docs/roadmap.md`、`docs/domain-model.md`、`docs/mvp-ux-spec.md` を満たすための **Phase 1（MVP）の具体的な技術スタック、モノレポ構成、およびフロントエンド／バックエンド間の厳密な契約** を定義する。

---

## 1. 全体構成（ハイブリッド・疎結合アーキテクチャ）

Phase 1は **ローカル起動のWeb UI（`apps/web`）** と **分離された解析バックエンド（`apps/api`）** で構成する。両者はHTTP REST / SSEのみで通信し、将来バックエンドをクラウドGPUへ移設してもフロントエンドやドメインモデルを変更せずに済む設計とする。

```mermaid
flowchart LR
    subgraph Web ["apps/web (React + TypeScript + Vite)"]
        UI["ワークスペースUI (TABエディタ / 指板 / 波形・スペクトログラム / ミキサー)"]
        Store["Zustand Store (Project / EditOperation / Undo-Redo / PracticeState)"]
        Audio["Web Audio Sync Engine (複数ステム同期 / 速度変更 / ループ / 合成TAB / クリック)"]
        Client["API Client (REST + SSE)"]
    end

    subgraph Api ["apps/api (Python + FastAPI + Pydantic v2)"]
        Router["REST & SSE Routers (/api/v1/...)"]
        Jobs["Async Analysis Job Runner (段階的プログレッシブ解析)"]
        Engines["Pluggable Analysis Engines (実MLアダプタ + 決定論的DSPフォールバック)"]
        Fingering["Viterbi DP Fingering Optimizer (制約付き運指最適化)"]
        Exporters["Exporters (.gp5 / .mid / WAV・MP3 / .tabstudio.json)"]
        Repo["Local Project Bundle Store (data/projects/<id>/)"]
    end

    UI --> Store
    UI --> Audio
    Store --> Client
    Client -->|"JSON (camelCase) / SSE / Audio Stream"| Router
    Router --> Jobs
    Jobs --> Engines
    Jobs --> Fingering
    Router --> Exporters
    Router --> Repo
    Jobs --> Repo
```

---

## 2. 採用技術スタック（Phase 1）

### フロントエンド（`apps/web`）
- **言語・ビルド**: TypeScript（strict mode）、Vite、React 19
- **状態管理**: Zustand（`EditOperation` によるUndo/Redoスタック、確定状態の保護）
- **スタイリング**: Tailwind CSS（DAW・音楽制作向けダークワークベンチUI）
- **オーディオ**: Web Audio API（複数 `AudioStem` の高精度同期再生、Gain/Mute/Solo、A-Bループ、ルックアヘッド・メトロノーム＆カウントイン、Karplus-Strong系合成ギター／ベース音、音程維持タイムストレッチ／移調対応）
- **可視化・TAB編集**:
  - 波形・スペクトログラム: Canvas 2D（ズーム、ドラッグ選択、音名ガイドライン）
  - TABエディタ・リアルタイム指板: ドメインモデル直結のSVG/Canvasコンポーネント（キーボード中心編集、信頼度ハイライト、候補ポップオーバー）
- **テスト**: Vitest + Testing Library

### バックエンド（`apps/api`）
- **言語・API**: Python 3.11+、FastAPI、Pydantic v2、Uvicorn
- **必須コア数値・DSP**: `numpy`, `scipy`（追加の巨大モデル未導入環境・CIでも完全動作する決定論的DSPフォールバックを提供）
- **任意ML・メディア拡張（`[ml]` extras）**: `demucs`（音源分離）、`basic-pitch`（ポリフォニック採譜）、`librosa`、`yt-dlp`（個人利用前提YouTube取り込み）、`soundfile`、`ffmpeg`
- **テスト**: Pytest + FastAPI `TestClient`

---

## 3. モノレポディレクトリ構成と責務境界

並列実装時のコンフリクトを防ぐため、以下のように厳密にディレクトリ責務を分離する。

```text
tab-studio/
├── docs/                  # 企画・ロードマップ・ドメイン・UX・技術アーキテクチャ設計
├── apps/
│   ├── api/               # [担当1] Python FastAPI バックエンド・解析パイプライン・書き出し
│   │   ├── pyproject.toml
│   │   ├── app/
│   │   │   ├── main.py
│   │   │   ├── config.py
│   │   │   ├── domain/        # Pydantic v2モデル（docs/domain-model.md 1:1対応）
│   │   │   ├── storage/       # ProjectBundleリポジトリ（原子保存）
│   │   │   ├── engines/       # 音源分離・リズム/コード/構造・音符認識・運指DP・メディア取込
│   │   │   ├── jobs/          # 非同期段階解析ランナー・キャンセル・SSEイベント配信
│   │   │   ├── exporters/     # Guitar Pro (.gp5), MIDI (.mid), WAV/MP3, JSON
│   │   │   └── routers/       # /api/v1/* エンドポイント群
│   │   └── tests/             # ユニット・統合テスト（合成WAVによるE2E含む）
│   └── web/               # [担当2] React + TypeScript ワークベンチUI・Web Audioエンジン
│       ├── package.json
│       ├── vite.config.ts
│       ├── src/
│       │   ├── types/         # API契約・ドメイン型定義（backendと完全一致）
│       │   ├── api/           # REST/SSEクライアント
│       │   ├── store/         # Zustandストア（Project, Undo/Redo, Practice, UI）
│       │   ├── audio/         # マルチステム同期・タイムストレッチ・クリック・TAB合成
│       │   ├── components/    # TopBar, VideoPane, Fretboard, Inspector, Timeline, TabEditor, Mixer, ExportModal
│       │   └── utils/         # 音程・弦フレット変換、ショートカット管理
│       └── src/**/*.test.ts(x)
└── README.md
```

---

## 4. 共通ワイヤ契約（JSON形式：camelCase統一）

バックエンド（Pydantic v2: `alias_generator=to_camel`, `populate_by_name=True`）とフロントエンド（TypeScript）で、以下の型名・フィールド名・列挙値を完全一致させる。

### 4.1 共通列挙型（すべて文字列リテラル）

- `SourceType`: `"AudioFile" | "VideoFile" | "YouTubeReference" | "DirectRecording"`
- `StemRole`: `"FullMix" | "Guitar" | "GuitarLead" | "GuitarRhythm" | "Bass" | "Drums" | "Vocals" | "Other" | "BackingNoGuitar"`
- `SectionKind`: `"Intro" | "Verse" | "PreChorus" | "Chorus" | "Solo" | "Bridge" | "Outro" | "Custom"`
- `InstrumentKind`: `"Guitar" | "Bass"`
- `Articulation`: `"Bend" | "Vibrato" | "HammerOn" | "PullOff" | "Slide" | "Tap" | "Harmonic" | "PalmMute" | "DeadNote" | "TremoloPicking" | "WhammyBar"`
- `ReviewStatus`: `"AutoEstimated" | "NeedsReview" | "UserConfirmed"`
- `HypothesisTargetType`: `"MusicalEvent" | "Fingering" | "Tuning" | "Capo" | "BeatGrid" | "TrackAssignment"`
- `HypothesisSource`: `"Audio" | "VideoFretboard" | "VideoTabOCR" | "UserConstraint"`
- `TabGenerationMode`: `"OriginalReproduction" | "OptimizedFingering" | "Simplified"`
- `ConstraintScope`: `"GlobalTrack" | "TimeRange" | "SingleEvent"`
- `ConstraintType`: `"LockTuning" | "LockCapo" | "LockBeatGrid" | "LockPitch" | "LockFingering" | "LockArticulation" | "ExcludeRegion"`
- `JobStatus`: `"Queued" | "Running" | "Completed" | "Failed" | "Cancelled"`
- `AnalysisStage`: `"Ingest" | "StemSeparation" | "RhythmAndStructure" | "NoteTranscription" | "FingeringOptimization" | "Completed"`

### 4.2 中核JSONオブジェクト構造

- **`Project`**:
  - `projectId: string`, `schemaVersion: number` (`1`), `title: string`, `artist: string`, `notes: string`
  - `createdAt: string` (ISO8601), `updatedAt: string` (ISO8601)
  - `trainingDataConsent: boolean` (既定値 `false`)
  - `mediaAsset: MediaAsset`
  - `stems: AudioStem[]`
  - `timelineSync: TimelineSync`
  - `tracks: Track[]`
  - `hypotheses: TranscriptionHypothesis[]`
  - `constraints: UserConstraint[]`
  - `editHistory: EditOperation[]`
  - `practiceState: PracticeState`
- **`MediaAsset`**:
  - `assetId: string`, `sourceType: SourceType`, `sourceUriOrPath: string`, `originalFilename: string`, `durationMs: number`, `sampleRate: number`, `hasVideoTrack: boolean`, `videoMeta: { width: number, height: number, fps: number } | null`
- **`AudioStem`**:
  - `stemId: string`, `assetId: string`, `role: StemRole`, `label: string`, `timeOffsetMs: number`, `ready: boolean`
- **`TimelineSync`**:
  - `ppq: number` (既定値 `480`), `tempoMap: { realTimeMs: number, musicalTick: number, bpm: number }[]`
  - `timeSignatureMap: { measureIndex: number, numerator: number, denominator: number }[]`
  - `beatMarkers: { realTimeMs: number, beatIndex: number, isUserLocked: boolean }[]`
  - `sections: { sectionId: string, kind: SectionKind, label: string, startMs: number, endMs: number, startMeasure: number, endMeasure: number }[]`
  - `chords: { chordId: string, symbol: string, startMs: number, endMs: number, startTick: number, endTick: number, confidence: number, reviewStatus: ReviewStatus }[]`
- **`Track`**:
  - `trackId: string`, `name: string`, `linkedStemId: string | null`, `instrumentProfile: InstrumentProfile`, `activeGenerationMode: TabGenerationMode`
  - `events: MusicalEvent[]`
  - `fingeringLayers: Record<TabGenerationMode, FingeringLayer>`
- **`InstrumentProfile`**:
  - `instrumentKind: InstrumentKind`, `stringCount: number`, `fretCount: number`, `tuningPitches: number[]`（低音弦→高音弦のMIDIノート番号。例：6弦レギュラー `[40, 45, 50, 55, 59, 64]`、4弦ベース `[28, 33, 38, 43]`）, `capoFret: number`, `preferredPositionRange: [number, number] | null`, `openStringPreference: number` (`0.0..1.0`)
- **`MusicalEvent`**:
  - `eventId: string`, `trackId: string`, `onsetMs: number`, `durationMs: number`, `onsetTick: number`, `durationTick: number`, `pitchMidi: number | null`, `pitchContour: { offsetMs: number, semitoneDelta: number }[]`, `velocity: number` (`0..127`), `articulations: Articulation[]`, `reviewStatus: ReviewStatus`, `confidence: number` (`0.0..1.0`)
- **`TranscriptionHypothesis`**:
  - `hypothesisId: string`, `targetType: HypothesisTargetType`, `targetId: string`, `selectedCandidateId: string | null`
  - `candidates: { candidateId: string, label: string, payload: Record<string, unknown>, confidence: number, source: HypothesisSource }[]`
- **`FingeringLayer`**:
  - `layerId: string`, `trackId: string`, `mode: TabGenerationMode`, `assignments: Record<string, FingeringAssignment>`（キーは `eventId`）
- **`FingeringAssignment`**:
  - `eventId: string`, `stringIndex: number`（1=最高音弦 .. N=最低音弦）, `fret: number`, `finger: number | null`, `source: "AutoEstimated" | "VideoAssisted" | "UserConfirmed"`, `confidence: number`
- **`UserConstraint`**:
  - `constraintId: string`, `scope: ConstraintScope`, `constraintType: ConstraintType`, `targetId: string | null`, `startMs: number | null`, `endMs: number | null`, `payload: Record<string, unknown>`, `isActive: boolean`
- **`EditOperation`**:
  - `operationId: string`, `timestamp: string`, `actionType: string`, `description: string`, `beforeSnapshot: Record<string, unknown>`, `afterSnapshot: Record<string, unknown>`
- **`PracticeState`**:
  - `loopEnabled: boolean`, `loopStartMs: number`, `loopEndMs: number`, `playbackRate: number`, `transposeSemitones: number`, `metronomeEnabled: boolean`, `countInBeats: number`, `tabSynthGain: number`, `tabSynthMuted: boolean`, `stemMix: Record<string, { gain: number, muted: boolean, solo: boolean }>`
- **`AnalysisJob`**:
  - `jobId: string`, `projectId: string`, `status: JobStatus`, `currentStage: AnalysisStage`, `progress: number` (`0.0..1.0`), `message: string`, `warnings: string[]`, `error: string | null`, `stageResults: Record<string, { status: JobStatus, durationMs: number | null, engineName: string | null }>`

---

## 5. REST & SSE API契約（`/api/v1`）

バックエンドはローカル開発時にCORS（`http://localhost:5173`, `http://127.0.0.1:5173`）を許可し、Vite開発サーバーは `/api` をバックエンド（既定 `http://127.0.0.1:8000`）へプロキシする。

### システム・ヘルス
- `GET /api/v1/health`
  - 応答: `{ status: "ok", version: string, capabilities: { demucs: boolean, basicPitch: boolean, librosa: boolean, ytDlp: boolean, ffmpeg: boolean } }`

### プロジェクト管理・取り込み
- `GET /api/v1/projects`
  - 応答: `{ projects: { projectId, title, artist, durationMs, sourceType, updatedAt, trackCount }[] }`
- `POST /api/v1/projects/import/file`（`multipart/form-data`: `file`, `title?`, `artist?`, `instrumentKind?`, `stringCount?`）
  - 応答（201）: `{ project: Project, job: AnalysisJob }`
- `POST /api/v1/projects/import/youtube`（JSON: `{ url, title?, artist?, instrumentKind?, stringCount? }`）
  - 応答（201）: `{ project: Project, job: AnalysisJob }`（`yt-dlp` 未導入環境では明確な422/503エラーメッセージを返す）
- `POST /api/v1/projects/demo`（JSON任意: `{ title?, instrumentKind? }`）
  - ギターリフ・コード・ベース・ドラムを含む合成WAVを自動生成し、フル解析パイプラインを通して即座に動作確認・練習体験ができるデモプロジェクトを作成する。
  - 応答（201）: `{ project: Project, job: AnalysisJob }`
- `GET /api/v1/projects/{projectId}` -> `Project`
- `PUT /api/v1/projects/{projectId}`（JSON: `Project`） -> 更新後 `Project`
- `DELETE /api/v1/projects/{projectId}` -> `{ deleted: true, projectId }`

### 非同期解析ジョブ（プログレッシブ更新）
- `GET /api/v1/projects/{projectId}/jobs/{jobId}` -> `AnalysisJob`
- `GET /api/v1/projects/{projectId}/jobs/{jobId}/events`（`text/event-stream`）
  - `event: progress` で `AnalysisJob` JSONを段階完了ごとに配信し、完了・失敗・キャンセル時にストリームを閉じる。
- `POST /api/v1/projects/{projectId}/jobs/{jobId}/cancel` -> `AnalysisJob`

### 共同採譜・再計算エンドポイント
- `POST /api/v1/projects/{projectId}/tracks/{trackId}/recompute-fingering`
  - 入力: `{ instrumentProfile?: InstrumentProfile, mode?: TabGenerationMode, constraints?: UserConstraint[] }`
  - 動作: `reviewStatus == "UserConfirmed"` および有効な `UserConstraint` を保護・適用しつつ、Viterbi DP最適化により `FingeringLayer` を再計算して保存する。
  - 応答: `{ track: Track, fingeringLayer: FingeringLayer }`
- `POST /api/v1/projects/{projectId}/timeline/adjust-beat-grid`
  - 入力: `{ tempoMultiplier?: number, firstBeatOffsetMs?: number, timeSignature?: { numerator: number, denominator: number } }`
  - 動作: `TimelineSync` の拍グリッド・小節割りと各 `MusicalEvent` の `onsetTick` / `durationTick` を再計算する（`onsetMs` / `durationMs` の実時間は不変に保つ）。
  - 応答: `{ timelineSync: TimelineSync, tracks: Track[] }`

### メディア・ステム・可視化データ
- `GET /api/v1/projects/{projectId}/media/original`（HTTP `Range` ヘッダ対応）
- `GET /api/v1/projects/{projectId}/stems/{stemId}/audio`（WAV配信、HTTP `Range` 対応）
- `GET /api/v1/projects/{projectId}/stems/{stemId}/peaks?buckets=1200`
  - 応答: `{ stemId, durationMs, buckets, peaks: number[] }`（0.0〜1.0正規化振幅）
- `GET /api/v1/projects/{projectId}/stems/{stemId}/spectrogram?frames=480&bins=96`
  - 応答: `{ stemId, durationMs, minFreqHz, maxFreqHz, frames, bins, magnitudes: number[][] }`（対数周波数軸・0.0〜1.0正規化強度）

### 書き出し（Export）
- `POST /api/v1/projects/{projectId}/export/gp5` -> `application/octet-stream`（`.gp5` バイナリ）
- `POST /api/v1/projects/{projectId}/export/midi` -> `audio/midi`（`.mid` Standard MIDI File）
- `POST /api/v1/projects/{projectId}/export/audio`
  - 入力: `{ mode: "stem" | "backing_no_guitar" | "custom_mix", stemId?: string, stemGains?: Record<string, number>, format: "wav" | "mp3" }`
  - 応答: 音声バイナリダウンロード。`X-Export-Format` は実体の形式（`wav` または `mp3`）。`mp3` は `ffmpeg` 利用可能時にエンコードし、未導入時は WAV を返して `X-Export-Fallback: wav` と `X-Export-Format: wav` を付ける
- `GET /api/v1/projects/{projectId}/export/project` -> `application/json`（`.tabstudio.json`）

---

## 6. バックエンド解析エンジンのアダプタ設計

各解析工程は抽象インターフェースと「ML実装／DSPフォールバック」の2層構成とする。

1. **MediaIngestor**: WAV/音声直接読込（標準対応）、動画からの音声抽出（`ffmpeg`利用時）、YouTube取得（`yt-dlp`利用時）。
2. **StemSeparator**:
   - MLアダプタ: `demucs` 導入時に `htdemucs_6s`（ギター分離対応）または `htdemucs` を使用。
   - DSPフォールバック: ステレオ中/側分離・周波数帯域フィルタ・ハーモニック／パーカッシブ分離（HPSS近似）により `FullMix`, `Guitar`, `Bass`, `Drums`, `Vocals`, `BackingNoGuitar` を決定論的に生成。
3. **RhythmChordStructureAnalyzer**: オンセット包絡＋自己相関によるBPM・ビート位置推定、クロマ特徴量によるコード進行推定、自己類似性に基づくセクション境界推定。
4. **NoteTranscriber**:
   - MLアダプタ: `basic-pitch` 導入時にフレーム確率＋ノートイベントを抽出。
   - DSPフォールバック: オンセット検出＋対数周波数スペクトル多音ピーク検出により、単音・コード・アルペジオの `MusicalEvent` と、各音符の複数候補（オクターブ・隣接半音・和音構成候補）を含む `TranscriptionHypothesis`、さらに最低音・倍音分布に基づくチューニング・カポ候補を生成。
5. **FingeringOptimizer（Viterbi DP）**:
   - 各 `MusicalEvent` の音程に対して `InstrumentProfile` 上で演奏可能な全 `(stringIndex, fret)` 候補を列挙し、同時発音の弦衝突禁止・フレット移動距離・指ストレッチ・開放弦選好・`UserConstraint`（固定運指）を考慮した動的計画法で最適経路を算出。
   - すべての生成結果で `FingeringAssignment` の次点候補も `TranscriptionHypothesis` として保持する。

---

## 7. 実装検証ゲート（完了条件）

- **バックエンド (`apps/api`)**:
  - `pytest` 全件通過（ドメインモデルシリアライズ、不変条件：確定イベント保護・実時間保全、デモプロジェクト作成〜全解析ステージ完了、ビートグリッド補正、制約付き運指再計算、`.gp5` / `.mid` / WAV 書き出し、SSE進捗配信）。
- **フロントエンド (`apps/web`)**:
  - `npm run typecheck`（`tsc --noEmit`）、`npm test`（Vitest）、`npm run build`（Vite本番ビルド）すべてエラーゼロで通過。
  - バックエンド未起動時でもエラーハンドリングが崩れず、起動時はデモプロジェクト取り込み〜同期再生〜信頼度ジャンプ〜候補適用〜TAB編集〜Undo/Redo〜練習モード〜書き出しまで一連が動作すること。
