# Tab Studio 中核ドメインモデル定義（実装非依存）

本ドキュメントは、特定のプログラミング言語・データベース・ファイル形式・AIモデルに依存しない、Tab Studioの中核データ概念を定義する。Phase 1（MVP）からPhase 4（演奏評価・独自AI改善）までスキーマの根本的な作り直しを防ぐことが目的である。

---

## 1. 設計の核心（3つの分離）

1. **原メディア・分離音源（物理層）** と **楽譜（シンボル層）** を分離し、`TimelineSync` でミリ秒精度の双方向マッピングを保つ。
2. **音楽イベント（`MusicalEvent`：何が鳴ったか）** と **運指レイヤー（`FingeringLayer`：どの弦・フレットで弾くか）** を分離し、生成モード切替や楽器変更を非破壊に行えるようにする。
3. **採譜の確定表示** と **複数候補・確信度（`TranscriptionHypothesis`）・ユーザー制約（`UserConstraint`）** を分離保持し、信頼度表示・候補選択・部分再解析・将来の学習データ活用を一貫した構造で支える。

---

## 2. エンティティ全体関連図

```mermaid
flowchart TB
    Project["Project（プロジェクト全体）"] --> MediaAsset["MediaAsset（原音声・動画・YouTube参照）"]
    Project --> TimelineSync["TimelineSync（実時間と拍・小節の同期）"]
    Project --> Track["Track（楽器トラック）"]
    Project --> EditHistory["EditOperation / UserConstraint（編集履歴・制約）"]
    Project --> PracticeState["PracticeState（練習設定・将来テイク）"]

    MediaAsset --> AudioStem["AudioStem（楽器別分離音源）"]
    TimelineSync --> Section["Section / ChordSpan（楽曲構造・コード）"]
    Track --> InstrumentProfile["InstrumentProfile（弦数・チューニング・カポ）"]
    Track --> MusicalEvent["MusicalEvent（音符・奏法・時間同期）"]
    Track --> FingeringLayer["FingeringLayer（モード別の運指割当）"]
    MusicalEvent --> Hypothesis["TranscriptionHypothesis（候補と確信度）"]
    FingeringLayer --> MusicalEvent
```

---

## 3. 中核エンティティ定義

### 3.1 `Project`（プロジェクトルート）

独自プロジェクト形式のルートコンテナ。

- `projectId`: 一意識別子
- `schemaVersion`: 将来の拡張マイグレーション用バージョン
- `title` / `artist` / `notes`: 楽曲メタデータ・メモ
- `createdAt` / `updatedAt`: 作成・更新日時
- `trainingDataConsent`: ユーザー修正データを将来AI改善に提供してよいかの明示的同意フラグ（**デフォルトは常に無効**）

### 3.2 `MediaAsset` と `AudioStem`（メディア・音源層）

- **`MediaAsset`**:
  - `assetId`
  - `sourceType`: `AudioFile | VideoFile | YouTubeReference | DirectRecording`
  - `sourceUriOrPath`: ファイル参照または外部URL参照
  - `durationMs`: 総再生時間（ミリ秒）
  - `hasVideoTrack`: 映像トラック有無（`false` の場合は音声のみで全機能が完結する）
  - `videoMeta`: 解像度・フレームレート等（映像がある場合のみ）
- **`AudioStem`**:
  - `stemId` / `assetId`
  - `role`: `FullMix | Guitar | GuitarLead | GuitarRhythm | Bass | Drums | Vocals | Other | BackingNoGuitar`
  - `timeOffsetMs`: 原メディアに対する同期オフセット
  - ※ 波形ピークデータやスペクトログラム画像／特徴量は、`AudioStem` から再生成可能な派生キャッシュとして扱い、プロジェクト本体の必須データとは分離する。

### 3.3 `TimelineSync`（時間同期・楽曲構造層）

実時間（音声・映像の再生位置）と音楽時間（小節・拍・Tick）の双方向変換を担う。

- `tempoMap`: テンポ変化点（`realTimeMs`, `musicalTick`, `bpm`）のリスト
- `timeSignatureMap`: 拍子変化点（`measureIndex`, `numerator`, `denominator`）のリスト
- `beatMarkers`: 実際の演奏揺れに追従するビートアンカー群（`realTimeMs`, `beatIndex`, `isUserLocked`）
- `sections`（`Section`）: `Intro | Verse | PreChorus | Chorus | Solo | Bridge | Outro | Custom` 等の区間（開始・終了小節および実時間）
- `chords`（`ChordSpan`）: コードネーム、区間（開始・終了Tick/実時間）、確信度、確定状態

### 3.4 `Track` と `InstrumentProfile`（楽器・トラック層）

- **`Track`**:
  - `trackId` / `name`
  - `linkedStemId`: 主に参照する `AudioStem`（任意）
  - `instrumentProfile`: 対象楽器の物理設定
  - `activeGenerationMode`: 現在表示・編集対象としている `TabGenerationMode`
- **`InstrumentProfile`**:
  - `instrumentKind`: `Guitar | Bass`
  - `stringCount`: 弦数（4〜8弦等を許容）
  - `fretCount`: フレット数（例：22, 24）
  - `tuningPitches`: 各弦の開放音程リスト（低音弦→高音弦）
  - `capoFret`: カポタスト装着位置（`0` は未使用）
  - `preferredPositionRange`: 演奏者が好むフレット帯（Phase 2以降の運指最適化用、任意）
  - `openStringPreference`: 開放弦を優先する度合い（Phase 2以降、任意）

### 3.5 `MusicalEvent`（シンボル楽譜層）

「どのタイミングで、どの音程が、どんな奏法で鳴ったか」を表す中核単位。弦・フレットは直接ここに固定しない。

- `eventId` / `trackId`
- `onsetMs` / `durationMs`: 原曲音声上の厳密な発音・終了時刻（ミリ秒）
- `onsetTick` / `durationTick`: 楽譜上の小節・拍・音価表現
- `pitchMidi`: 基本音程（ブラッシング等の無音程打撃音では省略可）
- `pitchContour`: チョーキング・ビブラート・スライド・アーミング等の連続ピッチ変化カーブ（Phase 2以降で本格活用）
- `velocity`: 音の強弱（アタック強度の目安）
- `articulations`（`Articulation[]`）: `Bend | Vibrato | HammerOn | PullOff | Slide | Tap | Harmonic | PalmMute | DeadNote | TremoloPicking | WhammyBar`
- `reviewStatus`: `AutoEstimated | NeedsReview | UserConfirmed`
- `confidence`: 総合信頼度スコア（`0.0` 〜 `1.0`）

### 3.6 `TranscriptionHypothesis`（候補・確信度層）

AI推定の「次点候補」や「根拠ソース」を破棄せず保持する層。

- `hypothesisId`
- `targetType`: `MusicalEvent | Fingering | Tuning | Capo | BeatGrid | TrackAssignment`
- `targetId`: 対象エンティティID（または区間参照）
- `candidates`（`HypothesisCandidate[]`）:
  - `candidateId`
  - `payload`: 音程候補、弦・フレット候補、チューニング候補、奏法候補などの値
  - `confidence`: 確信度スコア（`0.0` 〜 `1.0`）
  - `source`: `Audio | VideoFretboard | VideoTabOCR | UserConstraint`
- `selectedCandidateId`: 現在採用されている候補ID

### 3.7 `FingeringLayer` と `FingeringAssignment`（運指レイヤー）

同一の `MusicalEvent` 集合に対して、複数の運指ビューを非破壊に保持・切り替えできるようにする。

- **`FingeringLayer`**:
  - `layerId` / `trackId`
  - `mode`: `OriginalReproduction | OptimizedFingering | Simplified`
  - `assignments`: `MusicalEvent` ごとの `FingeringAssignment` マップ（簡略化モードでは一部の装飾イベントを非表示・統合できる）
- **`FingeringAssignment`**:
  - `eventId`
  - `stringIndex`: 弦番号（1弦〜N弦）
  - `fret`: フレット番号（`0` は開放弦、カポ併用時は実フレット／相対フレットを明確に区別）
  - `finger`: 推奨指番号（任意）
  - `source`: `AutoEstimated | VideoAssisted | UserConfirmed`
  - `confidence`: 運指としての確信度スコア

### 3.8 `UserConstraint` と `EditOperation`（共同採譜・履歴層）

人間の編集を「単なる上書き」にせず、再解析の制約条件およびUndo/Redo可能な操作ログとして扱う。

- **`UserConstraint`**:
  - `constraintId`
  - `scope`: `GlobalTrack | TimeRange | SingleEvent`
  - `constraintType`: `LockTuning | LockCapo | LockBeatGrid | LockPitch | LockFingering | LockArticulation | ExcludeRegion`
  - `payload`: 固定された値・範囲
  - `isActive`: 再解析時に強制適用するかどうか
- **`EditOperation`**:
  - `operationId` / `timestamp`
  - `actionType`: 音符追加・削除・移動・運指変更・候補採用・部分再解析反映・トラック編集等
  - `beforeSnapshot` / `afterSnapshot`: Undo/Redo用の差分情報

### 3.9 `PracticeState` と `PracticeTake`（練習・将来拡張層）

- **`PracticeState`**（Phase 1〜）:
  - `loopRangeMs` / `loopRangeMeasure`: A-Bループ区間
  - `playbackRate`: 再生速度倍率（例：`0.5` 〜 `1.25`）
  - `transposeSemitones`: 練習用の一時移調量
  - `metronomeEnabled` / `countInBeats`: メトロノーム・カウントイン設定
  - `stemMix`: 各 `AudioStem` および合成TAB音のミュート・ソロ・音量設定
- **`PracticeTake`**（Phase 4拡張ポイント）:
  - `takeId` / `recordedAssetId`: 直接録音した音声アセット参照
  - `targetTrackId` / `targetRangeMs`: 比較対象のトラックと区間
  - `evaluationSummary`: 音程一致・リズムずれ（ミリ秒偏差）・ミス箇所リスト（将来の苦手フレーズ自動抽出へ接続）

---

## 4. 共同採譜（修正→前後反映・部分再解析）の概念フロー

```mermaid
sequenceDiagram
    participant User as 演奏者
    participant Editor as 編集ワークスペース
    participant Store as Projectデータ
    participant Engine as 推定・運指再計算

    User->>Editor: 怪しい音符の弦・フレットまたはチューニングを修正
    Editor->>Store: EditOperationを記録しUserConstraintを登録
    Editor->>Store: 対象イベントをUserConfirmedへ更新
    Editor->>Engine: 周辺区間または指定区間の再計算を要求
    Engine->>Store: UserConstraintと候補リストを参照
    Engine-->>Editor: 制約を満たす前後の運指・音符候補を返却
    Editor->>Store: 未確定イベントのみ差分更新（UserConfirmedは保護）
    Editor-->>User: 更新箇所と変化後の信頼度を表示
```

---

## 5. 不変条件（Invariants）

1. **確定済み編集の保護**: 部分再解析や前後反映、モード再計算を実行しても、`reviewStatus == UserConfirmed` の箇所をユーザー確認なしに破壊しない。
2. **実時間タイムスタンプの保全**: 小節割りや音価の見た目を編集しても、元音声上の `onsetMs` / `durationMs` との対応が保たれ、同期再生や将来の学習データ抽出が破綻しないこと。
3. **非破壊の運指切替**: `OriginalReproduction` / `OptimizedFingering` / `Simplified` を切り替えても、元の `MusicalEvent` 集合や他のモードでの手動調整を失わないこと。
4. **映像欠損時の完全動作**: `hasVideoTrack == false` または映像解析結果が空であっても、`TranscriptionHypothesis` は音声ソースのみで完結し、UI・編集・練習・出力の全機能が正常動作すること。
5. **学習データ提供のオプトイン境界**: `Project.trainingDataConsent` が明示的に有効化されない限り、ユーザー修正データや編集履歴はローカルプロジェクト外へ送信・学習利用しないこと。
