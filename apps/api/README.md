# Tab Studio API

Phase 1 の解析バックエンドです。FastAPI で REST / SSE を提供し、音源分離・リズム解析（`librosa`）・採譜（Basic Pitch ONNX Runtime）・運指最適化・書き出しを行います。ML バックエンドが無い環境でも、numpy / scipy の決定論的 DSP フォールバックで全工程が完走し、フォールバック使用時は `fallbackUsed` / `fallbackReasons` / `activeBackends` に明記します。

## セットアップ（Python 3.11 / 3.12）

`librosa` と `soundfile` は標準依存に含まれます。Basic Pitch は TensorFlow を使わず `onnxruntime` で推論するため、Python 3.12 でもそのまま動作します。

```bash
cd apps/api
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[onnx,dev]"
```

用途別のオプション extras:

```bash
# ONNX 採譜（Basic Pitch ONNX Runtime）
pip install -e ".[onnx]"          # または ".[transcription]"

# 音源分離（Demucs + PyTorch, cuda/mps/cpu 自動判別）
pip install -e ".[separation]"
# CPU 専用マシンで軽量に導入する場合:
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[separation]"

# YouTube 取り込み（yt-dlp 独立）
pip install -e ".[youtube]"

# 全 ML + YouTube 拡張を一括導入
pip install -e ".[ml,dev]"
```

## 環境変数

- `TABSTUDIO_DATA_DIR`: プロジェクト保存先（既定: `apps/api/data`）
- `TABSTUDIO_MODEL_CACHE_DIR`: モデルキャッシュ先（既定: `~/.cache/tab-studio/models`）
- `TABSTUDIO_BASIC_PITCH_MODEL_PATH`: Basic Pitch ONNX モデル（`nmp.onnx`）の明示パス
- `TABSTUDIO_BASIC_PITCH_MODEL_URL`: 自動取得先 URL（既定: Spotify Basic Pitch ICASSP 2022 `nmp.onnx`）
- `TABSTUDIO_BASIC_PITCH_AUTO_DOWNLOAD`: `1`（既定）でキャッシュ未存在時に自動取得、`0` で無効化
- `TABSTUDIO_TRANSCRIPTION_BACKEND`: `auto`（既定） / `basic-pitch-onnx` / `dsp`
- `TABSTUDIO_SEPARATION_BACKEND`: `auto`（既定） / `demucs` / `dsp` / `none`（分離せず原音をギターステムとして渡す。`none-bypass`。フォールバックではない）
- `TABSTUDIO_ML_DEVICE`: `auto`（既定） / `cuda` / `mps` / `cpu`

`ffmpeg` は動画音声の抽出と MP3 エンコードに使います。未導入でも WAV / FLAC / OGG（`soundfile` 経由）の取り込み、解析、書き出しは動作し、MP3 要求時は `X-Export-Fallback: wav` と `X-Export-Format: wav` を付けて WAV を返します。エンコードできた場合は `X-Export-Format: mp3` だけを返します。

## 起動

```bash
uvicorn app.main:app --reload --port 8000
```

プロジェクト束は `apps/api/data/projects/<projectId>/` に原子的に保存されます。JSON は camelCase です。

## テスト

```bash
pytest
```

## 主なエンドポイント

すべて `/api/v1` 配下です。

- `GET /health`（`?refresh=true` でプローブ再実行可。`capabilities` に加え `mlRuntime` でモデル準備・読み込み・軽量推論プローブ結果・`device`・失敗理由を返却）
- `GET /projects` / `POST /projects/import/file` / `POST /projects/import/youtube` / `POST /projects/demo`
  - 取り込み・デモ作成時に `transcriptionBackend`（`auto` | `basic-pitch-onnx` | `dsp`）と `separationBackend`（`auto` | `demucs` | `dsp` | `none`）を指定可能
- `GET|PUT|DELETE /projects/{projectId}`
- `GET /projects/{projectId}/jobs/{jobId}`
- `GET /projects/{projectId}/jobs/{jobId}/events`（SSE `event: progress`）
- `POST /projects/{projectId}/jobs/{jobId}/cancel`
- `POST /projects/{projectId}/tracks/{trackId}/recompute-fingering`
- `POST /projects/{projectId}/timeline/adjust-beat-grid`
- `GET /projects/{projectId}/media/original`（HTTP Range）
- `GET /projects/{projectId}/stems/{stemId}/audio|peaks|spectrogram`
- `POST /projects/{projectId}/export/gp5|midi|audio`
- `GET /projects/{projectId}/export/project`

`POST /projects/demo` は BPM 120 のギターリフ、コード、ベース、ドラムを含む合成 WAV を作り、非同期で全解析ステージを実行します。

## 既知の制約

- 解析ジョブの進捗はプロセスメモリ上です。API を再起動するとジョブ ID は失われますが、保存済みプロジェクトと `analysisMetadata` は残ります。
- Guitar Pro 書き出しは音の開始と長さを 16 分音符グリッドに量子化し、小節をまたぐ音はタイでつなぎます。ベンドなどの奏法エフェクトは `.gp5` のエフェクトチャンクには展開しません。弦・フレット・チューニング・小節・テンポは出力します。
- 8 弦を超える指定や GP の 7 弦スロットを超える弦の音符は `.gp5` では切り詰めます。
- YouTube 取り込みは `yt-dlp` と ffmpeg が必要です。無い場合は 503 と理由を返します。
