# Tab Studio API

Phase 1 の解析バックエンドです。FastAPI で REST / SSE を提供し、音源分離・リズム解析・採譜・運指最適化・書き出しを行います。`demucs` や `basic-pitch` が無い環境でも、numpy / scipy の決定論的 DSP フォールバックで全工程が完走します。

## セットアップ

```bash
cd apps/api
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

任意の ML / YouTube 拡張:

```bash
pip install -e ".[ml,dev]"
```

ffmpeg は動画音声の抽出と MP3 エンコードに使います。未導入でも WAV の取り込み、解析、書き出しは動作し、MP3 要求時は `X-Export-Fallback: wav` と `X-Export-Format: wav` を付けて WAV を返します。エンコードできた場合は `X-Export-Format: mp3` だけを返します。

## 起動

```bash
uvicorn app.main:app --reload --port 8000
```

プロジェクト束は `apps/api/data/projects/<projectId>/` に原子的に保存されます（`TABSTUDIO_DATA_DIR` で変更可）。JSON は camelCase です。

## テスト

```bash
pytest
```

## 主なエンドポイント

すべて `/api/v1` 配下です。

- `GET /health`
- `GET /projects` / `POST /projects/import/file` / `POST /projects/import/youtube` / `POST /projects/demo`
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

- 解析ジョブの進捗はプロセスメモリ上です。API を再起動するとジョブ ID は失われますが、保存済みプロジェクトは残ります。
- Guitar Pro 書き出しは音の開始と長さを 16 分音符グリッドに量子化し、小節をまたぐ音はタイでつなぎます。ベンドなどの奏法エフェクトは `.gp5` のエフェクトチャンクには展開しません。弦・フレット・チューニング・小節・テンポは出力します。
- 8 弦を超える指定や GP の 7 弦スロットを超える弦の音符は `.gp5` では切り詰めます。
- YouTube 取り込みは `yt-dlp` と ffmpeg が必要です。無い場合は 503 と理由を返します。
