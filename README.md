# Tab Studio（仮称）

AIと人間の共同採譜によって、YouTube動画や音声・動画ファイルからギター・ベースのTAB譜作成、耳コピ、演奏練習までを一つで完結させる総合ワークベンチ。

## 設計ドキュメント

企画・設計の索引です。Phase 1 の実装は `apps/api`（FastAPI）と `apps/web`（React）にあります。

- [企画書・コンセプトドキュメント](docs/concept.md) — ビジョン、入力、自動採譜、映像活用、生成モード、編集、練習、出力、継続改善の全体像
- [技術的難易度マップと4段階ロードマップ](docs/roadmap.md) — 機能別の難易度評価、Phase 1〜4の段階計画、Phase 1から守る設計原則
- [中核ドメインモデル定義](docs/domain-model.md) — 実装非依存のエンティティ設計（時間同期、シンボル楽譜、候補・確信度、運指レイヤー、編集制約）
- [Phase 1（MVP）UX・操作要件仕様](docs/mvp-ux-spec.md) — 耳コピ＆練習ワークベンチのユーザーフロー、画面構成、ショートカット・非同期処理要件
- [実行形態・技術選定の検証ガイド](docs/tech-selection.md) — ローカル／ハイブリッド実行形態比較、YouTube制約整理、コンポーネント別選定基準とPoC計画
- [Phase 1 技術アーキテクチャ・API契約仕様](docs/architecture.md) — ローカルWeb UI（React/TS）＋分離解析バックエンド（Python/FastAPI）のモノレポ構成、ワイヤ契約、REST/SSE API、エンジン設計

## Phase 1 をローカルで起動する

API と Web は別プロセスです。Web の開発サーバーは `/api` を `http://127.0.0.1:8000` へプロキシします。

### API（Python 3.11 / 3.12 対応）

`librosa` と `soundfile` は標準依存に含まれます。Basic Pitch 採譜は TensorFlow に依存せず **ONNX Runtime**（`onnxruntime`）で動作します。

```bash
cd apps/api
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[onnx,dev]"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

任意の機能別 extras（必要なものだけ導入可能）:

- **ONNX 採譜のみ（軽量・推奨）**: `pip install -e ".[onnx]"`（エイリアス: `.[transcription]`）
  - 初回採譜時に Basic Pitch 公式 ONNX モデル（`nmp.onnx`）を `~/.cache/tab-studio/models/basic-pitch/nmp.onnx` へ自動キャッシュします。
  - ローカル配置済みのモデルを使う場合は `TABSTUDIO_BASIC_PITCH_MODEL_PATH=/path/to/nmp.onnx` を指定します。
- **音源分離（Demucs + PyTorch、`cuda` / `mps` / `cpu` 自動判別）**: `pip install -e ".[separation]"`
  - CPU 専用マシンで CUDA 版 PyTorch の大容量ダウンロードを避けたい場合:
    `pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[separation]"`
- **YouTube 取り込み（`yt-dlp` 独立）**: `pip install -e ".[youtube]"`
- **すべての ML / YouTube 拡張を一括導入**: `pip install -e ".[ml]"`

バックエンド切替・環境変数:

- `TABSTUDIO_TRANSCRIPTION_BACKEND`: `auto`（既定） / `basic-pitch-onnx` / `dsp`
- `TABSTUDIO_SEPARATION_BACKEND`: `auto`（既定） / `demucs` / `dsp` / `none`（分離せず原音をギターステムとして渡す。`activeBackends.StemSeparation` は `none-bypass`。フォールバックではない）
- `TABSTUDIO_ML_DEVICE`: `auto`（既定: `cuda` → `mps` → `cpu`） / `cuda` / `mps` / `cpu`
- `TABSTUDIO_MODEL_CACHE_DIR` / `TABSTUDIO_BASIC_PITCH_MODEL_PATH` / `TABSTUDIO_BASIC_PITCH_AUTO_DOWNLOAD`

`GET /api/v1/health` はパッケージ有無だけでなく、ONNX モデル準備状況・読み込み可否・軽量推論プローブ結果（`onnxModelReady`, `inferenceVerified`, `device`, `reason`）を返します。解析時に ML が利用できず DSP にフォールバックした場合は、レスポンスの `fallbackUsed` / `fallbackReasons` / `activeBackends` および Web UI の警告バナーに明示されます。

`ffmpeg` が無い環境でも WAV / FLAC / OGG の取り込みと解析は動きます。MP3 書き出しは WAV にフォールバックし、`X-Export-Fallback: wav` と `X-Export-Format: wav` を返します。

テスト:

```bash
cd apps/api
source .venv/bin/activate
pytest
```

### Web

```bash
cd apps/web
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

ブラウザで <http://127.0.0.1:5173> を開きます。

```bash
npm run typecheck
npm test
npm run build
```

採譜ベンチマーク（`benchmarks/`）は `python -m benchmarks run --transcription-backend dsp --separation-backend none` のようにバックエンドを指定して実行できます。指標と手順は [benchmarks/README.md](benchmarks/README.md) を参照してください。
