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

### API

```bash
cd apps/api
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

任意の ML 拡張（`demucs` / `basic-pitch` / `librosa` / `yt-dlp` / `soundfile`）:

```bash
pip install -e ".[ml]"
```

`ffmpeg` が無い環境でも WAV の取り込みと解析は動きます。MP3 書き出しは WAV にフォールバックし、`X-Export-Fallback: wav` と `X-Export-Format: wav` を返します。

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
