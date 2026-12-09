# Tab Studio

**Local GPU-accelerated AI guitar tablature transcription, practice player, and quick-edit studio.**

Paste a YouTube URL or drop a local audio/video file to automatically separate the guitar stem on your NVIDIA GPU, track beats and chords, transcribe notes into playable guitar TAB with optimal Capo & fingering, practice with synchronized backing tracks and Video PiP, fix any note in one click, and export to Guitar Pro 5 (`.gp5`), MIDI (`.mid`), PDF, or a Colab fine-tuning corpus.

## Key Features

- **6-Stage GPU Transcription Pipeline (`apps/api`)**
  1. **Ingest**: YouTube (`yt-dlp` + `ffmpeg`) or local audio/video upload -> 44.1 kHz `full_mix.wav` + ad-free local `video.mp4` (`<= 720p`) for synced PiP, plus offline synthetic electric/acoustic demo mode.
  2. **Smart Guitar Separation**: Auto-classifies `band_mix` vs `solo_guitar`; runs `htdemucs_6s` on CUDA for band tracks (producing `guitar.wav` + `backing.wav`) and bypasses destructive separation for solo acoustic/guitar tracks.
  3. **Rhythm & Chord Analysis**: Beat/downbeat tracking (`beat_this` on CUDA or `librosa`/DSP fallback) with leading-silence/pickup bar-phase alignment, piecewise-linear `BeatAnchor` sync map, and Viterbi-smoothed guitar chord recognition.
  4. **Pluggable Neural & DSP Note Transcription**: Runs **YourMT3+** (`YPTF.MoE+Multi`, PyTorch CUDA) or **Basic Pitch** (ONNX Runtime, zero TensorFlow) by default, with a hardened harmonic-comb DSP fallback and custom Colab checkpoints in `models/custom/`.
  5. **Soft Music-Theory Priors & Quantizer**: Krumhansl-Kessler local/global key & chord soft priors (preserving high-confidence chromatic/blues notes while filtering low-confidence overtone ghosts), chord strum clustering, adaptive 16th vs 8th-triplet grid selection, ties, rests, and instant tempo-multiplier / beat-offset re-gridding.
  6. **Biomechanical Fingering & Capo Optimizer**: Confidence-weighted Capo `0..7` & alternate tuning ranking (`Standard`, `Half-Step Down`, `Drop D`, `Whole-Step Down`, `DADGAD`, `Open G`, `Open D`) and a Viterbi fretboard solver with wound-string high-fret penalties, universal guitar idioms (power chords, 1-string-skip octaves, double-stops), 4-fret hand-box anchor tracking, and locked user-edit preservation.
- **Songsterr-Inspired Studio UI (`apps/web`)**
  - Crisp **AlphaTab** TAB & standard notation rendering (Bravura SMuFL font, chords, tuplets, ties, articulations, PDF/Print).
  - **Master Sync Audio Engine**: Instant switching between Original Mix, Backing Track (guitar muted), Extracted Guitar, and WebAudio Plucked TAB Synth with `0.5x`–`1.25x` speed, A–B bar looping, and count-in metronome.
  - **Synced Video PiP Dock**: Local video synced to the master audio clock with horizontal Mirror Flip for inspecting cover hand positions.
  - **Frictionless Inline Quick-Edit**: One-click same-pitch string shift (`Alt+Up`/`Alt+Down`), direct fret entry, pitch ±1/±12, articulations, Undo/Redo.
  - **Exporters**: Guitar Pro 5.10 (`.gp5`), Standard MIDI (`.mid`), Backing WAV, and verified Colab training corpus (`data/training_corpus/` + `.zip`).

## Prerequisites (Windows 11)

- **GPU**: NVIDIA GPU (e.g., RTX 3060 Ti 8GB VRAM) with up-to-date NVIDIA drivers (CUDA 12.4 compatible) — CPU fallback is also supported.
- **Node.js**: v20+ (tested on Node v24).
- **uv**: Installed automatically by `scripts/setup.ps1` if not already present (manages Python 3.11 cleanly without Windows Store Python alias conflicts).
- **ffmpeg / ffprobe**: Downloaded automatically into `.tools/ffmpeg/bin/` by `scripts/setup.ps1` if not already on `PATH`.

## Quick Start

### 1. One-Command Setup

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

Optional flags:
- `-CpuOnly` — install CPU PyTorch instead of CUDA `cu124`.
- `-SkipMl` — install only lightweight API + dev dependencies.
- `-SkipFfmpeg` / `-SkipWeb` — skip portable ffmpeg or frontend `npm install`.

### 2. Start Local Dev Servers

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\dev.ps1
```

This prepends `.tools/ffmpeg/bin` to `PATH` and starts both servers:
- **Web Studio**: `http://127.0.0.1:5173`
- **FastAPI Backend**: `http://127.0.0.1:8000` (Swagger UI at `/docs`)

Press `Ctrl+C` to cleanly stop both processes. You can also pass `-ApiOnly` or `-WebOnly`.

## Running Tests & Checks

```powershell
# Backend tests (domain, pipeline, quantizer/fingering, API, GP5/MIDI/corpus exporters)
.\apps\api\.venv\Scripts\pytest.exe apps\api\tests

# Frontend checks
cd apps\web
npm run typecheck
npm test
npm run build
```

## Project Layout

```text
tab-studio/
├── apps/
│   ├── api/                 # FastAPI backend, 6-stage pipeline, GP5/MIDI/corpus exporters
│   │   ├── app/
│   │   ├── tests/
│   │   └── pyproject.toml
│   └── web/                 # React 19 + TypeScript + Tailwind v4 + AlphaTab studio UI
├── scripts/
│   ├── setup.ps1            # Idempotent Windows setup (uv Python 3.11, CUDA PyTorch, ffmpeg, npm)
│   └── dev.ps1              # Launches FastAPI (8000) + Vite (5173) with local ffmpeg on PATH
├── models/
│   ├── cache/               # Runtime downloaded OSS checkpoints (gitignored)
│   └── custom/              # Custom Colab checkpoints + manifest.json schema
├── colab/
│   └── README.md            # Human-in-the-loop Google Colab fine-tuning guide
├── data/                    # Local projects & verified training_corpus (gitignored)
└── .tools/                  # Portable ffmpeg/ffprobe binaries (gitignored)
```

## Custom Colab Models

See [colab/README.md](colab/README.md) to train on your verified `data/training_corpus/` pairs + GuitarSet/SynthTab in Google Colab, and [models/custom/README.md](models/custom/README.md) for the `manifest.json` drop-in schema.
