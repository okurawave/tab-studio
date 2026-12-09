# Custom Colab Models (`models/custom/`)

Drop fine-tuned guitar transcription checkpoints trained on Google Colab (or locally) into subdirectories under `models/custom/<model_id>/`. Tab Studio automatically discovers every valid subdirectory at startup and exposes it via `GET /api/models` and the transcriber selector in the web UI.

> Large weight files (`*.onnx`, `*.pt`, `*.safetensors`, `*.ckpt`, `*.bin`) are excluded by `.gitignore` so you can iterate on local checkpoints without bloating Git history.

## Directory Layout

```text
models/
└── custom/
    ├── README.md
    └── my-guitar-lora-v1/
        ├── manifest.json
        └── model.onnx          # or model.pt
```

## `manifest.json` Schema

Each model folder must contain a `manifest.json` file describing the checkpoint format, audio front-end parameters, and inference thresholds:

```json
{
  "id": "my-guitar-lora-v1",
  "display_name": "My Acoustic & Rock Guitar v1",
  "version": "1.0.0",
  "backend": "onnx",
  "checkpoint": "model.onnx",
  "architecture": "guitar_onset_frame",
  "description": "Fine-tuned on GuitarSet + personal verified Tab Studio corpus",
  "sample_rate": 22050,
  "hop_length": 512,
  "input_type": "cqt",
  "output_type": "midi_onset_frame",
  "min_midi": 40,
  "max_midi": 88,
  "onset_threshold": 0.5,
  "frame_threshold": 0.35,
  "supports_string_hints": false,
  "tuning_default": "Standard",
  "trained_on": [
    "GuitarSet",
    "tab-studio-corpus"
  ],
  "created_at": "2026-12-08T00:00:00Z"
}
```

### Field Reference

| Field | Required | Type | Description |
| --- | --- | --- | --- |
| `id` | Yes | `string` | Unique identifier (lowercase letters, numbers, `-`, `_`). Defaults to directory name if omitted. |
| `display_name` | Yes | `string` | Human-friendly name displayed in the Tab Studio UI. |
| `version` | No | `string` | Semantic version or run tag (e.g. `"1.0.0"`). |
| `backend` | Yes | `"onnx" \| "torch"` | Inference runtime (`"onnx"` uses `onnxruntime`; `"torch"` uses PyTorch on CUDA/CPU). |
| `checkpoint` | Yes | `string` | Relative filename inside this model folder (e.g. `"model.onnx"` or `"model.pt"`). |
| `architecture` | No | `string` | Model architecture hint (e.g. `"guitar_onset_frame"`, `"tabcnn"`, `"yourmt3_lora"`). |
| `sample_rate` | No | `integer` | Target audio sample rate in Hz (default `22050`). |
| `n_fft` | No | `integer` | STFT FFT window size in samples (default `2048`). |
| `hop_length` | No | `integer` | Frame hop size in samples (default `512`). |
| `n_bins` | No | `integer` | Number of spectral feature bins expected by the model (default `192`). |
| `input_type` | No | `"cqt" \| "mel" \| "waveform"` | Audio feature representation expected by the model. |
| `output_type` | No | `"midi_onset_frame" \| "string_fret_frame"` | Whether the model predicts pitch onset/frame rolls or direct 6-string × fret probabilities. |
| `min_midi` / `max_midi` | No | `integer` | MIDI pitch range covered by the output head (standard 24-fret guitar: `40`–`88`). |
| `onset_threshold` | No | `float` | Threshold in `[0, 1]` for onset activation peak picking. |
| `frame_threshold` | No | `float` | Threshold in `[0, 1]` for active note sustain frames. |
| `supports_string_hints` | No | `boolean` | Set `true` if the model outputs `string_hint` / `fret_hint` predictions per note. |
| `description` | No | `string` | Short notes about dataset mix, style strengths, or training epoch. |

## Verification

After placing `manifest.json` and your checkpoint into `models/custom/<model_id>/`:

1. Start Tab Studio (`.\scripts\dev.ps1`).
2. Check `GET http://127.0.0.1:8000/api/models` — your model should appear in `available_transcribers`.
3. Select it on the Home screen (or via `POST /api/projects/{id}/reanalyze`) to transcribe using your custom weights.

See [colab/README.md](../../colab/README.md) for the full Google Colab training and export workflow.
