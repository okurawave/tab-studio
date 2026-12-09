# Google Colab Fine-Tuning Workflow (`colab/`)

Tab Studio includes a built-in **human-in-the-loop training flywheel**: every time you correct a transcribed TAB (shifting strings, fixing frets, removing ghost notes, setting the right capo), you can export the verified `(audio, score)` pair and use it to fine-tune a custom guitar transcription model on Google Colab GPUs (T4 / L4 / A100).

## 1. Collect Verified Pairs in Tab Studio

1. Transcribe a YouTube URL or local audio file in Tab Studio.
2. Correct any notes in the inline Quick-Edit popover (same-pitch string shifts, fret edits, deletions, articulations) and confirm the Capo / Tuning setup. Edited notes are automatically tagged with `"user_locked": true`.
3. Export the verified training pair using either:
   - **Save to local corpus**: Click **Colab教師データ保存** in the Export menu (`POST /api/projects/{project_id}/save-to-corpus`), which writes to `data/training_corpus/<project_id>/`.
   - **Download ZIP bundle**: Click **Corpus ZIP** (`GET /api/projects/{project_id}/export/corpus_zip`) for direct upload to Google Drive / Colab.

### Corpus Bundle Layout

Each saved project directory (or ZIP archive) contains:

```text
data/training_corpus/<project_id>/
├── guitar.wav             # Isolated guitar stem (or solo guitar audio), 44.1 kHz
├── full_mix.wav           # Full mix audio, 44.1 kHz
├── beat_map.json          # PPQ, BPM, time signature, tempo_multiplier, beat_offset, beat_anchors
├── verified_score.json    # Canonical GuitarScore JSON (measures, beats, notes, user_locked, chords)
├── verified_score.gp5     # Guitar Pro 5.10 binary score
└── metadata.json          # Schema version, tuning, capo, note counts, locked_note_count, analysis info
```

## 2. Combine with Public Guitar Datasets on Colab

To generalize well across playing styles without overfitting to a small personal set, combine your `data/training_corpus/` pairs with public guitar transcription datasets:

| Dataset | Focus | Annotations | Typical Role |
| --- | --- | --- | --- |
| **GuitarSet** | 360 solo acoustic performances (comping + soloing) | Hexaphonic per-string JAMS (pitch, string, fret, chords, beats) | Base acoustic & string-fret supervision |
| **SynthTab** | Large-scale synthetic electric & acoustic guitar renders | Exact per-string TAB + MIDI + multi-tone variations | Pre-training & tone/amp invariance |
| **EGDB** / **GAPS** | Real electric & classical/acoustic recordings | Note-level & string-level TAB labels | Real pickup/distortion domain bridge |
| **Tab Studio `training_corpus/`** | Your target songs & verified edits | `guitar.wav`, `beat_map.json`, `verified_score.json` (`user_locked`) | High-weight domain fine-tuning |

## 3. Recommended Colab Training Loop

1. **Upload corpus to Google Drive**:
   Place exported ZIPs or folders under `MyDrive/tab-studio/training_corpus/`.
2. **Create a Colab GPU notebook** (Runtime -> Change runtime type -> **T4 / L4 / A100 GPU**):
   - Mount Drive (`google.colab.drive.mount('/content/drive')`).
   - Install `torch`, `torchaudio`, `librosa`, `soundfile`, `onnx`, `onnxscript`.
3. **Convert `verified_score.json` + `beat_map.json` into frame targets**:
   - Map each note's `start_tick` / `duration_tick` to seconds via piecewise-linear interpolation over `beat_map.json["beat_anchors"]`.
   - Convert `(string_number, fret)` + `setup.open_strings_midi` + `setup.capo_fret` to both MIDI pitch targets (`40..88`) and optional 6-string × 25-fret multi-label targets.
   - Apply a higher loss weight (e.g., `2.0x`) on measures containing `user_locked == true` notes so your manual corrections strongly guide fine-tuning.
4. **Fine-tune & Evaluate**:
   - Start from a pre-trained onset/frame or TabCNN/YourMT3 checkpoint.
   - Keep 15–20% of songs as a held-out validation split (split by song, never by bar).
   - Track frame F1, onset F1 (50 ms tolerance), and string/fret playability accuracy.
5. **Export for Local Windows Inference**:
   - **Recommended (ONNX)**: Export with `torch.onnx.export(..., opset_version=17)` to `model.onnx` so Tab Studio runs fast via `onnxruntime` without extra model class dependencies.
   - **Alternative (PyTorch)**: Save TorchScript (`torch.jit.script` / `torch.jit.trace`) as `model.pt`.

## 4. Install Weights Back into Tab Studio

1. Download your exported `model.onnx` (or `model.pt`) from Colab.
2. Create a folder `models/custom/<your_model_id>/` in this repository.
3. Place the checkpoint and a matching `manifest.json` inside that folder (see [models/custom/README.md](../models/custom/README.md) for the full schema).
4. Restart or refresh Tab Studio and verify your model appears in `GET /api/models` and the Home screen model picker.
