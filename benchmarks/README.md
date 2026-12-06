# Tab Studio Transcription Benchmark Suite

Reproducible evaluation harness for measuring Tab Studio's end-to-end transcription accuracy, export fidelity (`.mid` / `.gp5`), and runtime speed across deterministic synthetic cases and external real-audio datasets (JSON / GuitarSet JAMS).

## Quickstart

### Prerequisites

Install `apps/api` with dev dependencies (and optionally `pyguitarpro` for `.gp5` binary re-parsing):

```bash
pip install -e "apps/api[dev,benchmark]"
```

- `ffmpeg` on `PATH` is required only for the `youtube_compressed` case (automatically skipped with a recorded reason when absent).
- `pyguitarpro` is required only for re-parsing `gp5_export` (automatically marked `status: "unavailable"` with an explicit reason when absent).

### Run the Standard Suite

Run against `apps/api` in-process via FastAPI `TestClient` (default):

```bash
python -m benchmarks run
```

Run against a live `apps/api` server:

```bash
python -m benchmarks run --api-url http://127.0.0.1:8000
```

Useful options:

```bash
# List built-in cases
python -m benchmarks list-cases

# Run a subset of cases and persist generated audio under benchmarks/output/audio
python -m benchmarks run --cases sine_basic,ks_clean_mono --keep-audio

# Evaluate a specific fingering generation mode
python -m benchmarks run --generation-mode OriginalReproduction

# Choose the transcription and separation backends (sent to POST /projects/import/file)
python -m benchmarks run --transcription-backend basic-pitch-onnx --separation-backend dsp
python -m benchmarks run --transcription-backend basic-pitch-onnx --separation-backend none
python -m benchmarks run --transcription-backend dsp --separation-backend dsp

# Choose AAC instead of Opus for youtube_compressed
python -m benchmarks run --youtube-codec aac --youtube-bitrate 96k
```

`--transcription-backend` is `auto`, `basic-pitch-onnx`, or `dsp`. `--separation-backend` is `auto`, `demucs`, `dsp`, or `none`. `none` skips source separation and passes the original mix through as the guitar stem (`activeBackends.StemSeparation = none-bypass`). That choice is not a fallback. Omit either flag to leave the server's configured default in place.

Each result JSON records `requested_backends`, `active_backends`, `fallback_used`, and `fallback_reasons` at the run level and on every completed case.

Outputs are written to `benchmarks/output/results.json` and `benchmarks/output/report.md` (both excluded via `.gitignore`).

### Compare Two Runs (Before vs After / DSP vs ML)

```bash
python -m benchmarks compare baseline.json candidate.json
python -m benchmarks compare baseline.json candidate.json --md-out diff.md --json-out diff.json
python -m benchmarks compare baseline.json candidate.json --layer raw_transcription
```

Delta convention: `Δ = candidate - baseline`. Lower is better for `FP`, `FN`, `|BPM Err|`, and `RTF`; higher is better for F1 and accuracy metrics.

### Run Unit Tests

```bash
pytest apps/api/tests benchmarks/tests
```

---

## Standard 6-Case Suite

All synthetic cases are deterministically seeded (44.1 kHz, 16-bit stereo WAV, 100 ms preroll) with full ground-truth annotations (`onset_ms`, `offset_ms`, `midi`, `string`, `fret`, `voice`, `bpm`, `beats_ms`, `chords`, `voicing_groups`):

| Case ID | Description | BPM | Bars | GT Notes | Voicing Groups |
|---|---|---:|---:|---:|---:|
| `sine_basic` | Pure sine-wave mid-register guitar melody (E3–G4) sanity check | 120.0 | 2 | 8 | 0 |
| `ks_clean_mono` | Karplus-Strong clean monophonic Em pentatonic riff (E2–G4) | 120.0 | 4 | 23 | 0 |
| `ks_arpeggio_chords` | Karplus-Strong arpeggio + 4-voice strummed chords (`Em-C-G-D`) | 100.0 | 4 | 32 | 4 |
| `ks_overdrive_power` | `tanh` overdrive (`drive=5.0`) + cabinet BPF power-chord rock riff with palm mutes | 140.0 | 4 | 56 | 28 |
| `ks_band_mix` | Band mix: right-panned mildly driven guitar + KS bass + kick/snare/hi-hat | 120.0 | 4 | 24 | 4 |
| `youtube_compressed` | `ks_band_mix` re-encoded via `ffmpeg` (Opus 96 kbps `.ogg`, AAC fallback) | 120.0 | 4 | 24 | 4 |

---

## Metric Definitions (All 11 Metrics)

All note-level and beat-level pairings use **optimal 1-to-1 bipartite matching** (`scipy.optimize.linear_sum_assignment`), strictly maximizing match count and breaking ties by minimizing total timing error.

1. **`pitch_f1` (Pitch F1)**: Frame-level multi-pitch micro-averaged F1 on a `10 ms` hop grid across the piece duration (`MIREX` / `mir_eval.multipitch` convention). At each frame $t$, active integer MIDI pitch sets $G_t$ and $P_t$ contribute $\text{TP} = \sum_t |G_t \cap P_t|$, $\text{FP} = \sum_t |P_t \setminus G_t|$, $\text{FN} = \sum_t |G_t \setminus P_t|$.
2. **`onset_f1` (Onset F1)**: 1-to-1 note-onset timestamp matching ignoring pitch. Primary tolerance: **±50 ms** (`onset_f1`); reference tolerance: **±100 ms** (`onset_f1_100ms`).
3. **`note_f1` (Note F1)**: 1-to-1 matching requiring exact MIDI pitch (`pred.midi == gt.midi`) and onset within **±50 ms** (`mir_eval.transcription` onset-only standard). Also records `f1_100ms` and `pitch_class_f1` in detailed metrics.
4. **`note_f1_with_offset` (Note F1 with Offset)**: 1-to-1 matching following `mir_eval.transcription`:
   - `pred.midi == gt.midi`
   - `|pred.onset_ms - gt.onset_ms| <= 50 ms`
   - `|pred.offset_ms - gt.offset_ms| <= max(50 ms, 0.20 * gt.duration_ms)`
5. **`tablature_f1` (Tablature F1)**: 1-to-1 matching requiring exact MIDI pitch, onset within **±50 ms**, AND exact `(string, fret)` match. Reported as `null` (`applicable: false`) for layers without fingering metadata (e.g., Standard MIDI).
6. **`false_positives` (FP)**: Unmatched predicted notes under the primary `note_f1` (±50 ms, exact MIDI) criterion (`pred_count - matched`).
7. **`false_negatives` (FN)**: Unmatched ground-truth notes under the primary `note_f1` (±50 ms, exact MIDI) criterion (`gt_count - matched`).
8. **`bpm_error` (BPM Error)**:
   - `signed_error_bpm = estimated_bpm - ground_truth_bpm`
   - `abs_error_bpm = |signed_error_bpm|`
   - `rel_error_pct = (signed_error_bpm / ground_truth_bpm) * 100`
9. **`beat_f1` (Beat F1)**: 1-to-1 beat timestamp matching within **±70 ms** (`mir_eval.beat.f_measure` standard).
10. **`voicing_accuracy` (Voicing Accuracy)**: Evaluated across ground-truth chord voicing groups (simultaneous attacks of ≥2 notes). For each group $g$, predicted pitches within `[window_start - 50ms, window_end + 50ms]` form $\hat{V}_g$, and primary `voicing_accuracy` is the mean Jaccard agreement $\frac{|V_g \cap \hat{V}_g|}{|V_g \cup \hat{V}_g|}$ (also records `exact_match_rate`, `chord_tone_recall`, and `pitch_class_jaccard`). Marked `applicable: false` (`null`) on monophonic cases.
11. **`rtf` (Real-Time Factor)**: `processing_time_ms / audio_duration_ms` (wall-clock pipeline time for `raw_transcription`; export latency for `midi_export` / `gp5_export`, plus `total_rtf`).

Extended fields (also in each layer `summary`, the Markdown report, and `aggregates.by_condition`):

- **Precision / Recall** for Pitch, Onset (±50 ms), Note, Note+Offset, and Tablature: `pitch_precision` / `pitch_recall`, `onset_precision` / `onset_recall`, `note_precision` / `note_recall`, `note_offset_precision` / `note_offset_recall`, `tablature_precision` / `tablature_recall`.
- **`low_freq_recall`**: Note-criterion recall of ground-truth notes at MIDI <= 51, the band below 160 Hz (MIDI 51 ≈ 155.6 Hz, MIDI 52 ≈ 164.8 Hz). `null` when the case has no such notes.
- **`string_fret_accuracy`**: exact `(string, fret)` rate among notes that already match in MIDI pitch and onset (±50 ms).
- **`peak_ram_mb`**: process RSS of an in-process TestClient run. The case/run object is `{peak_rss_mb, increment_mb, ...}` (peak during the case, and peak minus RSS at case start). Layer summaries store the peak RSS as a scalar `peak_ram_mb` and the delta as `peak_ram_increment_mb`. Against a live HTTP server (`--api-url`) both RAM fields are JSON `null`; client RSS is not the API process.
- **`peak_vram_mb`**: process GPU memory via `nvidia-smi` (includes ONNX Runtime, not only the PyTorch allocator) when this run can use CUDA. On a CPU environment this is JSON `null`, and `peak_vram_note` states that CUDA is not available. If `nvidia-smi` cannot be queried, a PyTorch-only figure is labeled as such instead of being reported as total VRAM.
- **Playing-condition tags**: `clean_mono`, `chords_arpeggio`, `overdrive`, `band_mix`, `compressed`, `sine`. Macro means are under `aggregates.by_condition`.
- **`oracle_fingering`**: the ground-truth note list is passed straight to `viterbi-dp`. Its `tablature_f1` and `string_fret_accuracy` measure fingering error without note-detection error. Aggregated under `aggregates.oracle_fingering`.

---

## 3-Layer Evaluation (Raw vs MIDI vs GP5)

Every case is evaluated independently across three layers to isolate transcription errors from export-time quantization, BPM rounding, tie splitting, or string collisions:

- **`raw_transcription`**: Direct `GET /api/v1/projects/{id}` JSON output (events + fingering layer + `timelineSync`).
- **`midi_export`**: Re-parsed bytes from `POST /api/v1/projects/{id}/export/midi` (SMF Format 1) aligned to the project's `tempoMap[0].realTimeMs` origin, with explicit `delta_vs_raw`.
- **`gp5_export`**: Re-parsed bytes from `POST /api/v1/projects/{id}/export/gp5` via `pyguitarpro` (with tie merging across beats/barlines) aligned to `tempoMap[0].realTimeMs`, with explicit `delta_vs_raw`.

---

## Adding Real-Audio Datasets (JSON / GuitarSet JAMS)

Run against a local directory of audio + annotation files:

```bash
# Auto-detect JSON or JAMS format
python -m benchmarks run --dataset /path/to/my-dataset

# Explicitly load GuitarSet-style WAV + .jams files
python -m benchmarks run --dataset /path/to/guitarset --dataset-format jams
```

### Custom JSON Dataset Format

Place `<case_name>.wav` (or `.flac`/`.ogg`/`.m4a`/`.mp3`) alongside `<case_name>.json` (or include a `manifest.json` mapping `{"cases": [{"audio": "...", "annotation": "..."}]}`):

```json
{
  "case_id": "my_riff_01",
  "description": "Real acoustic recording",
  "bpm": 120.0,
  "beats_ms": [100.0, 600.0, 1100.0, 1600.0],
  "duration_ms": 4000.0,
  "sample_rate": 44100,
  "instrument_kind": "Guitar",
  "tuning_pitches": [40, 45, 50, 55, 59, 64],
  "notes": [
    {"onset_ms": 100.0, "offset_ms": 550.0, "midi": 52, "string": 4, "fret": 2, "voice": 0}
  ],
  "chords": [
    {"symbol": "Em", "start_ms": 100.0, "end_ms": 2100.0}
  ]
}
```

If `voicing_groups` is omitted, simultaneous notes within 35 ms are clustered automatically.

### GuitarSet JAMS Loader

`JamsDatasetLoader` natively parses `.jams` files containing `note_midi` blocks (mapping GuitarSet's `data_source` `"0"`–`"5"` to strings `6`–`1` and deriving frets from `tuning_pitches`), `beat`/`beat_position`, `tempo`, and `chord`/`chord_harte` namespaces, pairing `<stem>.jams` with `<stem>.wav`, `<stem>_mix.wav`, `<stem>_mic.wav`, or `<stem>_hex_cln.wav`.
