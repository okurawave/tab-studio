from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy import signal

from app.domain.models import RawNoteEvent
from app.pipeline.dsp import get_torch_device, load_audio


class CustomModelManifest(BaseModel):
    """Schema matching `models/custom/README.md` for Colab-trained guitar checkpoints."""

    id: str = ""
    display_name: str = ""
    name: str = ""  # Legacy alias for display_name
    version: str = "1.0.0"
    backend: Literal["onnx", "torch", "pytorch", "torchscript"] = "onnx"
    format: str | None = None  # Legacy alias for backend
    checkpoint: str = "model.onnx"
    architecture: str = "guitar_onset_frame"
    description: str = "Custom fine-tuned guitar transcription checkpoint"
    sample_rate: int = Field(default=22050, gt=0)
    n_fft: int = Field(default=2048, gt=0)
    hop_length: int = Field(default=512, gt=0)
    n_bins: int = Field(default=192, gt=0)
    input_type: Literal["cqt", "mel", "waveform"] = "cqt"
    output_type: Literal["midi_onset_frame", "string_fret_frame"] = "midi_onset_frame"
    min_midi: int = Field(default=40, ge=24, le=84)
    max_midi: int = Field(default=88, ge=40, le=108)
    onset_threshold: float = Field(default=0.5, ge=0.05, le=0.99)
    frame_threshold: float = Field(default=0.35, ge=0.05, le=0.99)
    supports_string_hints: bool = False
    tuning_default: str | None = "Standard"
    trained_on: list[str] = Field(default_factory=list)
    created_at: str | None = None

    @model_validator(mode="after")
    def _normalize_aliases(self) -> CustomModelManifest:
        if self.format and self.backend == "onnx" and self.format in ("onnx", "torch", "pytorch", "torchscript"):
            self.backend = self.format  # type: ignore[assignment]
        if not self.display_name and self.name:
            self.display_name = self.name
        if not self.name and self.display_name:
            self.name = self.display_name
        if self.max_midi < self.min_midi:
            raise ValueError("max_midi must be >= min_midi")
        return self

    @property
    def num_pitches(self) -> int:
        return self.max_midi - self.min_midi + 1

    @property
    def is_onnx(self) -> bool:
        return self.backend == "onnx"


def resolve_custom_models_dir(custom_models_dir: Path | str | None = None) -> Path:
    """Resolve `models/custom` directory via argument, env var, or repo root search."""
    if custom_models_dir is not None:
        return Path(custom_models_dir)
    env_dir = os.environ.get("TABSTUDIO_CUSTOM_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "models" / "custom"
        if cand.is_dir():
            return cand
    return Path.cwd() / "models" / "custom"


def _prepare_model_input(mono: np.ndarray, sr: int, manifest: CustomModelManifest) -> np.ndarray:
    """Prepare float32 model input tensor matching manifest `input_type`."""
    if manifest.input_type == "waveform":
        return mono.astype(np.float32)[np.newaxis, :]  # (1, T)

    nperseg = min(manifest.n_fft, max(64, len(mono)))
    noverlap = max(0, nperseg - manifest.hop_length)
    _, _, zxx = signal.stft(
        mono.astype(np.float32),
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=manifest.n_fft,
        padded=True,
        boundary="zeros",
    )
    mag = np.log1p(np.abs(zxx)).astype(np.float32)  # (F, T)
    if mag.shape[0] >= manifest.n_bins:
        feat = mag[: manifest.n_bins, :]
    else:
        feat = np.pad(mag, ((0, manifest.n_bins - mag.shape[0]), (0, 0)))
    return feat[np.newaxis, :, :]  # (1, n_bins, T)


def _decode_onset_frame_probs(
    onset_probs: np.ndarray,
    frame_probs: np.ndarray,
    manifest: CustomModelManifest,
) -> list[RawNoteEvent]:
    """Decode (P, T) onset and frame probability matrices into RawNoteEvent list."""
    onset_probs = np.asarray(onset_probs, dtype=np.float32)
    frame_probs = np.asarray(frame_probs, dtype=np.float32)
    if onset_probs.ndim == 3:
        onset_probs = onset_probs[0]
    if frame_probs.ndim == 3:
        frame_probs = frame_probs[0]
    # Support either (P, T) or (T, P)
    if onset_probs.shape[0] != manifest.num_pitches and onset_probs.shape[1] == manifest.num_pitches:
        onset_probs = onset_probs.T
        frame_probs = frame_probs.T

    n_pitches, n_frames = frame_probs.shape
    frame_dt = manifest.hop_length / float(manifest.sample_rate)
    min_frames = max(2, int(round(0.045 / frame_dt)))
    events: list[RawNoteEvent] = []

    for p in range(n_pitches):
        midi = manifest.min_midi + p
        t = 0
        while t < n_frames:
            if onset_probs[p, t] >= manifest.onset_threshold or (
                frame_probs[p, t] >= manifest.frame_threshold
                and (t == 0 or frame_probs[p, t - 1] < manifest.frame_threshold)
            ):
                start_t = t
                t += 1
                while t < n_frames and frame_probs[p, t] >= manifest.frame_threshold:
                    if t > start_t + min_frames and onset_probs[p, t] >= manifest.onset_threshold:
                        break
                    t += 1
                if t - start_t >= min_frames:
                    conf = float(np.max(frame_probs[p, start_t:t]))
                    events.append(
                        RawNoteEvent(
                            onset_sec=round(start_t * frame_dt, 4),
                            offset_sec=round(t * frame_dt, 4),
                            pitch_midi=int(midi),
                            confidence=round(float(np.clip(conf, 0.1, 0.99)), 3),
                        )
                    )
            else:
                t += 1

    events.sort(key=lambda e: (e.onset_sec, e.pitch_midi))
    return events


class CustomCheckpointTranscriber:
    """Pluggable Colab-trained custom ONNX or PyTorch checkpoint transcriber."""

    kind: str = "custom"

    def __init__(self, model_dir: Path, manifest: CustomModelManifest) -> None:
        self.model_dir = model_dir
        self.manifest = manifest
        self.checkpoint_path = model_dir / manifest.checkpoint
        slug = manifest.id.strip() or model_dir.name
        self.id = slug if slug.startswith("custom:") else f"custom:{slug}"
        self.name = manifest.display_name.strip() or f"Custom: {model_dir.name}"
        self.description = manifest.description

    def is_available(self) -> bool:
        if not self.checkpoint_path.is_file():
            return False
        if self.manifest.is_onnx:
            return importlib.util.find_spec("onnxruntime") is not None
        return importlib.util.find_spec("torch") is not None

    def preferred_device(self) -> str:
        if self.manifest.is_onnx:
            try:
                import onnxruntime as ort

                if "CUDAExecutionProvider" in ort.get_available_providers():
                    return "cuda:0"
            except Exception:
                pass
            return "cpu"
        device, _ = get_torch_device()
        return device

    def transcribe(
        self,
        guitar_wav_path: Path | str,
        prefer_gpu: bool = True,
    ) -> tuple[list[RawNoteEvent], str]:
        mono, sr = load_audio(guitar_wav_path, target_sr=self.manifest.sample_rate, mono=True)
        feat = _prepare_model_input(mono, sr, self.manifest)

        if self.manifest.is_onnx:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            device_used = "cpu"
            if prefer_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                device_used = "cuda:0"
            sess = ort.InferenceSession(str(self.checkpoint_path), providers=providers)
            input_name = sess.get_inputs()[0].name
            outputs = sess.run(None, {input_name: feat})
            if len(outputs) >= 2:
                onset_probs, frame_probs = outputs[0], outputs[1]
            else:
                frame_probs = outputs[0]
                onset_probs = frame_probs
            return _decode_onset_frame_probs(onset_probs, frame_probs, self.manifest), device_used

        import torch

        device_used = "cuda:0" if (prefer_gpu and torch.cuda.is_available()) else "cpu"
        device = torch.device(device_used)
        model = torch.jit.load(str(self.checkpoint_path), map_location=device)
        model.eval()
        with torch.no_grad():
            inp = torch.from_numpy(feat).to(device)
            out = model(inp)
            if isinstance(out, (tuple, list)) and len(out) >= 2:
                onset_probs = out[0].detach().cpu().numpy()
                frame_probs = out[1].detach().cpu().numpy()
            else:
                frame_probs = out.detach().cpu().numpy()
                onset_probs = frame_probs
        return _decode_onset_frame_probs(onset_probs, frame_probs, self.manifest), device_used


def discover_custom_transcribers(
    custom_models_dir: Path | str | None = None,
) -> list[CustomCheckpointTranscriber]:
    """Scan `models/custom/*/manifest.json` and return discovered custom transcribers."""
    root = resolve_custom_models_dir(custom_models_dir)
    if not root.is_dir():
        return []
    found: list[CustomCheckpointTranscriber] = []
    for manifest_path in sorted(root.glob("*/manifest.json")):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = CustomModelManifest.model_validate(payload)
            transcriber = CustomCheckpointTranscriber(manifest_path.parent, manifest)
            if transcriber.checkpoint_path.is_file():
                found.append(transcriber)
        except Exception:
            continue
    return found
