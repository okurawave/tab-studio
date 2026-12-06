from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from app import __version__

DEFAULT_BASIC_PITCH_MODEL_URL = (
    "https://raw.githubusercontent.com/spotify/basic-pitch/main/"
    "basic_pitch/saved_models/icassp_2022/nmp.onnx"
)


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the local analysis API."""

    data_dir: Path
    model_cache_dir: Path
    version: str = __version__
    api_prefix: str = "/api/v1"
    basic_pitch_model_path: Path | None = None
    basic_pitch_model_url: str = DEFAULT_BASIC_PITCH_MODEL_URL
    basic_pitch_auto_download: bool = True
    transcription_backend: str = "auto"
    separation_backend: str = "auto"
    ml_device: str = "auto"


def default_data_dir() -> Path:
    override = os.environ.get("TABSTUDIO_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "data"


def default_model_cache_dir() -> Path:
    override = os.environ.get("TABSTUDIO_MODEL_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return (base / "tab-studio" / "models").resolve()


def configured_basic_pitch_model_path() -> Path | None:
    override = os.environ.get("TABSTUDIO_BASIC_PITCH_MODEL_PATH", "").strip()
    if not override:
        return None
    return Path(override).expanduser().resolve()


def configured_basic_pitch_model_url() -> str:
    override = os.environ.get("TABSTUDIO_BASIC_PITCH_MODEL_URL", "").strip()
    return override or DEFAULT_BASIC_PITCH_MODEL_URL


def configured_basic_pitch_auto_download() -> bool:
    raw = os.environ.get("TABSTUDIO_BASIC_PITCH_AUTO_DOWNLOAD", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def configured_transcription_backend() -> str:
    raw = os.environ.get("TABSTUDIO_TRANSCRIPTION_BACKEND", "auto").strip().lower()
    if raw in {"auto", "basic-pitch-onnx", "dsp"}:
        return raw
    return "auto"


def configured_separation_backend() -> str:
    raw = os.environ.get("TABSTUDIO_SEPARATION_BACKEND", "auto").strip().lower()
    if raw in {"auto", "demucs", "dsp", "none"}:
        return raw
    return "auto"


def configured_ml_device() -> str:
    raw = os.environ.get("TABSTUDIO_ML_DEVICE", "auto").strip().lower()
    if raw in {"auto", "cuda", "mps", "cpu"}:
        return raw
    return "auto"


def get_settings(data_dir: Path | None = None) -> Settings:
    return Settings(
        data_dir=Path(data_dir) if data_dir is not None else default_data_dir(),
        model_cache_dir=default_model_cache_dir(),
        basic_pitch_model_path=configured_basic_pitch_model_path(),
        basic_pitch_model_url=configured_basic_pitch_model_url(),
        basic_pitch_auto_download=configured_basic_pitch_auto_download(),
        transcription_backend=configured_transcription_backend(),
        separation_backend=configured_separation_backend(),
        ml_device=configured_ml_device(),
    )
