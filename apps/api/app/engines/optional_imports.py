"""Load optional ML/media packages without making them import-time requirements."""

from __future__ import annotations

import importlib
import shutil
from types import ModuleType


def optional_module(name: str) -> ModuleType | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def command_available(name: str) -> bool:
    return shutil.which(name) is not None


def capability_flags() -> dict[str, bool]:
    return {
        "demucs": module_available("demucs"),
        "basicPitch": module_available("basic_pitch"),
        "librosa": module_available("librosa"),
        "ytDlp": module_available("yt_dlp"),
        "ffmpeg": command_available("ffmpeg"),
    }
