from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from app import __version__


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the local analysis API."""

    data_dir: Path
    version: str = __version__
    api_prefix: str = "/api/v1"


def default_data_dir() -> Path:
    override = os.environ.get("TABSTUDIO_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[1] / "data"


def get_settings(data_dir: Path | None = None) -> Settings:
    return Settings(data_dir=Path(data_dir) if data_dir is not None else default_data_dir())
