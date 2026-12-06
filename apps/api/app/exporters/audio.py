from __future__ import annotations

import io
import tempfile
import wave
from pathlib import Path
from typing import Literal, assert_never

import numpy as np

from app.domain.models import Project, StemRole
from app.engines.dsp import ensure_stereo, match_length
from app.engines.media import encode_mp3_ffmpeg, ffmpeg_available, read_wav
from app.storage.repository import ProjectRepository

ExportMode = Literal["stem", "backing_no_guitar", "custom_mix"]
ExportFormat = Literal["wav", "mp3"]

_GUITAR_ROLES = {StemRole.GUITAR, StemRole.GUITAR_LEAD, StemRole.GUITAR_RHYTHM}


class ExportError(Exception):
    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def export_audio(
    project: Project,
    repo: ProjectRepository,
    mode: ExportMode,
    stem_id: str | None,
    stem_gains: dict[str, float] | None,
    audio_format: ExportFormat,
) -> tuple[bytes, str, str, dict[str, str]]:
    """Return bytes, media type, filename, and extra headers."""
    audio, sample_rate = _render(project, repo, mode, stem_id, stem_gains)
    filename_base = _safe_name(project.title or "tab-studio")
    wav_bytes = _wav_bytes(audio, sample_rate)
    if audio_format == "wav":
        return wav_bytes, "audio/wav", f"{filename_base}.wav", _delivery_headers("wav", audio_format)
    if audio_format == "mp3":
        if not ffmpeg_available():
            return wav_bytes, "audio/wav", f"{filename_base}.wav", _delivery_headers("wav", audio_format)
        mp3 = _wav_bytes_to_mp3(wav_bytes)
        return mp3, "audio/mpeg", f"{filename_base}.mp3", _delivery_headers("mp3", audio_format)
    assert_never(audio_format)


def _delivery_headers(delivered: ExportFormat, requested: ExportFormat) -> dict[str, str]:
    """Name the bytes actually returned.

    ``X-Export-Format`` is always ``wav`` or ``mp3``. ``X-Export-Fallback`` is
    set to that same value only when it differs from the requested format.
    """
    headers = {"X-Export-Format": delivered}
    if delivered != requested:
        headers["X-Export-Fallback"] = delivered
    return headers


def _render(
    project: Project,
    repo: ProjectRepository,
    mode: ExportMode,
    stem_id: str | None,
    stem_gains: dict[str, float] | None,
) -> tuple[np.ndarray, int]:
    if mode == "stem":
        if not stem_id:
            raise ExportError("stem mode requires stemId.")
        return _read_stem(project, repo, stem_id)
    if mode == "backing_no_guitar":
        backing = next((stem for stem in project.stems if stem.role == StemRole.BACKING_NO_GUITAR and stem.ready), None)
        if backing is not None:
            return _read_stem(project, repo, backing.stem_id)
        return _mix(project, repo, {stem.stem_id: 1.0 for stem in project.stems if stem.role not in _GUITAR_ROLES and stem.role != StemRole.FULL_MIX})
    if mode == "custom_mix":
        gains = stem_gains or {stem.stem_id: 1.0 for stem in project.stems if stem.role != StemRole.FULL_MIX}
        return _mix(project, repo, gains)
    assert_never(mode)


def _read_stem(project: Project, repo: ProjectRepository, stem_id: str) -> tuple[np.ndarray, int]:
    stem = next((item for item in project.stems if item.stem_id == stem_id), None)
    if stem is None:
        raise ExportError(f"Unknown stem '{stem_id}'.", status_code=404)
    path = repo.stem_path(project.project_id, stem_id)
    if not path.is_file():
        raise ExportError(f"Stem audio for '{stem_id}' is not ready.", status_code=409)
    return read_wav(path)


def _mix(project: Project, repo: ProjectRepository, gains: dict[str, float]) -> tuple[np.ndarray, int]:
    pieces: list[tuple[np.ndarray, float]] = []
    sample_rate = project.media_asset.sample_rate or 44100
    for stem in project.stems:
        gain = float(gains.get(stem.stem_id, 0.0))
        if abs(gain) < 1e-8:
            continue
        path = repo.stem_path(project.project_id, stem.stem_id)
        if not path.is_file():
            continue
        audio, rate = read_wav(path)
        sample_rate = rate
        pieces.append((ensure_stereo(audio), gain))
    if not pieces:
        raise ExportError("No stem audio is available to mix.")
    length = max(audio.shape[0] for audio, _gain in pieces)
    mix = np.zeros((length, 2), dtype=np.float32)
    for audio, gain in pieces:
        mix += match_length(audio, length) * np.float32(gain)
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.98:
        mix *= np.float32(0.98 / peak)
    return mix, sample_rate


def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    stereo = np.clip(ensure_stereo(audio), -1.0, 1.0)
    pcm = (stereo * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _wav_bytes_to_mp3(wav_bytes: bytes) -> bytes:
    with tempfile.TemporaryDirectory(prefix="tabstudio-mp3-") as directory:
        source = Path(directory) / "mix.wav"
        target = Path(directory) / "mix.mp3"
        source.write_bytes(wav_bytes)
        encode_mp3_ffmpeg(source, target)
        return target.read_bytes()


def _safe_name(title: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in {"-", "_"} else "-" for character in title.strip())
    cleaned = cleaned.strip("-") or "tab-studio"
    return cleaned[:80]
