from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf

from app.pipeline.dsp import TARGET_SAMPLE_RATE, load_audio, save_wav

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"})
SOUNDFILE_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".ogg", ".aiff", ".aif"})


@dataclass
class IngestResult:
    full_mix_path: Path
    video_path: Path | None
    duration_ms: float
    sample_rate: int
    title: str
    artist: str = ""
    has_video: bool = False
    warnings: list[str] = field(default_factory=list)


def _candidate_ffmpeg_dirs() -> list[Path]:
    candidates: list[Path] = []
    env_dir = os.environ.get("TABSTUDIO_FFMPEG_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    # Walk upwards from this file to locate repo-root `.tools/ffmpeg/bin`
    here = Path(__file__).resolve()
    for parent in here.parents:
        tools_bin = parent / ".tools" / "ffmpeg" / "bin"
        if tools_bin.is_dir():
            candidates.append(tools_bin)
            break
    cwd_bin = Path.cwd() / ".tools" / "ffmpeg" / "bin"
    if cwd_bin.is_dir() and cwd_bin not in candidates:
        candidates.append(cwd_bin)
    return candidates


def find_ffmpeg() -> Path | None:
    """Locate ffmpeg executable on PATH or in repo `.tools/ffmpeg/bin`."""
    for directory in _candidate_ffmpeg_dirs():
        for exe in ("ffmpeg.exe", "ffmpeg"):
            candidate = directory / exe
            if candidate.is_file():
                return candidate
    found = shutil.which("ffmpeg")
    return Path(found) if found else None


def find_ffprobe() -> Path | None:
    """Locate ffprobe executable on PATH or in repo `.tools/ffmpeg/bin`."""
    for directory in _candidate_ffmpeg_dirs():
        for exe in ("ffprobe.exe", "ffprobe"):
            candidate = directory / exe
            if candidate.is_file():
                return candidate
    found = shutil.which("ffprobe")
    return Path(found) if found else None


def ffmpeg_available() -> bool:
    return find_ffmpeg() is not None


def probe_audio_info(path: Path) -> tuple[float, int]:
    """Return (duration_ms, sample_rate) for an audio file."""
    try:
        info = sf.info(str(path))
        return float(info.duration * 1000.0), int(info.samplerate)
    except Exception:
        ffprobe = find_ffprobe()
        if ffprobe is None:
            return 0.0, TARGET_SAMPLE_RATE
        proc = subprocess.run(
            [
                str(ffprobe),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            dur = float(proc.stdout.strip()) * 1000.0
        except Exception:
            dur = 0.0
        return dur, TARGET_SAMPLE_RATE


def _run_ffmpeg_to_wav(ffmpeg_path: Path, src: Path, dst_wav: Path) -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg_path),
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio conversion failed: {proc.stderr[-400:]}")


def _run_ffmpeg_to_video(ffmpeg_path: Path, src: Path, dst_mp4: Path) -> bool:
    """Normalize local video to <=720p H.264/AAC MP4 for smooth browser PiP playback."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ffmpeg_path),
        "-y",
        "-i",
        str(src),
        "-vf",
        "scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease,pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode == 0 and dst_mp4.is_file() and dst_mp4.stat().st_size > 0


def ingest_file(
    source_path: Path | str,
    output_dir: Path | str,
    original_filename: str | None = None,
) -> IngestResult:
    """Ingest a local audio or video file into standardized 44.1kHz stereo `full_mix.wav` (+ optional `video.mp4`)."""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source media file not found: {src}")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    display_name = original_filename or src.name
    title = Path(display_name).stem.replace("_", " ").strip() or "Untitled Upload"
    ext = Path(display_name).suffix.lower() or src.suffix.lower()
    full_mix_path = out_dir / "full_mix.wav"
    video_path: Path | None = None
    warnings: list[str] = []

    is_video = ext in VIDEO_EXTENSIONS
    ffmpeg = find_ffmpeg()

    if not is_video and ext in SOUNDFILE_EXTENSIONS:
        audio, sr = load_audio(src, target_sr=TARGET_SAMPLE_RATE, mono=False)
        save_wav(full_mix_path, audio, sr)
    else:
        if ffmpeg is None:
            # Last resort: attempt soundfile read even for unknown extensions
            try:
                audio, sr = load_audio(src, target_sr=TARGET_SAMPLE_RATE, mono=False)
                save_wav(full_mix_path, audio, sr)
                warnings.append("ffmpeg not found; loaded audio directly via soundfile.")
            except Exception as exc:
                raise RuntimeError(
                    f"ffmpeg is required to ingest '{display_name}' ({ext}) but was not found on PATH or .tools/ffmpeg/bin."
                ) from exc
        else:
            _run_ffmpeg_to_wav(ffmpeg, src, full_mix_path)
            if is_video:
                candidate_mp4 = out_dir / "video.mp4"
                if _run_ffmpeg_to_video(ffmpeg, src, candidate_mp4):
                    video_path = candidate_mp4
                else:
                    warnings.append("Video transcoding failed; continuing with audio-only playback.")

    duration_ms, sample_rate = probe_audio_info(full_mix_path)
    return IngestResult(
        full_mix_path=full_mix_path,
        video_path=video_path,
        duration_ms=duration_ms,
        sample_rate=sample_rate,
        title=title,
        artist="",
        has_video=video_path is not None,
        warnings=warnings,
    )


def ingest_url(
    url: str,
    output_dir: Path | str,
    download_video: bool = True,
) -> IngestResult:
    """Download media from a URL (YouTube, etc.) using yt-dlp into `full_mix.wav` + optional `video.mp4`."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed in the active Python environment.") from exc

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    warnings: list[str] = []

    raw_template = str(out_dir / "source_download.%(ext)s")
    fmt = (
        "bestvideo[height<=720][vcodec^=avc1]+bestaudio[ext=m4a]/"
        "bestvideo[height<=720]+bestaudio/"
        "best[height<=720]/bestaudio/best"
        if download_video
        else "bestaudio/best"
    )
    ydl_opts: dict[str, object] = {
        "format": fmt,
        "outtmpl": raw_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4" if download_video else None,
    }
    if ffmpeg is not None:
        ydl_opts["ffmpeg_location"] = str(ffmpeg.parent)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = Path(ydl.prepare_filename(info))
        if not downloaded_path.is_file():
            # Check merged mp4 or other downloaded source_download.* files
            matches = sorted(out_dir.glob("source_download.*"))
            if not matches:
                raise RuntimeError("yt-dlp completed but no media file was written.")
            downloaded_path = matches[0]

    title = str(info.get("title") or "Untitled Track").strip()
    artist = str(info.get("artist") or info.get("uploader") or info.get("channel") or "").strip()

    full_mix_path = out_dir / "full_mix.wav"
    video_path: Path | None = None

    if ffmpeg is None:
        try:
            audio, sr = load_audio(downloaded_path, target_sr=TARGET_SAMPLE_RATE, mono=False)
            save_wav(full_mix_path, audio, sr)
            warnings.append("ffmpeg not found; extracted audio without video PiP.")
        except Exception as exc:
            raise RuntimeError("ffmpeg is required to convert downloaded media to WAV.") from exc
    else:
        _run_ffmpeg_to_wav(ffmpeg, downloaded_path, full_mix_path)
        if download_video and downloaded_path.suffix.lower() in VIDEO_EXTENSIONS:
            target_video = out_dir / "video.mp4"
            if downloaded_path.suffix.lower() == ".mp4":
                shutil.copy2(downloaded_path, target_video)
                video_path = target_video
            elif _run_ffmpeg_to_video(ffmpeg, downloaded_path, target_video):
                video_path = target_video
            else:
                warnings.append("Could not prepare local H.264 PiP video; audio playback still works.")

    # Clean up temporary download file if it is separate from final artifacts
    try:
        if downloaded_path.is_file() and downloaded_path not in {full_mix_path, video_path}:
            downloaded_path.unlink(missing_ok=True)
    except OSError:
        pass

    duration_ms, sample_rate = probe_audio_info(full_mix_path)
    return IngestResult(
        full_mix_path=full_mix_path,
        video_path=video_path,
        duration_ms=duration_ms,
        sample_rate=sample_rate,
        title=title,
        artist=artist,
        has_video=video_path is not None,
        warnings=warnings,
    )
