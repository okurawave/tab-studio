from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from app.domain.models import InstrumentKind, VideoMeta
from app.engines.dsp import ensure_stereo, midi_to_hz
from app.engines.optional_imports import command_available, optional_module

DEMO_BPM = 120.0
DEMO_BARS = 4
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
AUDIO_EXTENSIONS = {".wav", ".wave", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".aif"}


class MediaDependencyError(Exception):
    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read an audio file via soundfile when available, falling back to wave/scipy."""
    sf = optional_module("soundfile")
    if sf is not None:
        try:
            data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
            return ensure_stereo(data), int(sample_rate)
        except Exception:
            pass
    try:
        return _read_wav_stdlib(path)
    except (wave.Error, EOFError, ValueError):
        return _read_wav_scipy(path)


def _read_wav_stdlib(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if sample_width != 2:
        raise wave.Error(f"unsupported sample width {sample_width}")
    pcm = np.frombuffer(frames, dtype="<i2")
    if channels > 1:
        pcm = pcm.reshape(-1, channels)
    audio = pcm.astype(np.float32) / 32768.0
    return ensure_stereo(audio), int(sample_rate)


def _read_wav_scipy(path: Path) -> tuple[np.ndarray, int]:
    sample_rate, data = wavfile.read(path)
    if np.issubdtype(data.dtype, np.integer):
        max_value = float(np.iinfo(data.dtype).max)
        audio = data.astype(np.float32) / max_value
    else:
        audio = data.astype(np.float32)
    return ensure_stereo(audio), int(sample_rate)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.clip(ensure_stereo(audio), -1.0, 1.0)
    pcm = (stereo * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())


def ffmpeg_available() -> bool:
    return command_available("ffmpeg")


def ffprobe_available() -> bool:
    return command_available("ffprobe")


def extract_audio_ffmpeg(source: Path, destination: Path, sample_rate: int = 44100) -> None:
    if not ffmpeg_available():
        raise MediaDependencyError(
            "ffmpeg is not installed, so this media file cannot be decoded. "
            "Install ffmpeg and retry the import.",
            status_code=422,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-f",
        "wav",
        str(destination),
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0 or not destination.is_file():
        message = result.stderr.decode("utf-8", errors="replace")[-500:]
        raise MediaDependencyError(f"ffmpeg could not extract audio: {message}", status_code=422)


def encode_mp3_ffmpeg(source_wav: Path, destination: Path) -> None:
    if not ffmpeg_available():
        raise MediaDependencyError("ffmpeg is not installed, so MP3 encoding is unavailable.", status_code=422)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source_wav),
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "4",
        str(destination),
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0 or not destination.is_file():
        message = result.stderr.decode("utf-8", errors="replace")[-400:]
        raise MediaDependencyError(f"ffmpeg could not encode mp3: {message}", status_code=422)


def probe_video(path: Path) -> VideoMeta | None:
    if not ffprobe_available():
        return None
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        return None
    payload = json.loads(result.stdout.decode("utf-8") or "{}")
    streams = payload.get("streams") or []
    if not streams:
        return None
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    rate = str(stream.get("avg_frame_rate") or "0/1")
    if "/" in rate:
        num, den = rate.split("/", 1)
        fps = float(num) / float(den) if float(den) else 0.0
    else:
        fps = float(rate or 0)
    if width <= 0 or height <= 0:
        return None
    return VideoMeta(width=width, height=height, fps=fps or 30.0)


def is_video_filename(name: str) -> bool:
    return Path(name).suffix.lower() in VIDEO_EXTENSIONS


def ingest_upload(source: Path, audio_destination: Path) -> tuple[int, bool, VideoMeta | None]:
    """Decode an uploaded file into a canonical stereo WAV. Returns sample rate, has_video, meta."""
    suffix = source.suffix.lower()
    has_video = suffix in VIDEO_EXTENSIONS
    if suffix in {".wav", ".wave"} and not has_video:
        audio, sample_rate = read_wav(source)
        write_wav(audio_destination, audio, sample_rate)
        return sample_rate, False, None
    if suffix in {".flac", ".ogg", ".aiff", ".aif"} and not has_video and optional_module("soundfile") is not None:
        try:
            audio, sample_rate = read_wav(source)
            write_wav(audio_destination, audio, sample_rate)
            return sample_rate, False, None
        except Exception:
            pass
    if suffix not in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
        if not ffmpeg_available():
            raise MediaDependencyError(
                f"Unsupported file type '{suffix or 'unknown'}'. Upload a WAV file, or install ffmpeg "
                "to decode other audio and video formats.",
                status_code=422,
            )
    extract_audio_ffmpeg(source, audio_destination)
    audio, sample_rate = read_wav(audio_destination)
    video_meta = probe_video(source) if has_video else None
    if has_video and video_meta is None:
        video_meta = VideoMeta(width=0, height=0, fps=0)
        has_video = True
    return sample_rate, has_video, video_meta if has_video else None


def download_youtube_audio(url: str, destination_wav: Path) -> str:
    """Download a YouTube URL to a WAV file. Returns a display filename."""
    if not url.startswith("http://") and not url.startswith("https://"):
        raise MediaDependencyError("url must be an http(s) URL.", status_code=422)
    yt_dlp = optional_module("yt_dlp")
    if yt_dlp is None:
        raise MediaDependencyError(
            "yt-dlp is not installed, so YouTube import is unavailable. "
            "Install the optional youtube or ml extra: pip install -e '.[youtube]' or pip install -e '.[ml]'.",
            status_code=503,
        )
    if not ffmpeg_available():
        raise MediaDependencyError(
            "ffmpeg is required to convert a YouTube download into WAV, and it was not found on PATH.",
            status_code=503,
        )
    destination_wav.parent.mkdir(parents=True, exist_ok=True)
    work = destination_wav.parent / "download.%(ext)s"
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(work),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)
    except Exception as exc:
        raise MediaDependencyError(f"yt-dlp could not download that URL: {exc}", status_code=422) from exc
    produced = destination_wav.parent / "download.wav"
    if not produced.is_file():
        candidates = list(destination_wav.parent.glob("download.*"))
        if not candidates:
            raise MediaDependencyError("yt-dlp finished without producing an audio file.", status_code=422)
        extract_audio_ffmpeg(candidates[0], destination_wav)
    else:
        if produced != destination_wav:
            shutil.move(str(produced), str(destination_wav))
    title = "youtube"
    if isinstance(info, dict) and info.get("title"):
        title = str(info["title"])
    return title


def synthesize_demo(
    bars: int = DEMO_BARS,
    sample_rate: int = 44100,
    bpm: float = DEMO_BPM,
    instrument_kind: InstrumentKind = InstrumentKind.GUITAR,
) -> tuple[np.ndarray, int]:
    """Build a deterministic stereo mix: guitar riff, chord hits, bass line, and drum beat."""
    del instrument_kind  # The demo always contains both guitar and bass so either profile can be studied.
    beat_seconds = 60.0 / bpm
    bar_seconds = beat_seconds * 4
    total_seconds = bar_seconds * bars
    length = int(round(total_seconds * sample_rate))
    mix_l = np.zeros(length, dtype=np.float32)
    mix_r = np.zeros(length, dtype=np.float32)
    rng = np.random.default_rng(20260326)

    progression = [
        (57, (57, 60, 64), 33),  # Am: riff tonic A3, triad A C E, bass A1
        (55, (55, 59, 62), 43),  # G
        (53, (53, 57, 60), 29),  # F
        (52, (52, 56, 59), 28),  # E
    ]
    riff_degrees = [
        (0, 3, 7, 3, 0, 7, 3, 0),
        (0, 4, 7, 4, 0, 7, 4, 0),
        (0, 4, 7, 4, 0, 7, 4, 0),
        (0, 4, 7, 4, 0, 7, 4, 0),
    ]

    def place(mono: np.ndarray, start: int, left: float, right: float) -> None:
        end = min(length, start + len(mono))
        count = end - start
        if count <= 0:
            return
        mix_l[start:end] += mono[:count] * left
        mix_r[start:end] += mono[:count] * right

    for bar in range(bars):
        tonic, triad, bass_root = progression[bar % len(progression)]
        bar_start = int(round(bar * bar_seconds * sample_rate))
        for step, degree in enumerate(riff_degrees[bar % len(riff_degrees)]):
            start = bar_start + int(round(step * (beat_seconds / 2) * sample_rate))
            note = _pluck(tonic + degree, 0.22, sample_rate, decay=5.5)
            place(note, start, 0.42, 0.12)
        chord = np.zeros(int(0.9 * sample_rate), dtype=np.float32)
        for index, pitch in enumerate(triad):
            offset = int(0.012 * index * sample_rate)
            voice = _pluck(pitch, 0.85, sample_rate, decay=2.2, harmonics=(1.0, 0.45, 0.22, 0.1))
            chord[offset : offset + len(voice)] += voice[: len(chord) - offset] * 0.22
        place(chord, bar_start, 0.28, 0.08)
        bass_pattern = [bass_root, bass_root + 12, _fifth(bass_root), bass_root + 12]
        for beat_index, pitch in enumerate(bass_pattern):
            start = bar_start + int(round(beat_index * beat_seconds * sample_rate))
            bass = _pluck(pitch, 0.42, sample_rate, decay=3.2, harmonics=(1.0, 0.28, 0.08))
            place(bass, start, 0.34, 0.34)
        vocal_pitch = triad[1] + 12
        vocal = _pluck(vocal_pitch, beat_seconds * 3.2, sample_rate, decay=1.1, harmonics=(1.0, 0.15, 0.05))
        place(vocal * 0.12, bar_start, 0.16, 0.16)

    for beat_index in range(bars * 4):
        start = int(round(beat_index * beat_seconds * sample_rate))
        position = beat_index % 4
        accent = 1.25 if position == 0 else 1.0
        if position in {0, 2}:
            place(_kick(sample_rate, rng) * accent, start, 0.34, 0.4)
        if position in {1, 3}:
            place(_snare(sample_rate, rng), start, 0.22, 0.32)
        for hat_index in range(2):
            hat_at = start + int(round(hat_index * (beat_seconds / 2) * sample_rate))
            place(_hat(sample_rate, rng) * (0.55 if hat_index == 0 else 0.35), hat_at, 0.08, 0.16)

    stereo = np.stack([mix_l, mix_r], axis=1)
    peak = float(np.max(np.abs(stereo))) or 1.0
    stereo = (stereo / peak * 0.92).astype(np.float32)
    return stereo, sample_rate


def _fifth(root: int) -> int:
    return root + 7


def _pluck(
    midi: int,
    duration: float,
    sample_rate: int,
    decay: float = 4.0,
    harmonics: tuple[float, ...] = (1.0, 0.55, 0.32, 0.18, 0.1, 0.05),
) -> np.ndarray:
    count = max(1, int(duration * sample_rate))
    times = np.arange(count, dtype=np.float32) / sample_rate
    tone = np.zeros(count, dtype=np.float32)
    fundamental = midi_to_hz(midi)
    for partial, amplitude in enumerate(harmonics, start=1):
        tone += np.float32(amplitude) * np.sin(2 * np.pi * fundamental * partial * times).astype(np.float32)
    envelope = np.exp(-decay * times).astype(np.float32)
    attack = min(count, int(0.004 * sample_rate))
    if attack > 1:
        envelope[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    release = min(count, int(0.012 * sample_rate))
    if release > 1:
        envelope[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)
    return tone * envelope


def _kick(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    duration = 0.18
    count = int(duration * sample_rate)
    times = np.arange(count, dtype=np.float32) / sample_rate
    freq = np.linspace(150.0, 48.0, count, dtype=np.float32)
    phase = np.cumsum(2 * np.pi * freq / sample_rate)
    body = np.sin(phase).astype(np.float32) * np.exp(-10 * times)
    click = rng.normal(0, 0.3, int(0.004 * sample_rate)).astype(np.float32)
    click *= np.linspace(1, 0, len(click), dtype=np.float32)
    wave_out = body
    wave_out[: len(click)] += click
    return wave_out * np.float32(0.9)


def _snare(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    count = int(0.16 * sample_rate)
    times = np.arange(count, dtype=np.float32) / sample_rate
    noise = rng.normal(0, 1, count).astype(np.float32)
    noise = sos_highpass(noise, sample_rate, 900)
    tone = np.sin(2 * np.pi * 190 * times).astype(np.float32) * np.exp(-18 * times)
    envelope = np.exp(-16 * times)
    return (noise * 0.45 + tone * 0.35) * envelope


def _hat(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    count = int(0.04 * sample_rate)
    times = np.arange(count, dtype=np.float32) / sample_rate
    noise = rng.normal(0, 1, count).astype(np.float32)
    noise = sos_highpass(noise, sample_rate, 6000)
    return noise * np.exp(-70 * times) * np.float32(0.35)


def sos_highpass(audio: np.ndarray, sample_rate: int, cutoff: float) -> np.ndarray:
    sos = signal.butter(2, cutoff, btype="highpass", fs=sample_rate, output="sos")
    return signal.sosfilt(sos, audio).astype(np.float32)
