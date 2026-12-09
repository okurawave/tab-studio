"""Runtime configuration, directory resolution, and local tool/GPU detection."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_cors_origins() -> list[str]:
    raw = os.environ.get("TABSTUDIO_CORS_ORIGINS", "").strip()
    if raw:
        return [item.strip() for item in raw.split(",") if item.strip()]
    return [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ]


def ensure_ffmpeg_on_path(tools_dir: Path | None = None) -> str | None:
    """Prepend local portable `.tools/ffmpeg/bin` (or TABSTUDIO_FFMPEG_DIR) to PATH if present."""
    base_tools = tools_dir or (REPO_ROOT / ".tools")
    candidates: list[Path] = []
    env_ffmpeg_dir = os.environ.get("TABSTUDIO_FFMPEG_DIR", "").strip()
    if env_ffmpeg_dir:
        candidates.append(Path(env_ffmpeg_dir))
    candidates.extend([base_tools / "ffmpeg" / "bin", base_tools / "ffmpeg"])
    current_path = os.environ.get("PATH", "")
    path_parts = [p for p in current_path.split(os.pathsep) if p]
    norm_parts = {os.path.normcase(os.path.normpath(p)) for p in path_parts}

    for candidate in candidates:
        if candidate.is_dir():
            norm_cand = os.path.normcase(os.path.normpath(str(candidate)))
            if norm_cand not in norm_parts:
                path_parts.insert(0, str(candidate))
                norm_parts.add(norm_cand)
                os.environ["PATH"] = os.pathsep.join(path_parts)

    return shutil.which("ffmpeg")


@dataclass(frozen=True)
class Settings:
    """Application paths and runtime limits (overrideable via `TABSTUDIO_*` env vars)."""

    repo_root: Path
    data_dir: Path
    projects_dir: Path
    corpus_dir: Path
    custom_models_dir: Path
    tools_dir: Path
    cors_origins: list[str] = field(default_factory=_default_cors_origins)
    max_upload_bytes: int = 500 * 1024 * 1024

    @classmethod
    def from_env(cls) -> Settings:
        repo_root = Path(os.environ.get("TABSTUDIO_REPO_ROOT", str(REPO_ROOT))).resolve()
        data_dir = Path(os.environ.get("TABSTUDIO_DATA_DIR", str(repo_root / "data"))).resolve()
        projects_dir = Path(
            os.environ.get("TABSTUDIO_PROJECTS_DIR", str(data_dir / "projects"))
        ).resolve()
        corpus_dir = Path(
            os.environ.get("TABSTUDIO_CORPUS_DIR", str(data_dir / "training_corpus"))
        ).resolve()
        custom_models_dir = Path(
            os.environ.get("TABSTUDIO_CUSTOM_MODELS_DIR", str(repo_root / "models" / "custom"))
        ).resolve()
        tools_dir = Path(
            os.environ.get("TABSTUDIO_TOOLS_DIR", str(repo_root / ".tools"))
        ).resolve()
        max_upload_mb = int(os.environ.get("TABSTUDIO_MAX_UPLOAD_MB", "500"))

        ensure_ffmpeg_on_path(tools_dir)

        return cls(
            repo_root=repo_root,
            data_dir=data_dir,
            projects_dir=projects_dir,
            corpus_dir=corpus_dir,
            custom_models_dir=custom_models_dir,
            tools_dir=tools_dir,
            cors_origins=_default_cors_origins(),
            max_upload_bytes=max(1, max_upload_mb) * 1024 * 1024,
        )

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.custom_models_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings.from_env()


def detect_hardware(settings: Settings | None = None) -> dict[str, object]:
    """Detect CUDA GPU and ffmpeg availability safely without failing on CPU-only envs."""
    resolved = settings or get_settings()
    ffmpeg_path = ensure_ffmpeg_on_path(resolved.tools_dir)
    cuda_available = False
    gpu_name: str | None = None
    try:
        import torch  # type: ignore[import-untyped]

        if torch.cuda.is_available():
            cuda_available = True
            try:
                gpu_name = str(torch.cuda.get_device_name(0))
            except Exception:
                gpu_name = "CUDA GPU"
    except Exception:
        cuda_available = False
        gpu_name = None

    return {
        "cuda_available": cuda_available,
        "device": "cuda:0" if cuda_available else "cpu",
        "gpu_name": gpu_name,
        "ffmpeg_available": ffmpeg_path is not None,
        "ffmpeg_path": ffmpeg_path,
    }
