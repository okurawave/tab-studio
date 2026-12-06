from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
from pathlib import Path

from app.domain.models import Project, utcnow


class ProjectNotFoundError(KeyError):
    def __init__(self, project_id: str) -> None:
        super().__init__(project_id)
        self.project_id = project_id


class ProjectRepository:
    """Atomic JSON project bundles under ``data/projects/<projectId>/``."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.projects_dir = self.data_dir / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def lock(self, project_id: str) -> threading.Lock:
        self._validate_id(project_id)
        with self._guard:
            if project_id not in self._locks:
                self._locks[project_id] = threading.Lock()
            return self._locks[project_id]

    def project_dir(self, project_id: str) -> Path:
        self._validate_id(project_id)
        return self.projects_dir / project_id

    def audio_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "media" / "audio.wav"

    def stem_path(self, project_id: str, stem_id: str) -> Path:
        self._validate_id(stem_id)
        return self.project_dir(project_id) / "stems" / f"{stem_id}.wav"

    def cache_dir(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "cache"

    def original_media_path(self, project: Project) -> Path:
        """Return the uploaded file when it stays inside this project directory."""
        fallback = self.audio_path(project.project_id)
        relative = project.media_asset.source_uri_or_path
        if relative.startswith("http://") or relative.startswith("https://"):
            return fallback
        candidate = self.resolve_within_project(project.project_id, relative)
        if candidate is not None and candidate.is_file():
            return candidate
        return fallback

    def resolve_within_project(self, project_id: str, relative: str) -> Path | None:
        """Resolve a client path only when it cannot leave the project directory."""
        if not relative or relative.startswith(("http://", "https://")):
            return None
        root = self.project_dir(project_id).resolve()
        candidate = Path(relative)
        if candidate.is_absolute():
            return None
        resolved = (root / candidate).resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            return None
        return resolved

    def ensure_layout(self, project_id: str) -> Path:
        root = self.project_dir(project_id)
        for name in ("media", "stems", "cache"):
            (root / name).mkdir(parents=True, exist_ok=True)
        return root

    def save(self, project: Project) -> Project:
        self.ensure_layout(project.project_id)
        payload = project.model_dump_json(by_alias=True, indent=2)
        atomic_write_text(self.project_dir(project.project_id) / "project.json", payload)
        return project

    def load(self, project_id: str) -> Project:
        path = self.project_dir(project_id) / "project.json"
        if not path.is_file():
            raise ProjectNotFoundError(project_id)
        return Project.model_validate_json(path.read_text(encoding="utf-8"))

    def delete(self, project_id: str) -> None:
        root = self.project_dir(project_id)
        if not root.exists():
            raise ProjectNotFoundError(project_id)
        shutil.rmtree(root)

    def list_projects(self) -> list[Project]:
        projects: list[Project] = []
        if not self.projects_dir.exists():
            return projects
        for child in sorted(self.projects_dir.iterdir()):
            manifest = child / "project.json"
            if child.is_dir() and manifest.is_file():
                projects.append(Project.model_validate_json(manifest.read_text(encoding="utf-8")))
        projects.sort(key=lambda item: item.updated_at, reverse=True)
        return projects

    def touch(self, project: Project) -> Project:
        project.updated_at = utcnow()
        return self.save(project)

    @staticmethod
    def _validate_id(value: str) -> None:
        if not value or value in {".", ".."} or "/" in value or "\\" in value or ".." in value:
            raise ValueError(f"invalid id: {value!r}")


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
