"""Atomic JSON project persistence and safe per-project media asset resolution."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.domain.models import Project, ProjectSummary

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

MEDIA_ASSETS: dict[str, tuple[str, str]] = {
    "full_mix": ("full_mix.wav", "audio/wav"),
    "guitar": ("guitar.wav", "audio/wav"),
    "backing": ("backing.wav", "audio/wav"),
    "video": ("video.mp4", "video/mp4"),
}


class ProjectRepository:
    """Stores each project in `<projects_dir>/<project_id>/project.json` plus media files."""

    def __init__(self, projects_dir: Path) -> None:
        self.projects_dir = Path(projects_dir).resolve()
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def _validate_project_id(self, project_id: str) -> str:
        if not project_id or not _SAFE_ID_RE.match(project_id):
            raise ValueError(f"Invalid project_id: {project_id!r}")
        return project_id

    def project_dir(self, project_id: str, *, create: bool = False) -> Path:
        safe_id = self._validate_project_id(project_id)
        root = self.projects_dir.resolve()
        target = (root / safe_id).resolve()
        if target.parent != root:
            raise ValueError(f"Path traversal detected for project_id: {project_id!r}")
        if create:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def media_dir(self, project_id: str, *, create: bool = False) -> Path:
        target = self.project_dir(project_id, create=create) / "media"
        if create:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def project_file(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "project.json"

    def save(self, project: Project) -> Project:
        """Atomically persist `project.json` via temporary file + `os.replace`."""
        pdir = self.project_dir(project.project_id, create=True)
        target = pdir / "project.json"
        payload = project.model_dump_json(indent=2)

        fd, tmp_name = tempfile.mkstemp(prefix=".project-", suffix=".tmp", dir=str(pdir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise
        return project

    def get(self, project_id: str) -> Project | None:
        from app.domain.models import Project

        try:
            path = self.project_file(project_id)
        except ValueError:
            return None
        if not path.is_file():
            return None
        raw = path.read_text(encoding="utf-8")
        return Project.model_validate_json(raw)

    def exists(self, project_id: str) -> bool:
        try:
            return self.project_file(project_id).is_file()
        except ValueError:
            return False

    def delete(self, project_id: str) -> bool:
        try:
            pdir = self.project_dir(project_id)
        except ValueError:
            return False
        if not pdir.exists():
            return False
        shutil.rmtree(pdir, ignore_errors=False)
        return True

    def list_projects(self) -> list[Project]:
        from app.domain.models import Project

        if not self.projects_dir.exists():
            return []
        projects: list[Project] = []
        for child in self.projects_dir.iterdir():
            if not child.is_dir():
                continue
            pfile = child / "project.json"
            if not pfile.is_file():
                continue
            try:
                projects.append(Project.model_validate_json(pfile.read_text(encoding="utf-8")))
            except Exception:
                continue
        projects.sort(key=lambda item: (item.updated_at or "", item.created_at or ""), reverse=True)
        return projects

    def list_summaries(self) -> list[ProjectSummary]:
        return [project.to_summary() for project in self.list_projects()]

    def resolve_media_path(self, project_id: str, asset: str) -> tuple[Path, str]:
        """Safely resolve a known media asset (`full_mix`, `guitar`, `backing`, `video`).

        Checks both `<project>/media/<filename>` and `<project>/<filename>` so either
        pipeline storage convention works seamlessly, while strictly preventing path traversal.
        """
        if asset not in MEDIA_ASSETS:
            raise KeyError(f"Unsupported media asset: {asset!r}")
        filename, content_type = MEDIA_ASSETS[asset]
        pdir = self.project_dir(project_id).resolve()

        for candidate in (pdir / "media" / filename, pdir / filename):
            resolved = candidate.resolve()
            try:
                resolved.relative_to(pdir)
            except ValueError as exc:
                raise ValueError("Path traversal detected in media path") from exc
            if resolved.is_file():
                return resolved, content_type

        raise FileNotFoundError(f"Media asset {asset!r} not found for project {project_id!r}")

    def resolve_upload_path(self, project_id: str, original_filename: str) -> Path:
        """Create a safe destination path inside `<project>/uploads/` for an uploaded file."""
        pdir = self.project_dir(project_id, create=True).resolve()
        uploads = (pdir / "uploads").resolve()
        uploads.mkdir(parents=True, exist_ok=True)
        base_name = Path(original_filename or "upload.wav").name
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", base_name) or "upload.wav"
        dest = (uploads / safe_name).resolve()
        dest.relative_to(uploads)
        return dest

    def write_json_artifact(self, project_id: str, filename: str, data: object) -> Path:
        """Atomically write an auxiliary JSON file inside the project directory."""
        if "/" in filename or "\\" in filename or ".." in filename:
            raise ValueError(f"Invalid artifact filename: {filename!r}")
        pdir = self.project_dir(project_id, create=True).resolve()
        target = (pdir / filename).resolve()
        target.relative_to(pdir)
        fd, tmp_name = tempfile.mkstemp(prefix=".art-", suffix=".tmp", dir=str(pdir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.flush()
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise
        return target
