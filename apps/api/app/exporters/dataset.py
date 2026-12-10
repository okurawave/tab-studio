"""Colab fine-tuning corpus exporter (directory export + ZIP archive)."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from app.exporters.gp5 import export_gp5

if TYPE_CHECKING:
    from app.domain.models import Project
    from app.storage.repository import ProjectRepository


def _count_notes(project: Project) -> tuple[int, int]:
    total = 0
    locked = 0
    for measure in project.score.measures:
        for beat in measure.beats:
            for note in beat.notes:
                total += 1
                if note.user_locked:
                    locked += 1
    return total, locked


def _build_corpus_json_files(project: Project, saved_at: str, included_media: list[str]) -> dict[str, bytes]:
    total_notes, locked_notes = _count_notes(project)
    score = project.score
    beat_map = {
        "ppq": score.ppq,
        "bpm": score.bpm,
        "time_signature": list(score.time_signature),
        "tempo_multiplier": score.tempo_multiplier,
        "beat_offset": score.beat_offset,
        "beat_anchors": [a.model_dump() for a in score.beat_anchors],
    }
    verified_score = score.model_dump(mode="json")
    gp5_bytes = export_gp5(project)
    files_list = sorted(
        included_media
        + ["beat_map.json", "verified_score.json", "verified_score.gp5", "metadata.json"]
    )
    tracks_meta = [
        {
            "track_id": track.track_id,
            "role": str(track.role.value if hasattr(track.role, "value") else track.role),
            "name": track.name,
            "tuning_name": track.score.setup.tuning_name,
            "capo_fret": track.score.setup.capo_fret,
            "is_acoustic": track.score.setup.is_acoustic,
            "measure_count": len(track.score.measures),
            "note_count": sum(
                len(beat.notes) for measure in track.score.measures for beat in measure.beats
            ),
            "locked_note_count": sum(
                1
                for measure in track.score.measures
                for beat in measure.beats
                for note in beat.notes
                if note.user_locked
            ),
        }
        for track in project.tracks
    ]
    metadata = {
        "schema_version": "1.0",
        "project_id": project.project_id,
        "title": project.title,
        "artist": project.artist,
        "source_type": project.source_type,
        "style_hint": str(project.style_hint.value if hasattr(project.style_hint, "value") else project.style_hint),
        "saved_at": saved_at,
        "tuning_name": score.setup.tuning_name,
        "open_strings_midi": list(score.setup.open_strings_midi),
        "capo_fret": score.setup.capo_fret,
        "is_acoustic": score.setup.is_acoustic,
        "bpm": score.bpm,
        "time_signature": list(score.time_signature),
        "measure_count": len(score.measures),
        "total_note_count": total_notes,
        "locked_note_count": locked_notes,
        "active_track_id": project.active_track_id,
        "track_count": len(tracks_meta) if tracks_meta else 1,
        "tracks": tracks_meta,
        "analysis": project.analysis.model_dump(mode="json"),
        "files": files_list,
    }
    return {
        "beat_map.json": json.dumps(beat_map, indent=2, ensure_ascii=False).encode("utf-8"),
        "verified_score.json": json.dumps(verified_score, indent=2, ensure_ascii=False).encode("utf-8"),
        "verified_score.gp5": gp5_bytes,
        "metadata.json": json.dumps(metadata, indent=2, ensure_ascii=False).encode("utf-8"),
    }


def _find_optional_media(repository: ProjectRepository, project_id: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for asset, filename in (("guitar", "guitar.wav"), ("full_mix", "full_mix.wav")):
        try:
            path, _ctype = repository.resolve_media_path(project_id, asset)
            found[filename] = path
        except (FileNotFoundError, KeyError, ValueError):
            continue
    return found


def save_project_to_corpus(
    project: Project,
    repository: ProjectRepository,
    corpus_dir: Path,
) -> dict[str, object]:
    """Export verified audio + score pair to `<corpus_dir>/<project_id>/` for Colab fine-tuning."""
    saved_at = datetime.now(timezone.utc).isoformat()
    _, locked_notes = _count_notes(project)

    corpus_root = Path(corpus_dir).resolve()
    corpus_root.mkdir(parents=True, exist_ok=True)
    # Reuse repository project_id validation via project_dir check
    repository.project_dir(project.project_id)
    dest_dir = (corpus_root / project.project_id).resolve()
    if dest_dir.parent != corpus_root:
        raise ValueError(f"Invalid corpus destination for project_id: {project.project_id!r}")
    dest_dir.mkdir(parents=True, exist_ok=True)

    media_files = _find_optional_media(repository, project.project_id)
    for filename, src_path in media_files.items():
        shutil.copy2(src_path, dest_dir / filename)

    generated = _build_corpus_json_files(project, saved_at, list(media_files.keys()))
    for filename, payload in generated.items():
        (dest_dir / filename).write_bytes(payload)

    return {
        "corpus_path": str(dest_dir),
        "saved_at": saved_at,
        "locked_note_count": locked_notes,
    }


def build_corpus_zip(project: Project, repository: ProjectRepository) -> bytes:
    """Build an in-memory `.zip` bundle containing the verified Colab training corpus pair."""
    saved_at = datetime.now(timezone.utc).isoformat()
    media_files = _find_optional_media(repository, project.project_id)
    generated = _build_corpus_json_files(project, saved_at, list(media_files.keys()))

    buf = io.BytesIO()
    prefix = project.project_id
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for filename, src_path in media_files.items():
            zf.write(src_path, arcname=f"{prefix}/{filename}")
        for filename, payload in generated.items():
            zf.writestr(f"{prefix}/{filename}", payload)
    return buf.getvalue()
