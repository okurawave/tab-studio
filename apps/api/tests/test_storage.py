from __future__ import annotations

from app.domain.models import SourceType
from app.services.factory import make_project
from app.storage.repository import ProjectNotFoundError, ProjectRepository, atomic_write_text


def _sample(title: str) -> object:
    return make_project(
        title=title,
        artist="Ada",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="media/audio.wav",
        original_filename="a.wav",
        duration_ms=1000,
        sample_rate=44100,
    )


def test_atomic_save_list_load_delete(tmp_path) -> None:
    repo = ProjectRepository(tmp_path)
    first = _sample("First")
    second = _sample("Second")
    repo.save(first)
    repo.touch(second)
    root = repo.project_dir(first.project_id)
    assert (root / "project.json").is_file()
    assert (root / "media").is_dir()
    assert (root / "stems").is_dir()
    assert (root / "cache").is_dir()
    assert not list(root.glob("*.tmp"))
    raw = (root / "project.json").read_text(encoding="utf-8")
    assert "projectId" in raw
    assert "trainingDataConsent" in raw
    assert '"trainingDataConsent": false' in raw
    loaded = repo.load(first.project_id)
    assert loaded.title == "First"
    assert loaded.training_data_consent is False
    listed = repo.list_projects()
    assert [item.title for item in listed] == ["Second", "First"]
    repo.delete(first.project_id)
    assert repo.list_projects()[0].project_id == second.project_id
    try:
        repo.load(first.project_id)
    except ProjectNotFoundError:
        pass
    else:
        raise AssertionError("deleted project should not load")


def test_atomic_write_replaces_without_leaving_a_temp_file(tmp_path) -> None:
    target = tmp_path / "project.json"
    atomic_write_text(target, '{"ok": true}')
    atomic_write_text(target, '{"ok": false}')
    assert target.read_text(encoding="utf-8") == '{"ok": false}'
    assert not list(tmp_path.glob("*.tmp"))


def test_original_media_stays_inside_the_project(tmp_path) -> None:
    repo = ProjectRepository(tmp_path / "data")
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    outside = repo.data_dir.parent / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    project = _sample("Safe")
    repo.ensure_layout(project.project_id)
    audio = repo.audio_path(project.project_id)
    audio.write_bytes(b"RIFFSAFE")
    project.media_asset.source_uri_or_path = str(secret)
    assert repo.original_media_path(project) == audio
    project.media_asset.source_uri_or_path = "../../secret.txt"
    assert repo.original_media_path(project) == audio
    project.media_asset.source_uri_or_path = "../../../outside.txt"
    assert repo.original_media_path(project) == audio
    project.media_asset.source_uri_or_path = "media/audio.wav"
    assert repo.original_media_path(project) == audio
    assert repo.resolve_within_project(project.project_id, "/etc/passwd") is None
    assert repo.resolve_within_project(project.project_id, "media/audio.wav") == audio.resolve()


def test_path_ids_are_rejected(tmp_path) -> None:
    repo = ProjectRepository(tmp_path)
    try:
        repo.project_dir("../escape")
    except ValueError:
        return
    raise AssertionError("path traversal id should be rejected")
