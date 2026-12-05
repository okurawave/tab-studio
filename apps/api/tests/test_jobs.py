from __future__ import annotations

import threading
import time

import numpy as np

from app.domain.models import JobStatus, SourceType, StemRole
from app.engines.media import write_wav
from app.jobs.runner import AnalysisPipeline, JobRunner
from app.services.factory import make_project
from app.storage.repository import ProjectRepository


def _seed(tmp_path, seconds: float = 0.3):
    repo = ProjectRepository(tmp_path)
    sample_rate = 44100
    times = np.arange(int(sample_rate * seconds)) / sample_rate
    tone = (0.25 * np.sin(2 * np.pi * 196 * times)).astype(np.float32)
    audio = np.stack([tone, tone * 0.8], axis=1)
    project = make_project(
        title="Seed",
        artist="",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="media/audio.wav",
        original_filename="seed.wav",
        duration_ms=seconds * 1000,
        sample_rate=sample_rate,
    )
    repo.ensure_layout(project.project_id)
    write_wav(repo.audio_path(project.project_id), audio, sample_rate)
    write_wav(repo.stem_path(project.project_id, project.stems[0].stem_id), audio, sample_rate)
    repo.save(project)
    return repo, project


def _wait(runner: JobRunner, project_id: str, job_id: str, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = runner.get(project_id, job_id)
        if last is not None and last.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}:
            return last
        time.sleep(0.02)
    raise AssertionError(f"job did not finish: {last}")


def test_failed_stage_keeps_written_stems(tmp_path) -> None:
    class Boom(AnalysisPipeline):
        def transcribe(self, project, repo):
            raise RuntimeError("transcription exploded")

    repo, project = _seed(tmp_path)
    runner = JobRunner(repo, lambda: Boom())
    job = runner.start(project.project_id)
    finished = _wait(runner, project.project_id, job.job_id)
    runner.shutdown()
    assert finished.status == JobStatus.FAILED
    assert "NoteTranscription" in (finished.error or "")
    loaded = repo.load(project.project_id)
    roles = {stem.role for stem in loaded.stems}
    assert StemRole.FULL_MIX in roles
    assert StemRole.GUITAR in roles
    assert StemRole.BACKING_NO_GUITAR in roles
    for stem in loaded.stems:
        assert repo.stem_path(project.project_id, stem.stem_id).is_file()
        assert stem.ready is True


def test_cancel_stops_later_stages(tmp_path) -> None:
    class Pause(AnalysisPipeline):
        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()

        def separate(self, project, repo):
            self.entered.set()
            assert self.release.wait(5)
            return super().separate(project, repo)

    repo, project = _seed(tmp_path, seconds=0.2)
    pipeline = Pause()
    runner = JobRunner(repo, lambda: pipeline)
    job = runner.start(project.project_id)
    assert pipeline.entered.wait(5)
    runner.cancel(project.project_id, job.job_id)
    pipeline.release.set()
    finished = _wait(runner, project.project_id, job.job_id)
    runner.shutdown()
    assert finished.status == JobStatus.CANCELLED
    assert finished.stage_results["StemSeparation"].status == JobStatus.COMPLETED
    assert "RhythmAndStructure" not in finished.stage_results or finished.stage_results["RhythmAndStructure"].status != JobStatus.COMPLETED
    loaded = repo.load(project.project_id)
    assert any(stem.role == StemRole.DRUMS for stem in loaded.stems)


def test_short_clip_completes(tmp_path) -> None:
    repo, project = _seed(tmp_path, seconds=0.25)
    runner = JobRunner(repo)
    job = runner.start(project.project_id)
    finished = _wait(runner, project.project_id, job.job_id)
    runner.shutdown()
    assert finished.status == JobStatus.COMPLETED
    loaded = repo.load(project.project_id)
    assert loaded.training_data_consent is False
    assert len(loaded.stems) >= 6
