from __future__ import annotations

import threading
import time
from collections.abc import Callable

from app.config import configured_separation_backend, configured_transcription_backend
from app.domain.ids import new_id
from app.domain.models import (
    AnalysisJob,
    AnalysisMetadata,
    AnalysisOptions,
    AnalysisStage,
    AudioStem,
    HypothesisTargetType,
    JobStatus,
    Project,
    SeparationBackend,
    StageResult,
    StemMixChannel,
    StemRole,
    TranscriptionBackend,
)
from app.engines.fingering import apply_all_modes
from app.engines.media import read_wav, write_wav
from app.engines.optional_imports import module_available
from app.engines.rhythm import apply_rhythm
from app.engines.stems import STEM_LABELS, separate_with_metadata
from app.engines.transcription import transcribe_project_detailed
from app.storage.repository import ProjectRepository

PipelineFactory = Callable[[], "AnalysisPipeline"]

_STAGE_PROGRESS = {
    AnalysisStage.INGEST: 0.12,
    AnalysisStage.STEM_SEPARATION: 0.34,
    AnalysisStage.RHYTHM_AND_STRUCTURE: 0.56,
    AnalysisStage.NOTE_TRANSCRIPTION: 0.78,
    AnalysisStage.FINGERING_OPTIMIZATION: 0.93,
}


def default_analysis_options() -> AnalysisOptions:
    return AnalysisOptions(
        transcription_backend=TranscriptionBackend(configured_transcription_backend()),
        separation_backend=SeparationBackend(configured_separation_backend()),
    )


def _requested_backends_map(options: AnalysisOptions) -> dict[str, str]:
    return {
        "separationBackend": options.separation_backend.value,
        "transcriptionBackend": options.transcription_backend.value,
    }


def _terminal(status: JobStatus) -> bool:
    return status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}


class JobBoard:
    """In-memory job history used by polling and SSE replay."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._history: dict[str, list[AnalysisJob]] = {}
        self._cancelled: set[str] = set()

    def create(self, job: AnalysisJob) -> None:
        with self._cv:
            self._history[job.job_id] = [job.model_copy(deep=True)]
            self._cv.notify_all()

    def publish(self, job: AnalysisJob) -> None:
        with self._cv:
            self._history.setdefault(job.job_id, []).append(job.model_copy(deep=True))
            self._cv.notify_all()

    def latest(self, job_id: str) -> AnalysisJob | None:
        with self._cv:
            history = self._history.get(job_id)
            if not history:
                return None
            return history[-1].model_copy(deep=True)

    def request_cancel(self, job_id: str) -> None:
        with self._cv:
            self._cancelled.add(job_id)
            self._cv.notify_all()

    def is_cancelled(self, job_id: str) -> bool:
        with self._cv:
            return job_id in self._cancelled

    def wait_from(self, job_id: str, cursor: int, timeout: float) -> tuple[list[AnalysisJob], int, bool]:
        deadline = time.monotonic() + timeout
        with self._cv:
            while True:
                history = self._history.get(job_id)
                if history is None:
                    return [], cursor, True
                if cursor < len(history):
                    fresh = [item.model_copy(deep=True) for item in history[cursor:]]
                    return fresh, len(history), _terminal(history[-1].status)
                if _terminal(history[-1].status):
                    return [], cursor, True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return [], cursor, False
                self._cv.wait(remaining)


class AnalysisPipeline:
    """One analysis pass. Tests can subclass a stage to inject failures or pauses."""

    def __init__(self, options: AnalysisOptions | None = None) -> None:
        self.options: AnalysisOptions = options or default_analysis_options()
        self.warnings: list[str] = []
        self.fallback_reasons: list[str] = []
        self.stage_fallbacks: dict[str, tuple[bool, str | None]] = {}

    def ingest(self, project: Project, repo: ProjectRepository) -> str:
        audio_path = repo.audio_path(project.project_id)
        audio, sample_rate = read_wav(audio_path)
        project.media_asset.duration_ms = float(audio.shape[0] / sample_rate * 1000.0)
        project.media_asset.sample_rate = int(sample_rate)
        full = next((stem for stem in project.stems if stem.role == StemRole.FULL_MIX), None)
        if full is None:
            full = AudioStem(
                stem_id=new_id(),
                asset_id=project.media_asset.asset_id,
                role=StemRole.FULL_MIX,
                label=STEM_LABELS[StemRole.FULL_MIX],
                ready=False,
            )
            project.stems.insert(0, full)
        destination = repo.stem_path(project.project_id, full.stem_id)
        if not destination.is_file():
            write_wav(destination, audio, sample_rate)
        full.ready = True
        full.label = STEM_LABELS[StemRole.FULL_MIX]
        _refresh_stem_mix(project)
        return "soundfile" if module_available("soundfile") else "wave"

    def separate(self, project: Project, repo: ProjectRepository) -> str:
        audio, sample_rate = read_wav(repo.audio_path(project.project_id))
        outcome = separate_with_metadata(
            audio,
            sample_rate,
            backend=self.options.separation_backend,
        )
        self.stage_fallbacks[AnalysisStage.STEM_SEPARATION.value] = (
            outcome.fallback_used,
            outcome.fallback_reason,
        )
        if outcome.warnings:
            self.warnings.extend(outcome.warnings)
        if outcome.fallback_used and outcome.fallback_reason:
            self.fallback_reasons.append(outcome.fallback_reason)
        existing = {stem.role: stem for stem in project.stems}
        written: list[AudioStem] = []
        for role, stem_audio in outcome.stems.items():
            previous = existing.get(role)
            stem_id = previous.stem_id if previous is not None else new_id()
            write_wav(repo.stem_path(project.project_id, stem_id), stem_audio, sample_rate)
            written.append(
                AudioStem(
                    stem_id=stem_id,
                    asset_id=project.media_asset.asset_id,
                    role=role,
                    label=STEM_LABELS[role],
                    time_offset_ms=0.0,
                    ready=True,
                )
            )
        project.stems = written
        _refresh_stem_mix(project)
        return outcome.engine_name

    def rhythm(self, project: Project, repo: ProjectRepository) -> str:
        audio, sample_rate = read_wav(repo.audio_path(project.project_id))
        return apply_rhythm(project, audio, sample_rate)

    def transcribe(self, project: Project, repo: ProjectRepository) -> str:
        def load_stem(stem: AudioStem):
            path = repo.stem_path(project.project_id, stem.stem_id)
            if not path.is_file():
                return None
            return read_wav(path)

        outcome = transcribe_project_detailed(
            project,
            load_stem,
            backend=self.options.transcription_backend,
        )
        self.stage_fallbacks[AnalysisStage.NOTE_TRANSCRIPTION.value] = (
            outcome.fallback_used,
            outcome.fallback_reason,
        )
        if outcome.warnings:
            self.warnings.extend(outcome.warnings)
        if outcome.fallback_used and outcome.fallback_reason:
            self.fallback_reasons.append(outcome.fallback_reason)
        return outcome.engine_name

    def finger(self, project: Project, repo: ProjectRepository) -> str:
        del repo
        event_ids = {event.event_id for track in project.tracks for event in track.events}
        project.hypotheses = [
            item
            for item in project.hypotheses
            if not (item.target_type == HypothesisTargetType.FINGERING and item.target_id in event_ids)
        ]
        for track in project.tracks:
            project.hypotheses.extend(apply_all_modes(track, project.constraints, track.instrument_profile))
        return "viterbi-dp"


class JobRunner:
    def __init__(self, repo: ProjectRepository, pipeline_factory: PipelineFactory | None = None) -> None:
        self.repo = repo
        self.pipeline_factory = pipeline_factory or (lambda: AnalysisPipeline())
        self.board = JobBoard()
        self._threads: list[threading.Thread] = []
        self._threads_lock = threading.Lock()

    def start(self, project_id: str, options: AnalysisOptions | None = None) -> AnalysisJob:
        resolved_options = options or default_analysis_options()
        job = AnalysisJob(
            job_id=new_id(),
            project_id=project_id,
            status=JobStatus.QUEUED,
            current_stage=AnalysisStage.INGEST,
            progress=0.0,
            message="Queued",
            requested_backends=_requested_backends_map(resolved_options),
        )
        self.board.create(job)
        thread = threading.Thread(
            target=self._run,
            args=(job.job_id, resolved_options),
            name=f"analysis-{job.job_id[:8]}",
            daemon=True,
        )
        with self._threads_lock:
            self._threads.append(thread)
        thread.start()
        return self.board.latest(job.job_id) or job

    def get(self, project_id: str, job_id: str) -> AnalysisJob | None:
        job = self.board.latest(job_id)
        if job is None or job.project_id != project_id:
            return None
        return job

    def cancel(self, project_id: str, job_id: str) -> AnalysisJob | None:
        job = self.get(project_id, job_id)
        if job is None:
            return None
        if _terminal(job.status):
            return job
        self.board.request_cancel(job_id)
        return self.board.latest(job_id)

    def shutdown(self) -> None:
        with self._threads_lock:
            threads = list(self._threads)
        for thread in threads:
            thread.join(timeout=1.5)

    def _run(self, job_id: str, options: AnalysisOptions) -> None:
        initial = self.board.latest(job_id)
        if initial is None:
            return
        project_id = initial.project_id
        pipeline = self.pipeline_factory()
        pipeline.options = options
        requested_backends = _requested_backends_map(options)
        stages: list[tuple[AnalysisStage, str, Callable[[Project, ProjectRepository], str]]] = [
            (AnalysisStage.INGEST, "Reading audio", pipeline.ingest),
            (AnalysisStage.STEM_SEPARATION, "Separating stems", pipeline.separate),
            (AnalysisStage.RHYTHM_AND_STRUCTURE, "Estimating tempo, chords, and sections", pipeline.rhythm),
            (AnalysisStage.NOTE_TRANSCRIPTION, "Transcribing notes", pipeline.transcribe),
            (AnalysisStage.FINGERING_OPTIMIZATION, "Optimizing fingering", pipeline.finger),
        ]
        job = initial
        job.requested_backends = requested_backends
        failed = False
        error: str | None = None
        for stage, message, function in stages:
            if self.board.is_cancelled(job_id):
                self._finish(
                    job,
                    JobStatus.CANCELLED,
                    stage,
                    "Cancelled",
                    pipeline.warnings,
                    pipeline.fallback_reasons,
                    error,
                )
                return
            job = self._update(
                job,
                JobStatus.RUNNING,
                stage,
                max(0.0, _STAGE_PROGRESS[stage] - 0.08),
                message,
                pipeline.warnings,
                pipeline.fallback_reasons,
                None,
            )
            started = time.perf_counter()
            try:
                with self.repo.lock(project_id):
                    project = self.repo.load(project_id)
                    engine = function(project, self.repo)
                    stage_fallback_used, stage_fallback_reason = pipeline.stage_fallbacks.get(
                        stage.value, (False, None)
                    )
                    job.active_backends[stage.value] = engine
                    project.analysis_metadata = AnalysisMetadata(
                        requested_backends=dict(requested_backends),
                        active_backends=dict(job.active_backends),
                        fallback_used=bool(pipeline.fallback_reasons),
                        fallback_reasons=list(pipeline.fallback_reasons),
                        warnings=list(pipeline.warnings),
                    )
                    self.repo.touch(project)
                elapsed = (time.perf_counter() - started) * 1000.0
                job.stage_results[stage.value] = StageResult(
                    status=JobStatus.COMPLETED,
                    duration_ms=elapsed,
                    engine_name=engine,
                    fallback_used=stage_fallback_used,
                    fallback_reason=stage_fallback_reason,
                )
                job = self._update(
                    job,
                    JobStatus.RUNNING,
                    stage,
                    _STAGE_PROGRESS[stage],
                    f"{message} complete",
                    pipeline.warnings,
                    pipeline.fallback_reasons,
                    None,
                )
            except Exception as exc:
                failed = True
                error = f"{stage.value} failed: {exc}"
                elapsed = (time.perf_counter() - started) * 1000.0
                job.stage_results[stage.value] = StageResult(
                    status=JobStatus.FAILED,
                    duration_ms=elapsed,
                    engine_name=None,
                )
                pipeline.warnings.append(error)
                job = self._update(
                    job,
                    JobStatus.RUNNING,
                    stage,
                    _STAGE_PROGRESS[stage],
                    error,
                    pipeline.warnings,
                    pipeline.fallback_reasons,
                    None,
                )
        if self.board.is_cancelled(job_id):
            self._finish(
                job,
                JobStatus.CANCELLED,
                job.current_stage,
                "Cancelled",
                pipeline.warnings,
                pipeline.fallback_reasons,
                error,
            )
            return
        if failed:
            self._finish(
                job,
                JobStatus.FAILED,
                job.current_stage,
                error or "Analysis failed",
                pipeline.warnings,
                pipeline.fallback_reasons,
                error,
            )
            return
        self._finish(
            job,
            JobStatus.COMPLETED,
            AnalysisStage.COMPLETED,
            "Analysis complete",
            pipeline.warnings,
            pipeline.fallback_reasons,
            None,
        )

    def _update(
        self,
        job: AnalysisJob,
        status: JobStatus,
        stage: AnalysisStage,
        progress: float,
        message: str,
        warnings: list[str],
        fallback_reasons: list[str],
        error: str | None,
    ) -> AnalysisJob:
        updated = job.model_copy(deep=True)
        updated.status = status
        updated.current_stage = stage
        updated.progress = float(max(0.0, min(1.0, progress)))
        updated.message = message
        updated.warnings = list(warnings)
        updated.fallback_reasons = list(fallback_reasons)
        updated.fallback_used = bool(fallback_reasons)
        updated.error = error
        self.board.publish(updated)
        return updated

    def _finish(
        self,
        job: AnalysisJob,
        status: JobStatus,
        stage: AnalysisStage,
        message: str,
        warnings: list[str],
        fallback_reasons: list[str],
        error: str | None,
    ) -> None:
        progress = 1.0 if status == JobStatus.COMPLETED else job.progress
        self._update(job, status, stage, progress, message, warnings, fallback_reasons, error)


def _refresh_stem_mix(project: Project) -> None:
    previous = project.practice_state.stem_mix
    project.practice_state.stem_mix = {
        stem.stem_id: previous.get(stem.stem_id, StemMixChannel()) for stem in project.stems
    }
