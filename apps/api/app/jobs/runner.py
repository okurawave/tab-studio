"""Background 6-stage transcription job runner with real-time SSE progress pub/sub."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.config import Settings
from app.domain.ids import new_id, utc_now_iso
from app.domain.models import (
    AnalysisInfo,
    ChordSymbol,
    GuitarScore,
    GuitarStyleHint,
    InstrumentSetup,
    JobProgress,
    JobStage,
    MediaAssets,
    Project,
    ProjectStatus,
    RawNoteEvent,
    ScoreTrack,
    TrackRole,
)
from app.pipeline.demo import write_demo_audio
from app.pipeline.ingest import IngestResult, ingest_file, ingest_url
from app.pipeline.rhythm_chords import analyze_rhythm_and_chords
from app.pipeline.separation import separate_stems
from app.pipeline.transcriber import get_transcriber
from app.storage.repository import ProjectRepository

TERMINAL_STAGES = frozenset({JobStage.COMPLETED, JobStage.FAILED})


@dataclass
class _Subscriber:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[JobProgress | None]


class JobRunner:
    """Runs transcription jobs off the event loop and broadcasts `JobProgress` to SSE subscribers."""

    def __init__(
        self,
        repository: ProjectRepository,
        settings: Settings,
        max_workers: int = 2,
    ) -> None:
        self.repository = repository
        self.settings = settings
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tabstudio-job")
        self._lock = threading.RLock()
        self._jobs: dict[str, JobProgress] = {}  # project_id -> latest JobProgress
        self._futures: dict[str, Future[None]] = {}  # project_id -> running future
        self._subscribers: dict[str, list[_Subscriber]] = {}

    def shutdown(self, wait: bool = False) -> None:
        with self._lock:
            for subs in self._subscribers.values():
                for sub in subs:
                    try:
                        sub.loop.call_soon_threadsafe(sub.queue.put_nowait, None)
                    except RuntimeError:
                        pass
            self._subscribers.clear()
        self._executor.shutdown(wait=wait)

    def clear_project(self, project_id: str) -> None:
        with self._lock:
            self._jobs.pop(project_id, None)
            self._futures.pop(project_id, None)
            subs = self._subscribers.pop(project_id, [])
            for sub in subs:
                try:
                    sub.loop.call_soon_threadsafe(sub.queue.put_nowait, None)
                except RuntimeError:
                    pass

    def get_progress(self, project_id: str) -> JobProgress | None:
        with self._lock:
            existing = self._jobs.get(project_id)
            if existing is not None:
                return existing.model_copy(deep=True)

        # Synthesize status from persisted project on disk (survives server restarts)
        project = self.repository.get(project_id)
        if project is None:
            return None
        stage_map = {
            ProjectStatus.QUEUED: (JobStage.QUEUED, 0.0, "Queued"),
            ProjectStatus.PROCESSING: (JobStage.TRANSCRIPTION, 0.5, "Processing"),
            ProjectStatus.READY: (JobStage.COMPLETED, 1.0, "Transcription complete"),
            ProjectStatus.FAILED: (JobStage.FAILED, 1.0, project.error or "Transcription failed"),
        }
        stage, pct, msg = stage_map[project.status]
        return JobProgress(
            job_id=f"job_persisted_{project.project_id}",
            project_id=project.project_id,
            stage=stage,
            status=project.status,
            progress=pct,
            message=msg,
            updated_at=project.updated_at,
            error=project.error,
        )

    def subscribe(self, project_id: str) -> tuple[asyncio.Queue[JobProgress | None], JobProgress | None]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[JobProgress | None] = asyncio.Queue()
        sub = _Subscriber(loop=loop, queue=queue)
        with self._lock:
            current = self._jobs.get(project_id)
            snapshot = current.model_copy(deep=True) if current is not None else None
            if snapshot is None or snapshot.stage not in TERMINAL_STAGES:
                self._subscribers.setdefault(project_id, []).append(sub)
        if snapshot is None:
            snapshot = self.get_progress(project_id)
        return queue, snapshot

    def unsubscribe(self, project_id: str, queue: asyncio.Queue[JobProgress | None]) -> None:
        with self._lock:
            subs = self._subscribers.get(project_id)
            if not subs:
                return
            self._subscribers[project_id] = [s for s in subs if s.queue is not queue]
            if not self._subscribers[project_id]:
                self._subscribers.pop(project_id, None)

    def wait_for_project(self, project_id: str, timeout: float = 60.0) -> JobProgress | None:
        with self._lock:
            fut = self._futures.get(project_id)
        if fut is not None:
            fut.result(timeout=timeout)
        return self.get_progress(project_id)

    def _emit(
        self,
        *,
        job_id: str,
        project_id: str,
        stage: JobStage,
        status: ProjectStatus,
        progress: float,
        message: str,
        error: str | None = None,
    ) -> JobProgress:
        event = JobProgress(
            job_id=job_id,
            project_id=project_id,
            stage=stage,
            status=status,
            progress=max(0.0, min(1.0, float(progress))),
            message=message,
            updated_at=utc_now_iso(),
            error=error,
        )
        with self._lock:
            self._jobs[project_id] = event
            subs = list(self._subscribers.get(project_id, ()))
            if stage in TERMINAL_STAGES:
                self._subscribers.pop(project_id, None)
        for sub in subs:
            try:
                sub.loop.call_soon_threadsafe(sub.queue.put_nowait, event.model_copy(deep=True))
                if stage in TERMINAL_STAGES:
                    sub.loop.call_soon_threadsafe(sub.queue.put_nowait, None)
            except RuntimeError:
                pass
        return event

    def _submit(self, project_id: str, fn, *args, **kwargs) -> str:
        job_id = new_id("job")
        self._emit(
            job_id=job_id,
            project_id=project_id,
            stage=JobStage.QUEUED,
            status=ProjectStatus.QUEUED,
            progress=0.0,
            message="Queued for analysis",
        )
        fut = self._executor.submit(fn, job_id, project_id, *args, **kwargs)
        with self._lock:
            self._futures[project_id] = fut
        return job_id

    def submit_url_job(
        self,
        project_id: str,
        url: str,
        style_hint: GuitarStyleHint,
        transcriber: str | None = None,
    ) -> str:
        return self._submit(
            project_id,
            self._run_full_pipeline,
            "url",
            url,
            None,
            None,
            style_hint,
            transcriber,
        )

    def submit_file_job(
        self,
        project_id: str,
        upload_path: Path,
        original_filename: str,
        style_hint: GuitarStyleHint,
        transcriber: str | None = None,
    ) -> str:
        return self._submit(
            project_id,
            self._run_full_pipeline,
            "file",
            None,
            upload_path,
            original_filename,
            style_hint,
            transcriber,
        )

    def submit_demo_job(
        self,
        project_id: str,
        style_hint: GuitarStyleHint,
        transcriber: str | None = None,
    ) -> str:
        return self._submit(
            project_id,
            self._run_full_pipeline,
            "demo",
            None,
            None,
            None,
            style_hint,
            transcriber,
        )

    def submit_reanalyze_job(
        self,
        project_id: str,
        style_hint: GuitarStyleHint | None = None,
        transcriber: str | None = None,
        from_stage: Literal["separation", "transcription"] | None = None,
    ) -> str:
        return self._submit(
            project_id,
            self._run_reanalyze_pipeline,
            style_hint,
            transcriber,
            from_stage,
        )

    def _allow_heavy_ml(self) -> bool:
        return os.environ.get("TABSTUDIO_DISABLE_HEAVY_ML", "").strip().lower() not in (
            "1",
            "true",
            "yes",
        )

    def _run_full_pipeline(
        self,
        job_id: str,
        project_id: str,
        mode: Literal["url", "file", "demo"],
        url: str | None,
        upload_path: Path | None,
        original_filename: str | None,
        style_hint: GuitarStyleHint,
        transcriber_name: str | None,
    ) -> None:
        started = time.perf_counter()
        try:
            project = self.repository.get(project_id)
            if project is None:
                raise RuntimeError(f"Project not found: {project_id}")

            project.status = ProjectStatus.PROCESSING
            project.error = None
            project.warnings = []
            project.updated_at = utc_now_iso()
            self.repository.save(project)

            media_dir = self.repository.media_dir(project_id, create=True)

            # Stage 1: Ingest
            self._emit(
                job_id=job_id,
                project_id=project_id,
                stage=JobStage.INGEST,
                status=ProjectStatus.PROCESSING,
                progress=0.10,
                message="Preparing audio & video media",
            )
            if mode == "url":
                assert url is not None
                ingest: IngestResult = ingest_url(url, media_dir, download_video=True)
            elif mode == "file":
                assert upload_path is not None
                ingest = ingest_file(upload_path, media_dir, original_filename=original_filename)
            else:
                ingest = write_demo_audio(media_dir, style_hint=style_hint)

            if not project.title or project.title in ("Untitled", "New Transcription", "Demo Track"):
                project.title = ingest.title
            if not project.artist and ingest.artist:
                project.artist = ingest.artist
            project.media = MediaAssets(
                has_full_mix=ingest.full_mix_path.is_file(),
                has_guitar=False,
                has_backing=False,
                has_video=ingest.has_video and ingest.video_path is not None and ingest.video_path.is_file(),
                duration_ms=ingest.duration_ms,
                sample_rate=ingest.sample_rate,
            )
            project.warnings.extend(ingest.warnings)
            project.updated_at = utc_now_iso()
            self.repository.save(project)

            self._run_stages_2_to_6(
                job_id=job_id,
                project=project,
                media_dir=media_dir,
                style_hint=style_hint,
                transcriber_name=transcriber_name,
                start_from="separation",
                started_at=started,
            )
        except Exception as exc:
            self._mark_failed(job_id, project_id, exc)

    def _run_reanalyze_pipeline(
        self,
        job_id: str,
        project_id: str,
        style_hint: GuitarStyleHint | None,
        transcriber_name: str | None,
        from_stage: Literal["separation", "transcription"] | None,
    ) -> None:
        started = time.perf_counter()
        try:
            project = self.repository.get(project_id)
            if project is None:
                raise RuntimeError(f"Project not found: {project_id}")

            effective_style = style_hint or project.style_hint
            style_changed = style_hint is not None and style_hint != project.style_hint
            project.style_hint = effective_style
            project.status = ProjectStatus.PROCESSING
            project.error = None
            project.updated_at = utc_now_iso()
            self.repository.save(project)

            media_dir = self.repository.media_dir(project_id, create=True)
            has_guitar = (media_dir / "guitar.wav").is_file()
            has_anchors = len(project.score.beat_anchors) >= 2

            if from_stage is not None:
                start_from = from_stage
            elif style_changed or not has_guitar or not has_anchors:
                start_from = "separation"
            else:
                start_from = "transcription"

            if start_from == "transcription" and not (has_guitar and has_anchors):
                start_from = "separation"

            self._run_stages_2_to_6(
                job_id=job_id,
                project=project,
                media_dir=media_dir,
                style_hint=effective_style,
                transcriber_name=transcriber_name or project.analysis.transcriber_engine or None,
                start_from=start_from,
                started_at=started,
            )
        except Exception as exc:
            self._mark_failed(job_id, project_id, exc)

    def _run_stages_2_to_6(
        self,
        *,
        job_id: str,
        project: Project,
        media_dir: Path,
        style_hint: GuitarStyleHint,
        transcriber_name: str | None,
        start_from: Literal["separation", "transcription"],
        started_at: float,
    ) -> None:
        # Lazy imports so pipeline modules load cleanly on demand
        from app.pipeline.fingering import rank_capo_and_tunings, solve_fingering
        from app.pipeline.quantizer import quantize_raw_notes
        from app.pipeline.track_splitter import split_guitar_streams

        project_id = project.project_id
        allow_heavy = self._allow_heavy_ml()
        full_mix_path = media_dir / "full_mix.wav"
        guitar_path = media_dir / "guitar.wav"
        if not full_mix_path.is_file():
            raise FileNotFoundError(f"Missing full_mix.wav for project {project_id}")

        warnings = list(project.warnings)
        device_used = project.analysis.device_used or "cpu"
        mix_classification = project.analysis.mix_classification or "band_mix"
        separation_engine = project.analysis.separation_engine
        beat_engine = project.analysis.beat_engine

        chords: list[ChordSymbol] = []
        bpm = project.score.bpm or 120.0
        time_signature = project.score.time_signature or (4, 4)
        beat_anchors = list(project.score.beat_anchors)
        bass_path: Path | None = None
        lead_aux_path: Path | None = None
        stem_envelopes_path: Path | None = None

        if start_from == "separation":
            # Stage 2: Guitar stem separation
            self._emit(
                job_id=job_id,
                project_id=project_id,
                stage=JobStage.SEPARATION,
                status=ProjectStatus.PROCESSING,
                progress=0.28,
                message="Separating guitar stem",
            )
            sep = separate_stems(
                full_mix_path,
                media_dir,
                style_hint=style_hint,
                prefer_gpu=True,
                allow_demucs=allow_heavy,
            )
            mix_classification = sep.mix_classification
            separation_engine = sep.separation_engine
            guitar_path = sep.guitar_path
            bass_path = sep.bass_path
            lead_aux_path = sep.lead_aux_path
            stem_envelopes_path = sep.stem_envelopes_path
            if sep.device_used.startswith("cuda"):
                device_used = sep.device_used
            warnings.extend(sep.warnings)
            project.media.has_guitar = sep.guitar_path.is_file()
            project.media.has_backing = sep.backing_path.is_file()
            project.updated_at = utc_now_iso()
            self.repository.save(project)

            # Stage 3: Rhythm & Chords
            self._emit(
                job_id=job_id,
                project_id=project_id,
                stage=JobStage.RHYTHM_CHORDS,
                status=ProjectStatus.PROCESSING,
                progress=0.52,
                message="Tracking beats, BPM, and guitar chords",
            )
            rhythm_source = full_mix_path if mix_classification == "band_mix" else guitar_path
            rc = analyze_rhythm_and_chords(
                rhythm_source,
                prefer_gpu=True,
                allow_beat_this=allow_heavy,
                time_signature=None,
                guitar_wav_path=guitar_path if guitar_path.is_file() else None,
                bass_wav_path=bass_path if (bass_path is not None and bass_path.is_file()) else None,
            )
            bpm = rc.bpm
            time_signature = rc.time_signature
            beat_anchors = rc.beat_anchors
            chords = rc.chords
            beat_engine = rc.beat_engine
            if rc.device_used.startswith("cuda"):
                device_used = rc.device_used
            warnings.extend(rc.warnings)
            self.repository.write_json_artifact(
                project_id,
                "rhythm_base.json",
                {
                    "bpm": bpm,
                    "time_signature": list(time_signature),
                    "beat_anchors": [a.model_dump(mode="json") for a in beat_anchors],
                    "chords": [c.model_dump(mode="json") for c in chords],
                },
            )
        else:
            # Reuse existing measure chords and any cached Stage 2 aux artifacts when reanalyzing from transcription
            for m in project.score.measures:
                chords.extend(m.chords)
            cand_bass = media_dir / "bass_aux.wav"
            cand_lead = media_dir / "guitar_lead_aux.wav"
            cand_env = media_dir / "stem_envelopes.npz"
            if cand_bass.is_file():
                bass_path = cand_bass
            if cand_lead.is_file():
                lead_aux_path = cand_lead
            if cand_env.is_file():
                stem_envelopes_path = cand_env

        # Stage 4: Polyphonic Guitar Transcription
        self._emit(
            job_id=job_id,
            project_id=project_id,
            stage=JobStage.TRANSCRIPTION,
            status=ProjectStatus.PROCESSING,
            progress=0.72,
            message="Transcribing guitar notes",
        )
        effective_transcriber = transcriber_name
        is_auto_transcriber = not effective_transcriber or effective_transcriber.lower() in (
            "auto",
            "default",
        )
        if not allow_heavy and is_auto_transcriber:
            effective_transcriber = "guitar_dsp"

        backend = get_transcriber(
            effective_transcriber,
            custom_models_dir=self.settings.custom_models_dir,
        )
        raw_notes, trans_device, backend_used_id = self._run_transcriber_with_fallback(
            backend=backend,
            guitar_path=guitar_path,
            full_mix_path=full_mix_path if full_mix_path.is_file() else None,
            lead_aux_path=lead_aux_path,
            stem_envelopes_path=stem_envelopes_path,
            prefer_gpu=allow_heavy,
            allow_fallback=is_auto_transcriber,
            warnings=warnings,
        )
        if trans_device.startswith("cuda"):
            device_used = trans_device

        # Stage 5 & 6: Stream Splitting + Capo/Tuning Ranking + Quantization + Biomechanical Fingering
        self._emit(
            job_id=job_id,
            project_id=project_id,
            stage=JobStage.QUANTIZE_FINGERING,
            status=ProjectStatus.PROCESSING,
            progress=0.90,
            message="Quantizing rhythms and optimizing guitar fingering & capo",
        )
        split = split_guitar_streams(
            raw_notes,
            beat_anchors,
            bpm=bpm,
            mix_classification=mix_classification,
            time_signature=time_signature,
        )

        is_acoustic = style_hint in (GuitarStyleHint.SOLO_GUITAR, GuitarStyleHint.ACOUSTIC_BAND) or (
            mix_classification == "solo_guitar"
        )
        capo_candidates = rank_capo_and_tunings(
            split.main_notes or raw_notes,
            chords,
            is_acoustic=is_acoustic,
        )
        if capo_candidates:
            top = capo_candidates[0]
            setup = InstrumentSetup(
                tuning_name=top.tuning_name,
                open_strings_midi=list(top.open_strings_midi),
                capo_fret=top.capo_fret,
                is_acoustic=is_acoustic,
                fingering_mode=project.score.setup.fingering_mode,
            )
        else:
            setup = InstrumentSetup(
                is_acoustic=is_acoustic,
                fingering_mode=project.score.setup.fingering_mode,
            )

        def _build_solved_score(stream_notes: list[RawNoteEvent]) -> GuitarScore:
            note_timbre: dict[str, float] = {}
            quantized: GuitarScore = quantize_raw_notes(
                raw_notes=stream_notes,
                beat_anchors=beat_anchors,
                bpm=bpm,
                chords=chords,
                setup=setup,
                time_signature=time_signature,
                tempo_multiplier=1.0,
                beat_offset=0,
                note_timbre_out=note_timbre,
            )
            return solve_fingering(quantized, setup, note_timbre=note_timbre)

        main_score = _build_solved_score(split.main_notes)
        main_name = "Main統合" if split.is_multi_guitar else "Main Guitar"
        tracks: list[ScoreTrack] = [
            ScoreTrack(role=TrackRole.MAIN, name=main_name, score=main_score)
        ]
        if split.is_multi_guitar:
            lead_score = _build_solved_score(split.lead_notes)
            rhythm_score = _build_solved_score(split.rhythm_notes)
            tracks.append(ScoreTrack(role=TrackRole.LEAD, name="Lead Guitar", score=lead_score))
            tracks.append(ScoreTrack(role=TrackRole.RHYTHM, name="Rhythm Guitar", score=rhythm_score))

        elapsed = round(time.perf_counter() - started_at, 3)
        project.tracks = tracks
        project.active_track_id = tracks[0].track_id
        project.score = tracks[0].score
        project.capo_candidates = capo_candidates
        project.raw_notes = raw_notes
        project.warnings = warnings
        project.analysis = AnalysisInfo(
            mix_classification=mix_classification,
            separation_engine=separation_engine,
            beat_engine=beat_engine,
            transcriber_engine=backend_used_id,
            device_used=device_used,
            elapsed_sec=elapsed,
        )
        project.status = ProjectStatus.READY
        project.error = None
        project.updated_at = utc_now_iso()
        self.repository.save(project)

        self._emit(
            job_id=job_id,
            project_id=project_id,
            stage=JobStage.COMPLETED,
            status=ProjectStatus.READY,
            progress=1.0,
            message="Transcription complete",
        )

    def _run_transcriber_with_fallback(
        self,
        *,
        backend,
        guitar_path: Path,
        full_mix_path: Path | None,
        lead_aux_path: Path | None = None,
        stem_envelopes_path: Path | None = None,
        prefer_gpu: bool,
        allow_fallback: bool,
        warnings: list[str],
    ):
        def _invoke(b):
            kwargs: dict[str, object] = {"prefer_gpu": prefer_gpu}
            if getattr(b, "supports_full_mix", False) and full_mix_path is not None:
                kwargs["full_mix_path"] = full_mix_path
            if getattr(b, "supports_aux_stems", False):
                if lead_aux_path is not None and lead_aux_path.is_file():
                    kwargs["lead_aux_path"] = lead_aux_path
                if stem_envelopes_path is not None and stem_envelopes_path.is_file():
                    kwargs["stem_envelopes_path"] = stem_envelopes_path
            return b.transcribe(guitar_path, **kwargs)

        try:
            raw_notes, trans_device = _invoke(backend)
            return raw_notes, trans_device, backend.id
        except Exception as exc:
            if not allow_fallback or backend.id == "guitar_dsp":
                raise
            warnings.append(
                f"Transcriber '{backend.id}' failed ({type(exc).__name__}: {exc}); falling back."
            )
            for fallback_id in ("yourmt3", "basic_pitch", "guitar_dsp"):
                if fallback_id == backend.id:
                    continue
                fb = get_transcriber(fallback_id, custom_models_dir=self.settings.custom_models_dir)
                if fb.id != fallback_id or not fb.is_available():
                    continue
                try:
                    raw_notes, trans_device = _invoke(fb)
                    return raw_notes, trans_device, fb.id
                except Exception as fb_exc:
                    warnings.append(
                        f"Fallback transcriber '{fb.id}' failed ({type(fb_exc).__name__}: {fb_exc})."
                    )
            raise

    def _mark_failed(self, job_id: str, project_id: str, exc: Exception) -> None:
        err_msg = f"{type(exc).__name__}: {exc}"
        try:
            project = self.repository.get(project_id)
            if project is not None:
                project.status = ProjectStatus.FAILED
                project.error = err_msg
                project.updated_at = utc_now_iso()
                self.repository.save(project)
        except Exception:
            pass
        self._emit(
            job_id=job_id,
            project_id=project_id,
            stage=JobStage.FAILED,
            status=ProjectStatus.FAILED,
            progress=1.0,
            message="Transcription failed",
            error=err_msg,
        )
