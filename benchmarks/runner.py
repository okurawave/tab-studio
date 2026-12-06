"""Benchmark execution orchestrator against apps/api via TestClient or HTTP."""

from __future__ import annotations

import platform
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from benchmarks import __version__
from benchmarks.datasets import DatasetLoader
from benchmarks.metrics import (
    aggregate_by_playing_condition,
    aggregate_layer_summaries,
    aggregate_oracle_fingering,
    compute_summary_delta,
    evaluate_prediction,
)
from benchmarks.oracle import evaluate_oracle_fingering
from benchmarks.resources import IN_PROCESS_MODE, ResourceMonitor, aggregate_run_resources, resources_for_remote_transport
from benchmarks.parsers import (
    parse_gp5_bytes,
    parse_midi_bytes,
    parse_raw_project,
    pyguitarpro_available,
    pyguitarpro_version,
)
from benchmarks.schema import BenchmarkCase
from benchmarks.synth import ffmpeg_path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_API_ROOT = _REPO_ROOT / "apps" / "api"
if _API_ROOT.is_dir() and str(_API_ROOT) not in sys.path:
    sys.path.insert(0, str(_API_ROOT))

try:
    from fastapi.testclient import TestClient

    from app.main import create_app
except ImportError:  # pragma: no cover - optional when only --api-url HTTP mode is used
    TestClient = None  # type: ignore[assignment]
    create_app = None  # type: ignore[assignment]


class ApiTransport(ABC):
    """Minimal HTTP transport interface shared by TestClient and live API servers."""

    @property
    @abstractmethod
    def mode_label(self) -> str:
        """Human-readable transport description."""

    @property
    @abstractmethod
    def base_url(self) -> str:
        """Base URL for reporting."""

    @abstractmethod
    def get_json(self, path: str) -> dict[str, Any]:
        """Perform GET and return parsed JSON."""

    @abstractmethod
    def post_file_json(
        self,
        path: str,
        *,
        filename: str,
        content: bytes,
        mime_type: str,
        form_data: dict[str, str],
    ) -> dict[str, Any]:
        """Perform multipart POST and return parsed JSON."""

    @abstractmethod
    def post_bytes(self, path: str) -> bytes:
        """Perform POST and return raw response bytes."""

    @abstractmethod
    def delete(self, path: str) -> None:
        """Perform DELETE (best-effort cleanup)."""

    @abstractmethod
    def close(self) -> None:
        """Release resources."""


class InProcessTestClientTransport(ApiTransport):
    """Run directly against ``apps/api`` FastAPI ``create_app`` via ``TestClient``."""

    def __init__(self) -> None:
        if create_app is None or TestClient is None:
            raise RuntimeError(
                "In-process TestClient mode requires apps/api and fastapi installed. "
                "Install apps/api (`pip install -e apps/api[dev]`) or pass `--api-url`."
            )
        self._tmpdir = tempfile.TemporaryDirectory(prefix="tabstudio-bench-api-")
        self._app = create_app(Path(self._tmpdir.name))
        self._client = TestClient(self._app)
        self._client.__enter__()

    @property
    def mode_label(self) -> str:
        return IN_PROCESS_MODE

    @property
    def base_url(self) -> str:
        return "testclient://apps/api"

    def get_json(self, path: str) -> dict[str, Any]:
        resp = self._client.get(path)
        resp.raise_for_status()
        return resp.json()

    def post_file_json(
        self,
        path: str,
        *,
        filename: str,
        content: bytes,
        mime_type: str,
        form_data: dict[str, str],
    ) -> dict[str, Any]:
        resp = self._client.post(
            path,
            files={"file": (filename, content, mime_type)},
            data=form_data,
        )
        resp.raise_for_status()
        return resp.json()

    def post_bytes(self, path: str) -> bytes:
        resp = self._client.post(path)
        resp.raise_for_status()
        return bytes(resp.content)

    def delete(self, path: str) -> None:
        self._client.delete(path)

    def close(self) -> None:
        try:
            self._client.__exit__(None, None, None)
        finally:
            self._app.state.jobs.shutdown()
            self._tmpdir.cleanup()


class HttpApiTransport(ApiTransport):
    """Run against a live Tab Studio API server over HTTP."""

    def __init__(self, base_url: str, *, timeout_s: float = 120.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self._base_url, timeout=timeout_s)

    @property
    def mode_label(self) -> str:
        return "http-server"

    @property
    def base_url(self) -> str:
        return self._base_url

    def get_json(self, path: str) -> dict[str, Any]:
        resp = self._client.get(path)
        resp.raise_for_status()
        return resp.json()

    def post_file_json(
        self,
        path: str,
        *,
        filename: str,
        content: bytes,
        mime_type: str,
        form_data: dict[str, str],
    ) -> dict[str, Any]:
        resp = self._client.post(
            path,
            files={"file": (filename, content, mime_type)},
            data=form_data,
        )
        resp.raise_for_status()
        return resp.json()

    def post_bytes(self, path: str) -> bytes:
        resp = self._client.post(path)
        resp.raise_for_status()
        return bytes(resp.content)

    def delete(self, path: str) -> None:
        self._client.delete(path)

    def close(self) -> None:
        self._client.close()


def _git_commit_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip() or None
    except OSError:
        return None
    return None


def _wait_for_job(
    transport: ApiTransport,
    project_id: str,
    job_id: str,
    *,
    timeout_s: float = 180.0,
    poll_interval_s: float = 0.03,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = transport.get_json(f"/api/v1/projects/{project_id}/jobs/{job_id}")
        if last.get("status") in {"Completed", "Failed", "Cancelled"}:
            return last
        time.sleep(poll_interval_s)
    raise TimeoutError(f"Analysis job {job_id} did not finish within {timeout_s:.1f}s (last={last})")


def _ground_truth_summary(case: BenchmarkCase) -> dict[str, Any]:
    gt = case.ground_truth
    return {
        "bpm": gt.bpm,
        "duration_ms": gt.duration_ms,
        "note_count": len(gt.notes),
        "beat_count": len(gt.beats_ms),
        "voicing_group_count": len(gt.voicing_groups),
        "chords": [c.symbol for c in gt.chords],
        "tags": gt.tags,
    }


def _backend_audit(job: dict[str, Any] | None) -> dict[str, Any]:
    if not job:
        return {
            "requested_backends": {},
            "active_backends": {},
            "fallback_used": False,
            "fallback_reasons": [],
        }
    return {
        "requested_backends": dict(job.get("requestedBackends") or {}),
        "active_backends": dict(job.get("activeBackends") or {}),
        "fallback_used": bool(job.get("fallbackUsed")),
        "fallback_reasons": [str(item) for item in (job.get("fallbackReasons") or [])],
    }


def _import_form(
    case: BenchmarkCase,
    *,
    transcription_backend: str | None,
    separation_backend: str | None,
) -> dict[str, str]:
    form = {
        "title": case.case_id,
        "instrumentKind": case.ground_truth.instrument_kind,
    }
    if transcription_backend:
        form["transcriptionBackend"] = transcription_backend
    if separation_backend:
        form["separationBackend"] = separation_backend
    return form


def _empty_resources() -> dict[str, Any]:
    return {
        "peak_ram_mb": None,
        "peak_vram_mb": None,
        "peak_vram_note": None,
    }


def evaluate_case(
    transport: ApiTransport,
    case: BenchmarkCase,
    *,
    generation_mode: str | None = None,
    cleanup_project: bool = True,
    job_timeout_s: float = 180.0,
    transcription_backend: str | None = None,
    separation_backend: str | None = None,
) -> dict[str, Any]:
    """Run one benchmark case end-to-end and evaluate raw, MIDI, and GP5 layers."""
    gt = case.ground_truth
    oracle = evaluate_oracle_fingering(gt, generation_mode=generation_mode)
    if case.status != "ready" or case.audio_path is None:
        return {
            "case_id": case.case_id,
            "description": gt.description,
            "status": "skipped",
            "skip_reason": case.skip_reason or "Audio artifact not available.",
            "ground_truth": _ground_truth_summary(case),
            "requested_backends": {},
            "active_backends": {},
            "fallback_used": False,
            "fallback_reasons": [],
            "peak_ram_mb": None,
            "peak_vram_mb": None,
            "peak_vram_note": None,
            "oracle_fingering": oracle,
            "layers": {},
        }

    audio_bytes = case.audio_path.read_bytes()
    project_id: str | None = None
    resources = _empty_resources()

    def _import_and_wait() -> dict[str, Any]:
        nonlocal project_id
        created = transport.post_file_json(
            "/api/v1/projects/import/file",
            filename=case.audio_path.name,
            content=audio_bytes,
            mime_type=case.audio_mime_type,
            form_data=_import_form(
                case,
                transcription_backend=transcription_backend,
                separation_backend=separation_backend,
            ),
        )
        project_id = str(created["project"]["projectId"])
        job_id = str(created["job"]["jobId"])
        return _wait_for_job(transport, project_id, job_id, timeout_s=job_timeout_s)

    try:
        started = time.perf_counter()
        if transport.mode_label == IN_PROCESS_MODE:
            with ResourceMonitor() as monitor:
                final_job = _import_and_wait()
            resources = monitor.snapshot()
        else:
            final_job = _import_and_wait()
            resources = resources_for_remote_transport()
        wall_time_ms = (time.perf_counter() - started) * 1000.0
        audit = _backend_audit(final_job)

        if final_job.get("status") != "Completed":
            return {
                "case_id": case.case_id,
                "description": gt.description,
                "status": "failed",
                "error": final_job.get("error") or f"Job ended with status {final_job.get('status')}",
                "warnings": final_job.get("warnings") or [],
                "requested_backends": audit["requested_backends"],
                "active_backends": audit["active_backends"],
                "fallback_used": audit["fallback_used"],
                "fallback_reasons": audit["fallback_reasons"],
                "peak_ram_mb": resources["peak_ram_mb"],
                "peak_vram_mb": resources["peak_vram_mb"],
                "peak_vram_note": resources["peak_vram_note"],
                "oracle_fingering": oracle,
                "layers": {},
            }

        project_json = transport.get_json(f"/api/v1/projects/{project_id}")

        stage_results = final_job.get("stageResults") or {}
        stage_durations_ms = {
            stage: float(info["durationMs"])
            for stage, info in stage_results.items()
            if info and info.get("durationMs") is not None
        }
        stage_engines = {
            stage: info.get("engineName")
            for stage, info in stage_results.items()
            if info
        }

        # Layer 1: Raw API transcription
        raw_track = parse_raw_project(
            project_json,
            instrument_kind=gt.instrument_kind,
            generation_mode=generation_mode,
        )
        raw_eval = evaluate_prediction(
            gt,
            raw_track,
            processing_time_ms=wall_time_ms,
            stage_durations_ms=stage_durations_ms,
            resources=resources,
        )

        # Layer 2: MIDI export
        midi_start = time.perf_counter()
        midi_bytes = transport.post_bytes(f"/api/v1/projects/{project_id}/export/midi")
        midi_export_ms = (time.perf_counter() - midi_start) * 1000.0
        midi_track = parse_midi_bytes(
            midi_bytes,
            track_index=0,
            time_origin_ms=raw_track.time_origin_ms,
            fallback_duration_ms=gt.duration_ms,
        )
        midi_eval = evaluate_prediction(gt, midi_track, processing_time_ms=midi_export_ms)
        midi_eval["delta_vs_raw"] = compute_summary_delta(raw_eval["summary"], midi_eval["summary"])
        midi_eval["total_rtf"] = (
            round((wall_time_ms + midi_export_ms) / gt.duration_ms, 6) if gt.duration_ms > 0 else None
        )

        # Layer 3: GP5 export
        gp5_start = time.perf_counter()
        gp5_bytes = transport.post_bytes(f"/api/v1/projects/{project_id}/export/gp5")
        gp5_export_ms = (time.perf_counter() - gp5_start) * 1000.0
        gp5_track, gp5_unavailable = parse_gp5_bytes(
            gp5_bytes,
            track_index=0,
            time_origin_ms=raw_track.time_origin_ms,
        )
        if gp5_track is None:
            gp5_eval: dict[str, Any] = {
                "status": "unavailable",
                "layer": "gp5_export",
                "reason": gp5_unavailable or "GP5 parser unavailable.",
                "export_bytes": len(gp5_bytes),
                "export_time_ms": round(gp5_export_ms, 3),
                "summary": None,
                "metrics": None,
                "delta_vs_raw": None,
                "total_rtf": (
                    round((wall_time_ms + gp5_export_ms) / gt.duration_ms, 6) if gt.duration_ms > 0 else None
                ),
            }
        else:
            gp5_eval = evaluate_prediction(gt, gp5_track, processing_time_ms=gp5_export_ms)
            gp5_eval["delta_vs_raw"] = compute_summary_delta(raw_eval["summary"], gp5_eval["summary"])
            gp5_eval["total_rtf"] = (
                round((wall_time_ms + gp5_export_ms) / gt.duration_ms, 6) if gt.duration_ms > 0 else None
            )

        return {
            "case_id": case.case_id,
            "description": gt.description,
            "status": "ok",
            "audio_file": case.audio_path.name,
            "audio_mime_type": case.audio_mime_type,
            "warnings": final_job.get("warnings") or [],
            "engines": stage_engines,
            "requested_backends": audit["requested_backends"],
            "active_backends": audit["active_backends"],
            "fallback_used": audit["fallback_used"],
            "fallback_reasons": audit["fallback_reasons"],
            "peak_ram_mb": resources["peak_ram_mb"],
            "peak_vram_mb": resources["peak_vram_mb"],
            "peak_vram_note": resources["peak_vram_note"],
            "oracle_fingering": oracle,
            "ground_truth": _ground_truth_summary(case),
            "estimated_chords": [c.symbol for c in raw_track.chords],
            "layers": {
                "raw_transcription": raw_eval,
                "midi_export": midi_eval,
                "gp5_export": gp5_eval,
            },
        }
    finally:
        if cleanup_project and project_id is not None:
            try:
                transport.delete(f"/api/v1/projects/{project_id}")
            except Exception:
                pass


def _suite_backend_fields(
    case_results: list[dict[str, Any]],
    *,
    transcription_backend: str | None,
    separation_backend: str | None,
) -> dict[str, Any]:
    completed = [case for case in case_results if case.get("status") == "ok"]
    recorded = (completed[0].get("requested_backends") or {}) if completed else {}
    active_backends = dict((completed[0].get("active_backends") or {})) if completed else {}
    reasons: list[str] = []
    seen: set[str] = set()
    fallback_used = False
    for case in case_results:
        if case.get("fallback_used"):
            fallback_used = True
        for reason in case.get("fallback_reasons") or []:
            text = str(reason)
            if text not in seen:
                seen.add(text)
                reasons.append(text)
        case_active = case.get("active_backends") or {}
        if case.get("status") == "ok" and case_active and case_active != active_backends:
            active_backends = dict(case_active)
    return {
        "requested_backends": {
            "transcriptionBackend": transcription_backend or recorded.get("transcriptionBackend") or "server-default",
            "separationBackend": separation_backend or recorded.get("separationBackend") or "server-default",
        },
        "active_backends": active_backends,
        "fallback_used": fallback_used,
        "fallback_reasons": reasons,
    }


def run_benchmark_suite(
    loader: DatasetLoader,
    *,
    work_dir: Path,
    api_url: str | None = None,
    generation_mode: str | None = None,
    cleanup_projects: bool = True,
    dataset_label: str = "synthetic",
    seed_offset: int = 0,
    job_timeout_s: float = 180.0,
    transcription_backend: str | None = None,
    separation_backend: str | None = None,
) -> dict[str, Any]:
    """Execute all cases from ``loader`` and return a complete structured result payload."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cases = loader.load(work_dir)

    transport: ApiTransport = (
        HttpApiTransport(api_url) if api_url else InProcessTestClientTransport()
    )
    try:
        health = transport.get_json("/api/v1/health")
        case_results = [
            evaluate_case(
                transport,
                case,
                generation_mode=generation_mode,
                cleanup_project=cleanup_projects,
                job_timeout_s=job_timeout_s,
                transcription_backend=transcription_backend,
                separation_backend=separation_backend,
            )
            for case in cases
        ]
    finally:
        transport.close()

    agg_raw = aggregate_layer_summaries(case_results, "raw_transcription")
    agg_midi = aggregate_layer_summaries(case_results, "midi_export")
    agg_gp5 = aggregate_layer_summaries(case_results, "gp5_export")
    by_condition = {
        "raw_transcription": aggregate_by_playing_condition(case_results, "raw_transcription"),
        "midi_export": aggregate_by_playing_condition(case_results, "midi_export"),
        "gp5_export": aggregate_by_playing_condition(case_results, "gp5_export"),
    }
    oracle = aggregate_oracle_fingering(case_results)
    resources = aggregate_run_resources(case_results)
    backends = _suite_backend_fields(
        case_results,
        transcription_backend=transcription_backend,
        separation_backend=separation_backend,
    )

    return {
        "schema_version": 2,
        "benchmark_version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "git_commit": _git_commit_sha(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "api_mode": transport.mode_label,
            "api_url": transport.base_url,
            "api_health": health,
            "pyguitarpro_available": pyguitarpro_available(),
            "pyguitarpro_version": pyguitarpro_version(),
            "ffmpeg_available": ffmpeg_path() is not None,
        },
        "config": {
            "dataset": dataset_label,
            "generation_mode": generation_mode or "active_default",
            "seed_offset": seed_offset,
            "case_count": len(cases),
            "transcription_backend": transcription_backend or "server-default",
            "separation_backend": separation_backend or "server-default",
        },
        "requested_backends": backends["requested_backends"],
        "active_backends": backends["active_backends"],
        "fallback_used": backends["fallback_used"],
        "fallback_reasons": backends["fallback_reasons"],
        "peak_ram_mb": resources["peak_ram_mb"],
        "peak_vram_mb": resources["peak_vram_mb"],
        "peak_vram_note": resources["peak_vram_note"],
        "aggregates": {
            "raw_transcription": agg_raw,
            "midi_export": agg_midi,
            "gp5_export": agg_gp5,
            "export_deltas_vs_raw": {
                "midi_export": compute_summary_delta(agg_raw["summary"], agg_midi["summary"]),
                "gp5_export": compute_summary_delta(agg_raw["summary"], agg_gp5["summary"]),
            },
            "by_condition": by_condition,
            "oracle_fingering": oracle,
        },
        "cases": case_results,
    }
