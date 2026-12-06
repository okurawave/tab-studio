from __future__ import annotations

import numpy as np
import pytest

from app.config import configured_separation_backend
from app.domain.ids import new_id
from app.domain.models import AudioStem, InstrumentKind, SeparationBackend, SourceType, StemRole, TranscriptionBackend
from app.domain.profiles import default_profile
from app.engines import basic_pitch_onnx
from app.engines.basic_pitch_onnx import (
    MIDI_OFFSET,
    BasicPitchOnnxError,
    _constrain_frequency,
    ensure_model_path,
    probe_basic_pitch_onnx,
    reset_runtime_caches,
    transcribe_audio_onnx,
)
from app.engines.dsp import midi_to_hz
from app.engines.transcription import _profile_frequency_bounds, transcribe_project_detailed
from app.services.factory import make_project
from app.engines.media import synthesize_demo, write_wav
from app.engines.ml_health import detect_torch_device, reset_ml_health_caches
from app.engines.rhythm import analyze_rhythm
from app.engines.stems import separate_with_metadata
from app.routers.projects import _resolve_analysis_options
from app.routers.schemas import DemoCreate, YouTubeImport
from tests.conftest import wait_for_job


def _arpeggio_audio(pitches: list[int], sample_rate: int = 44100) -> np.ndarray:
    total = int((0.4 + len(pitches) * 0.5) * sample_rate)
    mono = np.zeros(total, dtype=np.float32)
    for idx, midi in enumerate(pitches):
        start = int((0.2 + idx * 0.5) * sample_rate)
        dur = int(0.42 * sample_rate)
        t = np.arange(dur, dtype=np.float32) / sample_rate
        hz = midi_to_hz(midi)
        wave = (
            np.sin(2 * np.pi * hz * t)
            + 0.5 * np.sin(2 * np.pi * 2 * hz * t)
            + 0.25 * np.sin(2 * np.pi * 3 * hz * t)
        ) * np.exp(-3.5 * t)
        mono[start : start + dur] += (wave * 0.6).astype(np.float32)
    return np.stack([mono, mono], axis=1)


def _tone_wav(path, seconds: float = 0.35) -> None:
    sample_rate = 44100
    times = np.arange(int(sample_rate * seconds)) / sample_rate
    tone = (0.25 * np.sin(2 * np.pi * 220 * times)).astype(np.float32)
    write_wav(path, np.stack([tone, tone], axis=1), sample_rate)


@pytest.fixture(autouse=True)
def _clean_ml_caches():
    reset_runtime_caches()
    reset_ml_health_caches()
    yield
    reset_runtime_caches()
    reset_ml_health_caches()


def test_basic_pitch_onnx_inference_extracts_notes() -> None:
    model_path = ensure_model_path(auto_download=True)
    assert model_path.is_file()
    probe = probe_basic_pitch_onnx(refresh=True)
    assert probe.package_available is True
    assert probe.onnx_model_ready is True
    assert probe.model_loaded is True
    assert probe.inference_verified is True
    assert probe.reason is None

    expected_pitches = [52, 57, 62, 67]  # E3, A3, D4, G4
    audio = _arpeggio_audio(expected_pitches)
    notes = transcribe_audio_onnx(audio, 44100, min_freq=75.0, max_freq=1400.0)
    detected_pitches = [pitch for _start, _end, pitch, _amp in notes]
    assert expected_pitches == detected_pitches
    assert all(end > start >= 0.0 and 0.05 <= amp <= 1.0 for start, end, _p, amp in notes)


def test_basic_pitch_onnx_silent_audio_returns_empty_without_error() -> None:
    ensure_model_path(auto_download=True)
    silence = np.zeros((22050, 2), dtype=np.float32)
    notes = transcribe_audio_onnx(silence, 22050, min_freq=75.0, max_freq=1400.0)
    assert notes == []


def test_basic_pitch_onnx_missing_explicit_model_raises_clear_error(tmp_path, monkeypatch) -> None:
    missing = tmp_path / "missing.onnx"
    monkeypatch.setenv("TABSTUDIO_BASIC_PITCH_MODEL_PATH", str(missing))
    with pytest.raises(BasicPitchOnnxError, match="missing.onnx"):
        transcribe_audio_onnx(np.zeros((4410, 2), dtype=np.float32), 44100)


def test_enhanced_health_reports_verified_model_and_failure_reasons(client, tmp_path, monkeypatch) -> None:
    ensure_model_path(auto_download=True)
    healthy = client.get("/api/v1/health", params={"refresh": "true"})
    assert healthy.status_code == 200
    body = healthy.json()
    assert set(body["capabilities"]) == {"demucs", "basicPitch", "librosa", "ytDlp", "ffmpeg"}
    assert body["capabilities"]["basicPitch"] is True
    assert body["capabilities"]["librosa"] is True
    runtime = body["mlRuntime"]
    assert runtime["device"] in {"cuda", "mps", "cpu"}
    assert runtime["onnxRuntimeAvailable"] is True
    assert runtime["transcription"]["onnxModelReady"] is True
    assert runtime["transcription"]["modelLoaded"] is True
    assert runtime["transcription"]["inferenceVerified"] is True
    assert runtime["transcription"]["reason"] is None
    assert runtime["rhythm"]["backend"] == "librosa-beat-chroma"

    missing = tmp_path / "does-not-exist.onnx"
    monkeypatch.setenv("TABSTUDIO_BASIC_PITCH_MODEL_PATH", str(missing))
    missing_resp = client.get("/api/v1/health", params={"refresh": "true"})
    assert missing_resp.status_code == 200
    missing_body = missing_resp.json()
    assert missing_body["capabilities"]["basicPitch"] is False
    assert missing_body["mlRuntime"]["transcription"]["onnxModelReady"] is False
    assert missing_body["mlRuntime"]["transcription"]["inferenceVerified"] is False
    assert "does-not-exist.onnx" in (missing_body["mlRuntime"]["transcription"]["reason"] or "")

    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"not-a-valid-onnx-protobuf" * 100)
    monkeypatch.setenv("TABSTUDIO_BASIC_PITCH_MODEL_PATH", str(corrupt))
    corrupt_resp = client.get("/api/v1/health", params={"refresh": "true"})
    assert corrupt_resp.status_code == 200
    corrupt_body = corrupt_resp.json()
    assert corrupt_body["capabilities"]["basicPitch"] is False
    assert corrupt_body["mlRuntime"]["transcription"]["onnxModelReady"] is True
    assert corrupt_body["mlRuntime"]["transcription"]["modelLoaded"] is False
    assert corrupt_body["mlRuntime"]["transcription"]["inferenceVerified"] is False
    assert corrupt_body["mlRuntime"]["transcription"]["reason"]


def test_backend_switching_dsp_vs_onnx_without_silent_fallback(client) -> None:
    ensure_model_path(auto_download=True)

    dsp_created = client.post(
        "/api/v1/projects/demo",
        json={
            "title": "DSP Baseline",
            "instrumentKind": "Guitar",
            "transcriptionBackend": "dsp",
            "separationBackend": "dsp",
        },
    )
    assert dsp_created.status_code == 201, dsp_created.text
    dsp_pid = dsp_created.json()["project"]["projectId"]
    dsp_job = wait_for_job(client, dsp_pid, dsp_created.json()["job"]["jobId"], timeout=45)
    assert dsp_job["status"] == "Completed"
    assert dsp_job["requestedBackends"] == {
        "separationBackend": "dsp",
        "transcriptionBackend": "dsp",
    }
    assert dsp_job["activeBackends"]["NoteTranscription"] == "dsp-stft-peaks"
    assert dsp_job["activeBackends"]["StemSeparation"] == "dsp-mid-side-hpss"
    assert dsp_job["fallbackUsed"] is False
    assert dsp_job["fallbackReasons"] == []
    dsp_project = client.get(f"/api/v1/projects/{dsp_pid}").json()
    assert dsp_project["analysisMetadata"]["fallbackUsed"] is False
    assert dsp_project["analysisMetadata"]["activeBackends"]["NoteTranscription"] == "dsp-stft-peaks"

    onnx_created = client.post(
        "/api/v1/projects/demo",
        json={
            "title": "ONNX Mode",
            "instrumentKind": "Guitar",
            "transcriptionBackend": "basic-pitch-onnx",
            "separationBackend": "dsp",
        },
    )
    assert onnx_created.status_code == 201, onnx_created.text
    onnx_pid = onnx_created.json()["project"]["projectId"]
    onnx_job = wait_for_job(client, onnx_pid, onnx_created.json()["job"]["jobId"], timeout=45)
    assert onnx_job["status"] == "Completed"
    assert onnx_job["activeBackends"]["NoteTranscription"] == "basic-pitch-onnx"
    assert onnx_job["stageResults"]["NoteTranscription"]["fallbackUsed"] is False
    assert onnx_job["fallbackUsed"] is False
    assert onnx_job["fallbackReasons"] == []
    onnx_project = client.get(f"/api/v1/projects/{onnx_pid}").json()
    assert onnx_project["analysisMetadata"]["activeBackends"]["NoteTranscription"] == "basic-pitch-onnx"
    assert onnx_project["analysisMetadata"]["fallbackUsed"] is False
    guitar = next(track for track in onnx_project["tracks"] if track["instrumentProfile"]["instrumentKind"] == "Guitar")
    assert len(guitar["events"]) > 0


def test_unavailable_ml_backend_records_explicit_fallback_metadata(client, tmp_path, monkeypatch) -> None:
    missing = tmp_path / "missing-model.onnx"
    monkeypatch.setenv("TABSTUDIO_BASIC_PITCH_MODEL_PATH", str(missing))
    created = client.post(
        "/api/v1/projects/demo",
        json={
            "title": "Fallback Audit",
            "instrumentKind": "Guitar",
            "transcriptionBackend": "auto",
            "separationBackend": "auto",
        },
    )
    assert created.status_code == 201, created.text
    project_id = created.json()["project"]["projectId"]
    job = wait_for_job(client, project_id, created.json()["job"]["jobId"], timeout=45)
    assert job["status"] == "Completed"
    assert job["fallbackUsed"] is True
    assert any("NoteTranscription:" in reason and "missing-model.onnx" in reason for reason in job["fallbackReasons"])
    assert job["stageResults"]["NoteTranscription"]["engineName"] == "dsp-stft-peaks"
    assert job["stageResults"]["NoteTranscription"]["fallbackUsed"] is True
    assert "missing-model.onnx" in (job["stageResults"]["NoteTranscription"]["fallbackReason"] or "")
    project = client.get(f"/api/v1/projects/{project_id}").json()
    assert project["analysisMetadata"]["fallbackUsed"] is True
    assert any("NoteTranscription:" in reason for reason in project["analysisMetadata"]["fallbackReasons"])


def test_import_file_validates_and_honors_backend_form_fields(client, tmp_path) -> None:
    source = tmp_path / "tone.wav"
    _tone_wav(source)
    with source.open("rb") as handle:
        bad = client.post(
            "/api/v1/projects/import/file",
            files={"file": ("tone.wav", handle, "audio/wav")},
            data={"transcriptionBackend": "unknown-engine"},
        )
    assert bad.status_code == 422

    with source.open("rb") as handle:
        good = client.post(
            "/api/v1/projects/import/file",
            files={"file": ("tone.wav", handle, "audio/wav")},
            data={
                "title": "DSP Tone",
                "transcriptionBackend": "dsp",
                "separationBackend": "dsp",
            },
        )
    assert good.status_code == 201, good.text
    job = wait_for_job(client, good.json()["project"]["projectId"], good.json()["job"]["jobId"])
    assert job["status"] == "Completed"
    assert job["activeBackends"]["NoteTranscription"] == "dsp-stft-peaks"
    assert job["fallbackUsed"] is False


def test_separation_none_passes_original_audio_and_is_not_a_fallback(monkeypatch) -> None:
    audio = np.linspace(-0.2, 0.2, 800, dtype=np.float32)
    stereo = np.stack([audio, audio * 0.5], axis=1)
    outcome = separate_with_metadata(stereo, 44100, backend=SeparationBackend.NONE)
    assert outcome.engine_name == "none-bypass"
    assert outcome.fallback_used is False
    assert outcome.fallback_reason is None
    assert outcome.warnings == []
    np.testing.assert_allclose(outcome.stems[StemRole.GUITAR], stereo)
    np.testing.assert_allclose(outcome.stems[StemRole.FULL_MIX], stereo)
    assert float(np.max(np.abs(outcome.stems[StemRole.BASS]))) == 0.0
    assert float(np.max(np.abs(outcome.stems[StemRole.DRUMS]))) == 0.0
    assert float(np.max(np.abs(outcome.stems[StemRole.VOCALS]))) == 0.0
    assert float(np.max(np.abs(outcome.stems[StemRole.BACKING_NO_GUITAR]))) == 0.0

    resolved = _resolve_analysis_options("basic-pitch-onnx", "none")
    assert resolved.transcription_backend == TranscriptionBackend.BASIC_PITCH_ONNX
    assert resolved.separation_backend == SeparationBackend.NONE
    demo = DemoCreate.model_validate({"separationBackend": "none", "transcriptionBackend": "dsp"})
    youtube = YouTubeImport.model_validate(
        {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "separationBackend": "none"}
    )
    assert demo.separation_backend == SeparationBackend.NONE
    assert youtube.separation_backend == SeparationBackend.NONE

    monkeypatch.setenv("TABSTUDIO_SEPARATION_BACKEND", "none")
    assert configured_separation_backend() == "none"
    monkeypatch.setenv("TABSTUDIO_SEPARATION_BACKEND", "not-a-backend")
    assert configured_separation_backend() == "auto"


def test_demo_and_file_import_record_none_bypass_without_fallback(client, tmp_path) -> None:
    created = client.post(
        "/api/v1/projects/demo",
        json={
            "title": "Solo Bypass",
            "instrumentKind": "Guitar",
            "transcriptionBackend": "dsp",
            "separationBackend": "none",
        },
    )
    assert created.status_code == 201, created.text
    project_id = created.json()["project"]["projectId"]
    job = wait_for_job(client, project_id, created.json()["job"]["jobId"], timeout=45)
    assert job["status"] == "Completed"
    assert job["requestedBackends"] == {
        "separationBackend": "none",
        "transcriptionBackend": "dsp",
    }
    assert job["activeBackends"]["StemSeparation"] == "none-bypass"
    assert job["activeBackends"]["NoteTranscription"] == "dsp-stft-peaks"
    assert job["fallbackUsed"] is False
    assert job["fallbackReasons"] == []
    assert job["stageResults"]["StemSeparation"]["fallbackUsed"] is False
    assert job["stageResults"]["StemSeparation"]["engineName"] == "none-bypass"
    project = client.get(f"/api/v1/projects/{project_id}").json()
    assert project["analysisMetadata"]["activeBackends"]["StemSeparation"] == "none-bypass"
    assert project["analysisMetadata"]["fallbackUsed"] is False

    source = tmp_path / "tone.wav"
    _tone_wav(source)
    with source.open("rb") as handle:
        uploaded = client.post(
            "/api/v1/projects/import/file",
            files={"file": ("tone.wav", handle, "audio/wav")},
            data={"transcriptionBackend": "dsp", "separationBackend": "none"},
        )
    assert uploaded.status_code == 201, uploaded.text
    uploaded_job = wait_for_job(
        client,
        uploaded.json()["project"]["projectId"],
        uploaded.json()["job"]["jobId"],
    )
    assert uploaded_job["status"] == "Completed"
    assert uploaded_job["activeBackends"]["StemSeparation"] == "none-bypass"
    assert uploaded_job["fallbackUsed"] is False
    assert uploaded_job["fallbackReasons"] == []


def test_separation_backend_switching_and_torch_device_detection(monkeypatch) -> None:
    audio = np.zeros((4410, 2), dtype=np.float32)
    dsp_out = separate_with_metadata(audio, 44100, backend=SeparationBackend.DSP)
    assert dsp_out.engine_name == "dsp-mid-side-hpss"
    assert dsp_out.fallback_used is False
    assert dsp_out.fallback_reason is None

    monkeypatch.setattr("app.engines.stems.optional_module", lambda _name: None)
    auto_out = separate_with_metadata(audio, 44100, backend=SeparationBackend.AUTO)
    assert auto_out.engine_name == "dsp-mid-side-hpss"
    assert auto_out.fallback_used is True
    assert auto_out.fallback_reason is not None and "StemSeparation:" in auto_out.fallback_reason

    class _FakeCuda:
        def is_available(self) -> bool:
            return True

    class _FakeTorch:
        cuda = _FakeCuda()

    monkeypatch.setattr("app.engines.ml_health.optional_module", lambda name: _FakeTorch() if name == "torch" else None)
    assert detect_torch_device("auto") == "cuda"
    assert detect_torch_device("cpu") == "cpu"


def test_rhythm_uses_librosa_and_accurate_dsp_fallback(monkeypatch) -> None:
    audio, sr = synthesize_demo(bars=4)
    librosa_draft = analyze_rhythm(audio, sr)
    assert librosa_draft.engine_name == "librosa-beat-chroma"
    assert abs(librosa_draft.bpm - 120.0) < 2.0
    assert librosa_draft.numerator == 4

    monkeypatch.setattr("app.engines.rhythm.optional_module", lambda _name: None)
    dsp_draft = analyze_rhythm(audio, sr)
    assert dsp_draft.engine_name == "autocorrelation-chroma"
    assert abs(dsp_draft.bpm - 120.0) < 1.5
    assert dsp_draft.numerator == 4


def test_auto_download_disabled_reports_unready_without_network(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TABSTUDIO_BASIC_PITCH_MODEL_PATH", raising=False)
    monkeypatch.setenv("TABSTUDIO_MODEL_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.setenv("TABSTUDIO_BASIC_PITCH_AUTO_DOWNLOAD", "0")
    monkeypatch.setattr(basic_pitch_onnx, "_bundled_basic_pitch_onnx", lambda: None)

    probe = probe_basic_pitch_onnx(refresh=True)
    assert probe.package_available is True
    assert probe.onnx_model_ready is False
    assert probe.inference_verified is False
    assert probe.reason is not None and "auto-download is disabled" in probe.reason

    with pytest.raises(BasicPitchOnnxError, match="auto-download is disabled"):
        ensure_model_path()


def _bin_kept(fmin: float, fmax: float, midi: int) -> bool:
    onsets = np.ones((4, 88), dtype=np.float32)
    frames = np.ones((4, 88), dtype=np.float32)
    kept, _frames = _constrain_frequency(onsets, frames, fmin, fmax)
    return float(kept[0, midi - MIDI_OFFSET]) == 1.0


def test_profile_frequency_bounds_keep_extended_open_strings() -> None:
    seven = _profile_frequency_bounds(default_profile(InstrumentKind.GUITAR, 7))
    assert _bin_kept(seven[0], seven[1], 35) is True
    assert _bin_kept(75.0, 1400.0, 35) is False
    six = _profile_frequency_bounds(default_profile(InstrumentKind.GUITAR, 6))
    assert _bin_kept(six[0], six[1], 38) is True
    five = _profile_frequency_bounds(default_profile(InstrumentKind.BASS, 5))
    assert _bin_kept(five[0], five[1], 23) is True
    assert _bin_kept(35.0, 350.0, 23) is False


def test_onnx_transcription_uses_profile_bounds(monkeypatch) -> None:
    captured: list[float | None] = []

    def fake_onnx(_audio: np.ndarray, _sample_rate: int, **kwargs: object) -> list[tuple[float, float, int, float]]:
        min_freq = kwargs.get("min_freq")
        captured.append(float(min_freq) if isinstance(min_freq, (int, float)) else None)
        return []

    monkeypatch.setattr("app.engines.transcription.transcribe_audio_onnx", fake_onnx)

    def load_stem(_stem: AudioStem) -> tuple[np.ndarray, int]:
        return np.full((2000, 2), 0.2, dtype=np.float32), 22050

    guitar = make_project(
        title="Seven",
        artist="",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="memory",
        original_filename="seven.wav",
        duration_ms=1000.0,
        sample_rate=22050,
        instrument_kind=InstrumentKind.GUITAR,
        string_count=7,
    )
    transcribe_project_detailed(guitar, load_stem, backend=TranscriptionBackend.BASIC_PITCH_ONNX)
    assert captured and captured[0] is not None
    assert captured[0] < midi_to_hz(35)

    captured.clear()
    bass = make_project(
        title="Five",
        artist="",
        source_type=SourceType.AUDIO_FILE,
        source_uri_or_path="memory",
        original_filename="five.wav",
        duration_ms=1000.0,
        sample_rate=22050,
        instrument_kind=InstrumentKind.BASS,
        string_count=5,
    )
    bass.stems.append(
        AudioStem(
            stem_id=new_id(),
            asset_id=bass.media_asset.asset_id,
            role=StemRole.BASS,
            label="Bass",
            ready=True,
        )
    )
    transcribe_project_detailed(bass, load_stem, backend=TranscriptionBackend.BASIC_PITCH_ONNX)
    assert len(captured) >= 2
    assert captured[1] is not None
    assert captured[1] < midi_to_hz(23)
