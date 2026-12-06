from __future__ import annotations

import numpy as np

from app.engines.media import write_wav
from tests.conftest import wait_for_job


def _tone_wav(path, seconds: float = 0.3) -> None:
    sample_rate = 44100
    times = np.arange(int(sample_rate * seconds)) / sample_rate
    tone = (0.2 * np.sin(2 * np.pi * 220 * times)).astype(np.float32)
    write_wav(path, np.stack([tone, tone], axis=1), sample_rate)


def test_health_and_cors(client) -> None:
    response = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert set(body["capabilities"]) == {"demucs", "basicPitch", "librosa", "ytDlp", "ffmpeg"}
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    exposed = {item.strip() for item in response.headers["access-control-expose-headers"].split(",")}
    assert {"Content-Disposition", "X-Export-Fallback", "X-Export-Format"} <= exposed
    assert "X-Requested-Format" not in exposed


def test_youtube_validation(client) -> None:
    missing_scheme = client.post("/api/v1/projects/import/youtube", json={"url": "not-a-url"})
    assert missing_scheme.status_code == 422
    health = client.get("/api/v1/health").json()
    if not health["capabilities"]["ytDlp"] or not health["capabilities"]["ffmpeg"]:
        unavailable = client.post(
            "/api/v1/projects/import/youtube",
            json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
        )
        assert unavailable.status_code == 503
        assert unavailable.json()["detail"]


def test_original_media_rejects_paths_outside_the_project(client, tmp_path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    source = tmp_path / "tone.wav"
    _tone_wav(source)
    with source.open("rb") as handle:
        created = client.post(
            "/api/v1/projects/import/file",
            files={"file": ("tone.wav", handle, "audio/wav")},
            data={"title": "Tone"},
        )
    assert created.status_code == 201, created.text
    project = created.json()["project"]
    project_id = project["projectId"]
    job = wait_for_job(client, project_id, created.json()["job"]["jobId"])
    assert job["status"] == "Completed"
    stored_path = project["mediaAsset"]["sourceUriOrPath"]
    project["mediaAsset"]["sourceUriOrPath"] = str(secret)
    saved = client.put(f"/api/v1/projects/{project_id}", json=project)
    assert saved.status_code == 200, saved.text
    assert saved.json()["mediaAsset"]["sourceUriOrPath"] == stored_path
    media = client.get(f"/api/v1/projects/{project_id}/media/original")
    assert media.status_code == 200
    assert media.content.startswith(b"RIFF")
    assert b"top-secret" not in media.content


def test_empty_upload_is_rejected(client) -> None:
    response = client.post(
        "/api/v1/projects/import/file",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert response.status_code == 422


def test_file_import_range_and_short_analysis(client, tmp_path) -> None:
    source = tmp_path / "tone.wav"
    _tone_wav(source)
    with source.open("rb") as handle:
        created = client.post(
            "/api/v1/projects/import/file",
            files={"file": ("tone.wav", handle, "audio/wav")},
            data={"title": "Tone", "instrumentKind": "Guitar", "stringCount": "6"},
        )
    assert created.status_code == 201, created.text
    payload = created.json()
    assert payload["project"]["trainingDataConsent"] is False
    project_id = payload["project"]["projectId"]
    job_id = payload["job"]["jobId"]
    job = wait_for_job(client, project_id, job_id)
    assert job["status"] == "Completed"
    original = client.get(
        f"/api/v1/projects/{project_id}/media/original",
        headers={"Range": "bytes=0-15"},
    )
    assert original.status_code == 206
    assert original.content.startswith(b"RIFF")
    assert original.headers["content-range"].startswith("bytes 0-15/")
    assert original.headers["accept-ranges"] == "bytes"


def test_demo_pipeline_exports_and_edits(client, monkeypatch) -> None:
    created = client.post("/api/v1/projects/demo", json={"title": "Demo Groove", "instrumentKind": "Guitar"})
    assert created.status_code == 201, created.text
    payload = created.json()
    project_id = payload["project"]["projectId"]
    job_id = payload["job"]["jobId"]
    assert payload["project"]["trainingDataConsent"] is False
    job = wait_for_job(client, project_id, job_id, timeout=60)
    assert job["status"] == "Completed", job
    assert job["progress"] == 1
    for stage in ("Ingest", "StemSeparation", "RhythmAndStructure", "NoteTranscription", "FingeringOptimization"):
        assert job["stageResults"][stage]["status"] == "Completed"

    project = client.get(f"/api/v1/projects/{project_id}").json()
    roles = {stem["role"] for stem in project["stems"]}
    assert {"FullMix", "Guitar", "Bass", "Drums", "Vocals", "BackingNoGuitar"} <= roles
    assert project["timelineSync"]["tempoMap"]
    bpm = project["timelineSync"]["tempoMap"][0]["bpm"]
    assert 100 <= bpm <= 150
    assert project["timelineSync"]["chords"]
    assert project["timelineSync"]["sections"]
    guitar = next(track for track in project["tracks"] if track["instrumentProfile"]["instrumentKind"] == "Guitar")
    assert guitar["events"]
    assert set(guitar["fingeringLayers"]) >= {"OriginalReproduction", "OptimizedFingering", "Simplified"}
    assert any(item["targetType"] in {"MusicalEvent", "Tuning", "Capo", "Fingering", "BeatGrid"} for item in project["hypotheses"])

    stem_id = next(stem["stemId"] for stem in project["stems"] if stem["role"] == "Guitar")
    peaks = client.get(f"/api/v1/projects/{project_id}/stems/{stem_id}/peaks", params={"buckets": 64})
    assert peaks.status_code == 200
    peak_body = peaks.json()
    assert peak_body["buckets"] == 64
    assert len(peak_body["peaks"]) == 64
    assert max(peak_body["peaks"]) > 0

    spectrogram = client.get(
        f"/api/v1/projects/{project_id}/stems/{stem_id}/spectrogram",
        params={"frames": 32, "bins": 24},
    )
    assert spectrogram.status_code == 200
    spec = spectrogram.json()
    assert spec["frames"] == 32
    assert spec["bins"] == 24
    assert len(spec["magnitudes"]) == 32
    assert len(spec["magnitudes"][0]) == 24

    onsets = [event["onsetMs"] for track in project["tracks"] for event in track["events"]]
    ticks = [event["onsetTick"] for track in project["tracks"] for event in track["events"]]
    adjusted = client.post(
        f"/api/v1/projects/{project_id}/timeline/adjust-beat-grid",
        json={"tempoMultiplier": 2, "timeSignature": {"numerator": 4, "denominator": 4}},
    )
    assert adjusted.status_code == 200, adjusted.text
    adjusted_body = adjusted.json()
    assert adjusted_body["timelineSync"]["tempoMap"][0]["bpm"] == pytest_approx(bpm * 2)
    new_onsets = [event["onsetMs"] for track in adjusted_body["tracks"] for event in track["events"]]
    new_ticks = [event["onsetTick"] for track in adjusted_body["tracks"] for event in track["events"]]
    assert new_onsets == onsets
    assert new_ticks != ticks or all(tick == 0 for tick in ticks)

    event = guitar["events"][0]
    mode = "OptimizedFingering"
    project["tracks"] = adjusted_body["tracks"]
    project["timelineSync"] = adjusted_body["timelineSync"]
    guitar = next(track for track in project["tracks"] if track["trackId"] == guitar["trackId"])
    guitar["events"][0]["reviewStatus"] = "UserConfirmed"
    guitar["fingeringLayers"][mode]["assignments"][event["eventId"]] = {
        "eventId": event["eventId"],
        "stringIndex": 2,
        "fret": 5,
        "finger": 1,
        "source": "UserConfirmed",
        "confidence": 1,
    }
    saved = client.put(f"/api/v1/projects/{project_id}", json=project)
    assert saved.status_code == 200, saved.text
    recomputed = client.post(
        f"/api/v1/projects/{project_id}/tracks/{guitar['trackId']}/recompute-fingering",
        json={
            "mode": mode,
            "constraints": [
                {
                    "constraintId": "lock-open",
                    "scope": "SingleEvent",
                    "constraintType": "LockFingering",
                    "targetId": guitar["events"][-1]["eventId"],
                    "payload": {"stringIndex": 1, "fret": 0},
                    "isActive": True,
                }
            ],
        },
    )
    assert recomputed.status_code == 200, recomputed.text
    layer = recomputed.json()["fingeringLayer"]
    kept = layer["assignments"][event["eventId"]]
    assert kept["stringIndex"] == 2
    assert kept["fret"] == 5
    assert kept["source"] == "UserConfirmed"
    refreshed = client.get(f"/api/v1/projects/{project_id}").json()
    refreshed_guitar = next(track for track in refreshed["tracks"] if track["trackId"] == guitar["trackId"])
    assert refreshed_guitar["events"][0]["onsetMs"] == event["onsetMs"]
    assert set(refreshed_guitar["fingeringLayers"]) >= {"OriginalReproduction", "OptimizedFingering", "Simplified"}

    midi = client.post(f"/api/v1/projects/{project_id}/export/midi")
    assert midi.status_code == 200
    assert midi.content[:4] == b"MThd"
    gp5 = client.post(f"/api/v1/projects/{project_id}/export/gp5")
    assert gp5.status_code == 200
    assert b"FICHIER GUITAR PRO v5.10" in gp5.content[:40]
    mix = client.post(
        f"/api/v1/projects/{project_id}/export/audio",
        json={"mode": "backing_no_guitar", "format": "wav"},
    )
    assert mix.status_code == 200, mix.text
    assert mix.content[:4] == b"RIFF"
    assert mix.headers["x-export-format"] == "wav"
    assert mix.headers.get("x-export-fallback") is None
    mp3 = client.post(
        f"/api/v1/projects/{project_id}/export/audio",
        json={"mode": "custom_mix", "format": "mp3", "stemGains": {stem_id: 1.0}},
    )
    assert mp3.status_code == 200
    if mp3.headers.get("x-export-fallback") == "wav":
        assert mp3.content[:4] == b"RIFF"
        assert mp3.headers["x-export-format"] == "wav"
        assert mp3.headers["content-type"].startswith("audio/wav")
    else:
        assert mp3.headers["content-type"].startswith("audio/mpeg")
        assert mp3.headers["x-export-format"] == "mp3"
        assert mp3.headers.get("x-export-fallback") is None
    monkeypatch.setattr("app.exporters.audio.ffmpeg_available", lambda: False)
    fallback = client.post(
        f"/api/v1/projects/{project_id}/export/audio",
        json={"mode": "backing_no_guitar", "format": "mp3"},
        headers={"Origin": "http://127.0.0.1:5173"},
    )
    assert fallback.status_code == 200, fallback.text
    assert fallback.content[:4] == b"RIFF"
    assert fallback.headers["content-type"].startswith("audio/wav")
    assert fallback.headers["x-export-fallback"] == "wav"
    assert fallback.headers["x-export-format"] == "wav"
    assert fallback.headers["content-disposition"].endswith('.wav"') or ".wav" in fallback.headers["content-disposition"]
    exposed = {item.strip() for item in fallback.headers["access-control-expose-headers"].split(",")}
    assert {"Content-Disposition", "X-Export-Fallback", "X-Export-Format"} <= exposed
    bundle = client.get(f"/api/v1/projects/{project_id}/export/project")
    assert bundle.status_code == 200
    assert bundle.json()["trainingDataConsent"] is False

    with client.stream("GET", f"/api/v1/projects/{project_id}/jobs/{job_id}/events") as stream:
        assert stream.status_code == 200
        text = "".join(stream.iter_text())
    assert text.count("event: progress") >= 3
    assert "Completed" in text

    listing = client.get("/api/v1/projects")
    assert any(item["projectId"] == project_id for item in listing.json()["projects"])
    deleted = client.delete(f"/api/v1/projects/{project_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "projectId": project_id}
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404


def pytest_approx(value: float, tolerance: float = 0.6):
    class _Approx:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, (int, float)) and abs(float(other) - value) <= tolerance

    return _Approx()
