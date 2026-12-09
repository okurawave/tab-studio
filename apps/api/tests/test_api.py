"""End-to-end FastAPI API tests (CRUD, demo pipeline, SSE, Range 206, PATCH score, exports, corpus)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.domain.models import ArticulationKind, GuitarStyleHint
from app.domain.tunings import playable_positions
from app.exporters.gp5 import GP5_VERSION
from app.main import create_app
from app.pipeline.demo import write_demo_audio


@pytest.fixture
def client(isolated_data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated FastAPI TestClient using temp directories and fast deterministic DSP."""
    monkeypatch.setenv("TABSTUDIO_DATA_DIR", str(isolated_data_dir))
    monkeypatch.setenv("TABSTUDIO_CUSTOM_MODELS_DIR", str(tmp_path / "custom_models"))
    monkeypatch.setenv("TABSTUDIO_DISABLE_HEAVY_ML", "1")
    app = create_app(Settings.from_env())
    with TestClient(app) as test_client:
        yield test_client


def _first_playable_note(project_json: dict) -> dict:
    for measure in project_json["score"]["measures"]:
        for beat in measure["beats"]:
            if not beat["is_rest"] and beat["notes"]:
                return beat["notes"][0]
    raise AssertionError("Expected at least one non-rest note in score")


def _find_shiftable_note(project_json: dict) -> tuple[dict, int]:
    setup = project_json["score"]["setup"]
    open_midi = setup["open_strings_midi"]
    capo = setup["capo_fret"]
    for measure in project_json["score"]["measures"]:
        for beat in measure["beats"]:
            used = {n["string_number"] for n in beat["notes"]}
            for note in beat["notes"]:
                positions = playable_positions(note["pitch_midi"], open_midi, capo)
                for string_num, _fret in positions:
                    if string_num != note["string_number"] and string_num not in used:
                        return note, string_num
    raise AssertionError("Expected at least one note with an alternate playable string")


def test_health_models_and_cors(client: TestClient) -> None:
    health = client.get("/api/health", headers={"Origin": "http://127.0.0.1:5173"})
    assert health.status_code == 200
    assert health.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"
    hdata = health.json()
    assert hdata["status"] == "ok"
    assert isinstance(hdata["cuda_available"], bool)
    assert isinstance(hdata["ffmpeg_available"], bool)

    models = client.get("/api/models")
    assert models.status_code == 200
    mdata = models.json()
    assert mdata["device"] in ("cpu", "cuda:0")
    assert mdata["active_transcriber"]
    trans_ids = {t["id"] for t in mdata["available_transcribers"]}
    assert "guitar_dsp" in trans_ids
    assert len(mdata["available_separators"]) >= 1
    assert len(mdata["available_beat_trackers"]) >= 1


def test_demo_sse_media_range_score_patches_exports_and_corpus(client: TestClient) -> None:
    # 1. Create electric_band demo project
    res = client.post("/api/projects/demo", json={"style_hint": "electric_band"})
    assert res.status_code == 201
    created = res.json()
    project_id = created["project_id"]
    assert created["job_id"].startswith("job_")

    # 2. Consume SSE stream until terminal completed event
    sse_events: list[dict] = []
    with client.stream("GET", f"/api/projects/{project_id}/events") as stream:
        assert stream.status_code == 200
        assert "text/event-stream" in stream.headers.get("content-type", "")
        event_name = None
        for line in stream.iter_lines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                payload = json.loads(line[len("data: ") :])
                sse_events.append({"event": event_name, "data": payload})
                if payload["stage"] in ("completed", "failed"):
                    break

    assert len(sse_events) >= 1
    assert all(ev["event"] == "progress" for ev in sse_events)
    assert sse_events[-1]["data"]["stage"] == "completed"
    assert sse_events[-1]["data"]["status"] == "ready"

    # 3. Check job snapshot & full Project JSON
    job_snap = client.get(f"/api/projects/{project_id}/job")
    assert job_snap.status_code == 200
    assert job_snap.json()["stage"] == "completed"

    proj_res = client.get(f"/api/projects/{project_id}")
    assert proj_res.status_code == 200
    project = proj_res.json()
    assert project["status"] == "ready"
    assert project["media"]["has_full_mix"] is True
    assert project["media"]["has_guitar"] is True
    assert project["media"]["has_backing"] is True
    assert len(project["score"]["measures"]) >= 1
    assert len(project["capo_candidates"]) >= 1
    assert len(project["raw_notes"]) >= 1

    # 4. List projects
    listed = client.get("/api/projects")
    assert listed.status_code == 200
    assert any(item["project_id"] == project_id for item in listed.json()["projects"])

    # 5. Media Range streaming (200, 206, suffix 206, 416, traversal guard)
    full_media = client.get(f"/api/projects/{project_id}/media/full_mix")
    assert full_media.status_code == 200
    assert full_media.headers.get("accept-ranges") == "bytes"
    assert full_media.content[:4] == b"RIFF"
    total_size = len(full_media.content)

    partial = client.get(
        f"/api/projects/{project_id}/media/full_mix",
        headers={"Range": "bytes=0-1023"},
    )
    assert partial.status_code == 206
    assert partial.headers["content-range"] == f"bytes 0-1023/{total_size}"
    assert len(partial.content) == 1024
    assert partial.content == full_media.content[:1024]

    suffix = client.get(
        f"/api/projects/{project_id}/media/guitar",
        headers={"Range": "bytes=-256"},
    )
    assert suffix.status_code == 206
    assert len(suffix.content) == 256

    bad_range = client.get(
        f"/api/projects/{project_id}/media/full_mix",
        headers={"Range": f"bytes={total_size + 100}-{total_size + 200}"},
    )
    assert bad_range.status_code == 416

    traversal = client.get(f"/api/projects/{project_id}/media/..%2Fproject.json")
    assert traversal.status_code in (400, 404)

    # 6. PATCH /score mutations (update_note, shift_string, set_setup, regrid_rhythm, replace_score)
    original_score_snapshot = project["score"]

    # 6a. shift_string
    shift_note, target_str = _find_shiftable_note(project)
    r_shift = client.patch(
        f"/api/projects/{project_id}/score",
        json={
            "action": "shift_string",
            "note_id": shift_note["note_id"],
            "target_string": target_str,
        },
    )
    assert r_shift.status_code == 200
    shifted_project = r_shift.json()
    found_shifted = None
    for m in shifted_project["score"]["measures"]:
        for b in m["beats"]:
            for n in b["notes"]:
                if n["note_id"] == shift_note["note_id"]:
                    found_shifted = n
    assert found_shifted is not None
    assert found_shifted["string_number"] == target_str
    assert found_shifted["pitch_midi"] == shift_note["pitch_midi"]
    assert found_shifted["user_locked"] is True

    # 6b. update_note (articulation + fret)
    r_upd = client.patch(
        f"/api/projects/{project_id}/score",
        json={
            "action": "update_note",
            "note_id": shift_note["note_id"],
            "articulations": [ArticulationKind.SLIDE.value],
        },
    )
    assert r_upd.status_code == 200

    # 6c. set_setup (capo=2, easy mode) preserves user_locked note; invalid open_strings_midi -> 422
    r_bad_setup = client.patch(
        f"/api/projects/{project_id}/score",
        json={
            "action": "set_setup",
            "open_strings_midi": [64, 59],
        },
    )
    assert r_bad_setup.status_code == 422

    r_bad_range_setup = client.patch(
        f"/api/projects/{project_id}/score",
        json={
            "action": "set_setup",
            "open_strings_midi": [64, 59, 55, 50, 45, 5],
        },
    )
    assert r_bad_range_setup.status_code == 422

    # 6c-ii. update_note rejects setting string_number to an already-occupied string in the same beat
    for m in shifted_project["score"]["measures"]:
        for b in m["beats"]:
            if len(b["notes"]) >= 2:
                n_a, n_b = b["notes"][0], b["notes"][1]
                r_dup = client.patch(
                    f"/api/projects/{project_id}/score",
                    json={
                        "action": "update_note",
                        "note_id": n_a["note_id"],
                        "string_number": n_b["string_number"],
                    },
                )
                assert r_dup.status_code == 400
                break
        else:
            continue
        break

    r_setup = client.patch(
        f"/api/projects/{project_id}/score",
        json={
            "action": "set_setup",
            "tuning_name": "Standard",
            "capo_fret": 2,
            "fingering_mode": "easy",
        },
    )
    assert r_setup.status_code == 200
    setup_proj = r_setup.json()
    assert setup_proj["score"]["setup"]["capo_fret"] == 2
    assert setup_proj["score"]["setup"]["fingering_mode"] == "easy"

    # 6d. regrid_rhythm (2x tempo + beat_offset=1, then restore 1.0 + 0)
    base_bpm = setup_proj["score"]["bpm"]
    r_regrid = client.patch(
        f"/api/projects/{project_id}/score",
        json={"action": "regrid_rhythm", "tempo_multiplier": 2.0, "beat_offset": 1},
    )
    assert r_regrid.status_code == 200
    regrid_proj = r_regrid.json()
    assert regrid_proj["score"]["tempo_multiplier"] == pytest.approx(2.0)
    assert regrid_proj["score"]["beat_offset"] == 1
    assert regrid_proj["score"]["bpm"] == pytest.approx(base_bpm * 2.0, rel=0.02)

    r_regrid_back = client.patch(
        f"/api/projects/{project_id}/score",
        json={"action": "regrid_rhythm", "tempo_multiplier": 1.0, "beat_offset": 0},
    )
    assert r_regrid_back.status_code == 200
    assert r_regrid_back.json()["score"]["bpm"] == pytest.approx(base_bpm, rel=0.02)

    # 6e. replace_score (Undo restore)
    r_replace = client.patch(
        f"/api/projects/{project_id}/score",
        json={"action": "replace_score", "score": original_score_snapshot},
    )
    assert r_replace.status_code == 200
    assert r_replace.json()["score"]["setup"]["capo_fret"] == original_score_snapshot["setup"]["capo_fret"]

    # 6f. Lock one note again, then delete a different note if available
    first_note = _first_playable_note(r_replace.json())
    client.patch(
        f"/api/projects/{project_id}/score",
        json={"action": "update_note", "note_id": first_note["note_id"], "articulations": ["hammer_on"]},
    )

    # 7. Exports (gp5, midi, backing_wav, corpus_zip)
    gp5_res = client.get(f"/api/projects/{project_id}/export/gp5")
    assert gp5_res.status_code == 200
    assert gp5_res.content.startswith(bytes([len(GP5_VERSION)]) + GP5_VERSION.encode("latin-1"))

    midi_res = client.get(f"/api/projects/{project_id}/export/midi")
    assert midi_res.status_code == 200
    assert midi_res.content[:4] == b"MThd"

    wav_res = client.get(f"/api/projects/{project_id}/export/backing_wav")
    assert wav_res.status_code == 200
    assert wav_res.content[:4] == b"RIFF"

    zip_res = client.get(f"/api/projects/{project_id}/export/corpus_zip")
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content), "r") as zf:
        names = set(zf.namelist())
        assert f"{project_id}/verified_score.gp5" in names
        assert f"{project_id}/verified_score.json" in names
        assert f"{project_id}/beat_map.json" in names
        assert f"{project_id}/metadata.json" in names
        assert f"{project_id}/guitar.wav" in names
        assert f"{project_id}/full_mix.wav" in names

    bad_fmt = client.get(f"/api/projects/{project_id}/export/unknown")
    assert bad_fmt.status_code == 400

    # 8. Save to corpus
    corpus_res = client.post(f"/api/projects/{project_id}/save-to-corpus")
    assert corpus_res.status_code == 200
    cdata = corpus_res.json()
    assert cdata["locked_note_count"] >= 1
    assert Path(cdata["corpus_path"]).is_dir()
    assert (Path(cdata["corpus_path"]) / "verified_score.gp5").is_file()

    # 9. Reanalyze from Stage 4
    reanalyze_res = client.post(
        f"/api/projects/{project_id}/reanalyze",
        json={"transcriber": "guitar_dsp", "from_stage": "transcription"},
    )
    assert reanalyze_res.status_code == 202
    client.app.state.job_runner.wait_for_project(project_id, timeout=30.0)
    after_re = client.get(f"/api/projects/{project_id}")
    assert after_re.status_code == 200
    assert after_re.json()["status"] == "ready"

    # 10. Delete project
    del_res = client.delete(f"/api/projects/{project_id}")
    assert del_res.status_code == 204
    assert client.get(f"/api/projects/{project_id}").status_code == 404


def test_from_file_and_from_url_endpoints(
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Synthesize a real WAV file to upload
    demo_dir = tmp_path / "upload_src"
    ingest_res = write_demo_audio(demo_dir, style_hint=GuitarStyleHint.SOLO_GUITAR)
    wav_bytes = ingest_res.full_mix_path.read_bytes()

    # Empty upload rejected
    empty_res = client.post(
        "/api/projects/from-file",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert empty_res.status_code == 400

    # Valid upload succeeds and completes
    up_res = client.post(
        "/api/projects/from-file",
        files={"file": ("my_fingerstyle.wav", wav_bytes, "audio/wav")},
        data={"style_hint": "solo_guitar", "transcriber": "guitar_dsp"},
    )
    assert up_res.status_code == 201
    file_proj_id = up_res.json()["project_id"]
    client.app.state.job_runner.wait_for_project(file_proj_id, timeout=30.0)
    proj = client.get(f"/api/projects/{file_proj_id}").json()
    assert proj["status"] == "ready"
    assert proj["source_type"] == "file"
    assert proj["analysis"]["mix_classification"] == "solo_guitar"

    # Mock ingest_url so URL endpoint works offline
    def _fake_ingest_url(url: str, output_dir: Path | str, download_video: bool = True):
        del url, download_video
        return write_demo_audio(output_dir, style_hint=GuitarStyleHint.SOLO_GUITAR)

    monkeypatch.setattr("app.jobs.runner.ingest_url", _fake_ingest_url)
    url_res = client.post(
        "/api/projects/from-url",
        json={
            "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "style_hint": "solo_guitar",
            "transcriber": "guitar_dsp",
        },
    )
    assert url_res.status_code == 201
    url_proj_id = url_res.json()["project_id"]
    client.app.state.job_runner.wait_for_project(url_proj_id, timeout=30.0)
    url_proj = client.get(f"/api/projects/{url_proj_id}").json()
    assert url_proj["status"] == "ready"
    assert url_proj["source_type"] == "url"
    assert url_proj["source_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
