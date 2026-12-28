from fastapi.testclient import TestClient

from voxa_vision import api
from voxa_vision.storage import initialize_database, insert_job


def _job(job_id, status, result=None):
    return {
        "job_id": job_id,
        "status": status,
        "platform": "upload",
        "source_url": f"uploaded://{job_id}.mp4",
        "access_mode": "user_provided_file",
        "media_accessible": True,
        "explanation": "test media",
        "created_at": "2026-12-29T00:00:00+00:00",
        "metadata": {
            "language": "en",
            **({"result": result} if result is not None else {}),
        },
    }


def test_research_session_groups_clips_without_cross_video_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "sessions.sqlite3"))
    initialize_database()
    insert_job(_job("clip-a", "completed", {
        "status": "completed",
        "language": "en",
        "transcript": {"text": "A person enters.", "segments": []},
        "visual_analysis_status": "not_started",
        "recurring_entity_links": [{
            "entity_type": "diarization_speaker_label",
            "entity_key": "speaker_0",
            "identity_status": "recording_local_label_only",
        }],
    }))
    insert_job(_job("clip-b", "processing"))

    with TestClient(api.app) as client:
        created = client.post("/v1/sessions", json={"title": "Two interview clips"})
        assert created.status_code == 200, created.text
        session_id = created.json()["session_id"]

        assert client.post(
            f"/v1/sessions/{session_id}/jobs/clip-a"
        ).status_code == 200
        assert client.post(
            f"/v1/sessions/{session_id}/jobs/clip-b"
        ).status_code == 200

        response = client.get(f"/v1/sessions/{session_id}/evidence")
        assert response.status_code == 200, response.text
        payload = response.json()

    assert payload["clip_count"] == 1
    assert payload["clips"][0]["job_id"] == "clip-a"
    assert payload["pending_jobs"] == [{"job_id": "clip-b", "status": "processing"}]
    assert payload["clips"][0]["evidence"]["recurring_entity_links"][0]["entity_key"] == "speaker_0"
    assert "must never be treated as matching identities across clips" in payload["cross_video_identity_policy"]


def test_session_rejects_missing_session_or_job(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "missing.sqlite3"))
    with TestClient(api.app) as client:
        response = client.post("/v1/sessions/no-session/jobs/no-job")
    assert response.status_code == 404


def test_session_title_validation():
    with TestClient(api.app) as client:
        response = client.post("/v1/sessions", json={"title": ""})
    assert response.status_code == 422


def test_session_job_links_cascade_when_session_is_deleted(tmp_path, monkeypatch):
    from voxa_vision.storage import (
        attach_job_to_session,
        connect,
        create_research_session,
    )

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "cascade.sqlite3"))
    initialize_database()
    insert_job(_job("clip-delete", "queued"))
    create_research_session("session-delete", "Temporary", "2026-12-29T00:00:00+00:00")
    assert attach_job_to_session(
        "session-delete", "clip-delete", "2026-12-29T00:00:01+00:00"
    )
    with connect() as connection:
        connection.execute(
            "DELETE FROM research_sessions WHERE session_id = ?", ("session-delete",)
        )
        remaining = connection.execute(
            "SELECT COUNT(*) FROM session_jobs WHERE session_id = ?", ("session-delete",)
        ).fetchone()[0]
    assert remaining == 0
