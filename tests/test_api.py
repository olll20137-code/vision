from fastapi.testclient import TestClient

from voxa_vision.api import app, _sanitize_result


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "voxa-vision"


def test_create_and_read_job(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "test.sqlite3"))
    with TestClient(app) as client:
        created = client.post(
            "/v1/jobs",
            json={"url": "https://www.youtube.com/watch?v=abc123"},
        )
        assert created.status_code == 202
        payload = created.json()
        assert payload["platform"] == "youtube"
        assert payload["status"] == "awaiting_media_access"
        assert payload["media_accessible"] is False

        fetched = client.get(f"/v1/jobs/{payload['job_id']}")
        assert fetched.status_code == 200
        assert fetched.json()["job_id"] == payload["job_id"]


def test_rejects_unknown_platform() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/v1/jobs", json={"url": "https://example.com/video"}
        )
    assert response.status_code == 422


def test_public_result_sanitizes_all_nested_frame_paths():
    private_path = "/srv/voxa/jobs/abc/frame_00001.jpg"
    public = _sanitize_result({
        "frames": [{"path": private_path}],
        "visual_analysis": {
            "frame_results": [{"image_path": private_path}],
        },
        "subtitle_tracks": [{"path": "/srv/voxa/jobs/abc/captions.srt"}],
    })
    assert public["frames"][0]["path"] == "frame_00001.jpg"
    assert public["visual_analysis"]["frame_results"][0]["image_path"] == "frame_00001.jpg"
    assert public["subtitle_tracks"][0]["path"] == "captions.srt"
    assert "/srv/voxa" not in str(public)


def test_download_evidence_returns_utf8_json_attachment(monkeypatch):
    from voxa_vision import api

    monkeypatch.setattr(api, "get_job", lambda job_id: {
        "job_id": job_id,
        "status": "completed",
        "source_url": "uploaded://sample.mp4",
        "platform": "upload",
        "metadata": {
            "language": "ru",
            "result": {
                "status": "completed",
                "language": "ru",
                "transcript": {"text": "Привет", "segments": []},
                "visual_analysis_status": "not_started",
            },
        },
    })

    with TestClient(app) as client:
        response = client.get("/v1/jobs/job-123/evidence/download")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["content-disposition"] == (
        'attachment; filename="voxa-evidence-job-123.json"'
    )
    assert response.json()["evidence"]["transcript"]["text"] == "Привет"
    assert "not visually inspected" in response.text


def test_browser_interface_is_served():
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Voxa Vision" in response.text
    assert "Upload and analyze" in response.text
    assert 'value="ru"' in response.text
    assert "/v1/jobs/" in response.text
    assert "Retrying automatically" in response.text
    assert "awaiting_media_access" in response.text
    assert "metadata?.stage" in response.text
    assert 'id="research-session"' in response.text
    assert 'id="create-session"' in response.text
    assert 'id="saved-sessions"' in response.text
    assert 'id="load-session"' in response.text
    assert 'id="refresh-sessions"' in response.text
    assert '"/v1/sessions"' in response.text
    assert 'id="attach-job"' in response.text
    assert 'id="refresh-session"' in response.text
    assert "/v1/sessions/" in response.text
    assert "activeSessionId" in response.text
    assert 'id="session-download"' in response.text
    assert 'id="session-clips"' in response.text
    assert "Remove from session" in response.text
    assert "Compare transcripts across clips" in response.text
    assert "/evidence/download" in response.text
    assert "textContent=JSON.stringify(data,null,2)" in response.text


def test_download_session_evidence_returns_utf8_json(monkeypatch):
    from voxa_vision import api

    monkeypatch.setattr(api, "read_session_evidence", lambda session_id: {
        "package_type": "voxa_vision_research_session",
        "session": {"session_id": session_id, "title": "Исследование"},
        "clip_count": 1,
        "pending_jobs": [],
        "clips": [],
    })
    with TestClient(app) as client:
        response = client.get("/v1/sessions/session-123/evidence/download")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["content-disposition"] == (
        'attachment; filename="voxa-session-session-123.json"'
    )
    assert response.json()["session"]["title"] == "Исследование"


def test_list_research_sessions_endpoint(tmp_path, monkeypatch):
    from voxa_vision.storage import create_research_session, initialize_database

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "list-sessions.sqlite3"))
    initialize_database()
    create_research_session("session-a", "Первая сессия", "2026-12-28T00:00:00+00:00")
    create_research_session("session-b", "Second session", "2026-12-29T00:00:00+00:00")
    with TestClient(app) as client:
        response = client.get("/v1/sessions")
    assert response.status_code == 200
    assert [item["session_id"] for item in response.json()["sessions"]] == [
        "session-b", "session-a"
    ]
    assert response.json()["sessions"][0]["job_count"] == 0
