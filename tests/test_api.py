from fastapi.testclient import TestClient

from voxa_vision.api import app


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
