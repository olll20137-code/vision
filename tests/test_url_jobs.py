from fastapi.testclient import TestClient

from voxa_vision import api


def test_commons_url_is_queued_for_acquisition(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setattr(api, "RESULT_ROOT", tmp_path / "results")

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/jobs",
            json={"url": "https://commons.wikimedia.org/wiki/File:Example.webm"},
        )

    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "queued"
    assert job["platform"] == "wikimedia_commons"
    assert job["media_accessible"] is False
    assert job["metadata"]["media_acquisition"] == "wikimedia_commons_api"
    assert job["metadata"]["language"] == "auto"


def test_other_platform_url_is_assessment_only(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/jobs",
            json={"url": "https://www.youtube.com/watch?v=example"},
        )

    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "awaiting_media_access"
    assert job["platform"] == "youtube"
    assert job["access_mode"] == "platform_api_or_authorized_media"
    assert job["media_accessible"] is False


def test_direct_media_url_is_queued_for_guarded_acquisition(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setattr(api, "RESULT_ROOT", tmp_path / "results")

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/jobs",
            json={"url": "https://cdn.example.net/video/clip.mp4?token=abc", "language": "ru"},
        )

    assert response.status_code == 202
    job = response.json()
    assert job["status"] == "queued"
    assert job["platform"] == "direct_media"
    assert job["media_accessible"] is False
    assert job["metadata"]["media_acquisition"] == "direct_https_url"
    assert job["metadata"]["language"] == "ru"
