from types import SimpleNamespace

from fastapi.testclient import TestClient

from voxa_vision import mcp_tools
from voxa_vision.api import app
from voxa_vision.storage import initialize_database


def test_mcp_submit_and_status_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "voxa.sqlite3"))
    initialize_database()
    monkeypatch.setattr(
        mcp_tools,
        "assess_video_url",
        lambda url: SimpleNamespace(
            platform="direct_media",
            normalized_url=url,
            access_mode="direct_https",
            explanation="direct media",
        ),
    )

    submitted = mcp_tools.voxa_submit_video("https://media.example/video.mp4", "ru")

    assert submitted["status"] == "queued"
    assert submitted["language"] == "ru"
    assert submitted["media_accessible"] is False
    status = mcp_tools.voxa_get_job_status(submitted["job_id"])
    assert status["status"] == "queued"
    assert status["stage"] == "queued"
    assert status["language"] == "ru"


def test_mcp_submit_rejects_unsupported_language():
    result = mcp_tools.voxa_submit_video("https://media.example/video.mp4", "auto")
    assert result["error"] == "unsupported_language"
    assert "auto" in result["supported_languages"]
    assert "ja" in result["supported_languages"]


def test_mcp_status_reports_unavailable_platform_honestly(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "voxa.sqlite3"))
    initialize_database()
    monkeypatch.setattr(
        mcp_tools,
        "assess_video_url",
        lambda url: SimpleNamespace(
            platform="youtube",
            normalized_url=url,
            access_mode="assessment_only",
            explanation="Platform-page acquisition is not available.",
        ),
    )
    submitted = mcp_tools.voxa_submit_video("https://youtube.com/watch?v=abc", "en")
    assert submitted["status"] == "awaiting_media_access"
    assert submitted["media_accessible"] is False
    assert "direct HTTPS media URL" in submitted["next_step"]


def test_mcp_evidence_requires_completed_job(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "voxa.sqlite3"))
    initialize_database()
    monkeypatch.setattr(mcp_tools, "get_job", lambda job_id: {
        "job_id": job_id, "status": "processing", "metadata": {}
    })
    result = mcp_tools.voxa_get_evidence("job-123")
    assert result["error"] == "evidence_not_ready"
    assert result["status"] == "processing"


def test_mcp_endpoint_requires_dedicated_bearer_key(monkeypatch):
    monkeypatch.delenv("VOXA_MCP_API_KEY", raising=False)
    with TestClient(app) as client:
        missing_configuration = client.post("/mcp", json={})
        assert missing_configuration.status_code == 503

    monkeypatch.setenv("VOXA_MCP_API_KEY", "expected-secret")
    with TestClient(app) as client:
        missing_token = client.post("/mcp", json={})
        wrong_token = client.post(
            "/mcp", json={}, headers={"Authorization": "Bearer wrong-secret"}
        )
        accepted_auth_layer = client.post(
            "/mcp", json={}, headers={"Authorization": "Bearer expected-secret"}
        )
    assert missing_token.status_code == 401
    assert wrong_token.status_code == 401
    assert accepted_auth_layer.status_code != 401
    assert accepted_auth_layer.status_code != 503
