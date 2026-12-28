from voxa_vision import api


def test_upload_runs_processing_and_persists_result(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setattr(api, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(api, "RESULT_ROOT", tmp_path / "results")

    def fake_analysis(media_path, output_dir, *, language):
        assert media_path.endswith(".mp4")
        assert language == "ru"
        return {
            "status": "completed",
            "language": language,
            "transcript": {"text": "Привет", "segments": []},
            "frames": [],
            "visual_analysis_status": "not_started",
        }

    monkeypatch.setattr(api, "analyze_local_media", fake_analysis)

    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/uploads",
            data={"language": "ru"},
            files={"file": ("sample.mp4", b"fake media bytes", "video/mp4")},
        )
        assert response.status_code == 202
        job_id = response.json()["job_id"]

        fetched = client.get(f"/v1/jobs/{job_id}")
        assert fetched.status_code == 200
        payload = fetched.json()
        assert payload["status"] == "completed"
        assert payload["metadata"]["stage"] == "completed"
        assert payload["metadata"]["result"]["transcript"]["text"] == "Привет"


def test_upload_rejects_unsupported_language(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/uploads",
            data={"language": "fr"},
            files={"file": ("sample.mp4", b"data", "video/mp4")},
        )
    assert response.status_code == 422
