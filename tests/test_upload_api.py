from voxa_vision import api
from voxa_vision import worker


def test_upload_is_queued_then_worker_processes_it(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setattr(api, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(api, "RESULT_ROOT", tmp_path / "results")

    def fake_analysis(media_path, output_dir, *, language, progress_callback=None):
        assert str(media_path).endswith(".mp4")
        assert language == "ru"
        return {
            "status": "completed",
            "language": language,
            "transcript": {"text": "Привет", "segments": []},
            "frames": [
                {
                    "timestamp_seconds": 10.0,
                    "path": str(output_dir / "frames" / "sample_000001.jpg"),
                }
            ],
            "visual_analysis_status": "not_started",
        }

    monkeypatch.setattr(worker, "analyze_local_media", fake_analysis)

    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/uploads",
            data={"language": "ru"},
            files={"file": ("sample.mp4", b"fake media bytes", "video/mp4")},
        )
        assert response.status_code == 202
        payload = response.json()
        assert payload["status"] == "queued"
        assert "media_path" not in payload["metadata"]
        job_id = payload["job_id"]

        assert worker.run_worker_once() is True
        fetched = client.get(f"/v1/jobs/{job_id}")
        assert fetched.status_code == 200
        result = fetched.json()
        assert result["status"] == "completed"
        assert result["metadata"]["result"]["transcript"]["text"] == "Привет"
        assert result["metadata"]["result"]["frames"][0]["path"] == "sample_000001.jpg"
        assert str(tmp_path) not in str(result)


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
