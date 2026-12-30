from fastapi.testclient import TestClient

from voxa_vision import api, worker


def test_worker_processes_commons_job_end_to_end_with_mocked_media(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setenv("VOXA_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(api, "RESULT_ROOT", tmp_path / "results")

    def fake_download(url, destination, *, max_bytes, timeout=30.0):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"fake media")
        return destination, len(b"fake media")

    def fake_analyze(media_path, output_dir, *, language, progress_callback=None):
        assert media_path.exists()
        assert media_path.read_bytes() == b"fake media"
        assert language == "ru"
        return {
            "status": "completed",
            "language": language,
            "transcript": {"text": "Hello from Voxa", "segments": [{"start": 0, "end": 1, "text": "Hello from Voxa"}]},
            "frames": [{"timestamp_seconds": 0, "path": "frame_000.jpg"}],
            "visual_analysis_status": "not_started",
        }

    monkeypatch.setattr(worker, "download_commons_media", fake_download)
    monkeypatch.setattr(worker, "analyze_local_media", fake_analyze)

    with TestClient(api.app) as client:
        submitted = client.post(
            "/v1/jobs",
            json={"url": "https://commons.wikimedia.org/wiki/File:Example.webm", "language": "ru"},
        )
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]

        assert worker.run_worker_once() is True
        completed = client.get(f"/v1/jobs/{job_id}")
        assert completed.status_code == 200, completed.text
        payload = completed.json()
        assert payload["status"] == "completed"
        assert payload["metadata"]["result"]["transcript"]["text"] == "Hello from Voxa"
        assert payload["metadata"]["result"]["frames"]

        handoff = client.get(f"/v1/jobs/{job_id}/evidence")
        assert handoff.status_code == 200, handoff.text
        evidence = handoff.json()
        assert evidence["package_type"] == "voxa_vision_evidence_handoff"
        assert evidence["evidence"]["transcript"]["text"] == "Hello from Voxa"
        assert evidence["evidence"]["visual_analysis_status"] == "not_started"
        assert any("not visually inspected" in item for item in evidence["limitations"])

    assert not list((tmp_path / "uploads").glob("*"))

def test_worker_processes_direct_media_job_end_to_end_with_mocked_download(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setenv("VOXA_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(api, "RESULT_ROOT", tmp_path / "results")

    def fake_download(url, destination, *, max_bytes, timeout=30.0):
        assert url == "https://cdn.example.net/clip.mp4"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"direct media bytes")
        return destination, len(b"direct media bytes")

    def fake_analyze(media_path, output_dir, *, language, progress_callback=None):
        assert media_path.read_bytes() == b"direct media bytes"
        assert language == "th"
        return {"status": "completed", "language": language, "transcript": {"text": "สวัสดี", "segments": []}}

    monkeypatch.setattr(worker, "download_direct_media", fake_download)
    monkeypatch.setattr(worker, "analyze_local_media", fake_analyze)

    with TestClient(api.app) as client:
        submitted = client.post(
            "/v1/jobs",
            json={"url": "https://cdn.example.net/clip.mp4", "language": "th"},
        )
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]
        assert worker.run_worker_once() is True
        completed = client.get(f"/v1/jobs/{job_id}")
        assert completed.status_code == 200
        assert completed.json()["status"] == "completed"
        assert completed.json()["metadata"]["result"]["transcript"]["text"] == "สวัสดี"

    assert not list((tmp_path / "uploads").glob("*"))



def test_worker_marks_direct_media_download_failure_and_cleans_partial_file(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setenv("VOXA_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(api, "RESULT_ROOT", tmp_path / "results")

    def failed_download(url, destination, *, max_bytes, timeout=30.0):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"partial")
        raise TimeoutError("remote server timed out")

    monkeypatch.setattr(worker, "download_direct_media", failed_download)

    with TestClient(api.app) as client:
        submitted = client.post(
            "/v1/jobs",
            json={"url": "https://cdn.example.net/clip.mp4", "language": "en"},
        )
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]

        assert worker.run_worker_once() is True
        failed = client.get(f"/v1/jobs/{job_id}")
        assert failed.status_code == 200
        payload = failed.json()
        assert payload["status"] == "failed"
        assert payload["metadata"]["stage"] == "failed"
        assert "timed out" in payload["metadata"]["error"]

    assert not list((tmp_path / "uploads").glob("*"))


def test_worker_marks_unreadable_media_as_failed_and_cleans_download(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setenv("VOXA_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(api, "RESULT_ROOT", tmp_path / "results")

    def fake_download(url, destination, *, max_bytes, timeout=30.0):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"not a valid video")
        return destination, len(b"not a valid video")

    def failed_analysis(media_path, output_dir, *, language, progress_callback=None):
        assert media_path.exists()
        raise RuntimeError("ffprobe could not read media container")

    monkeypatch.setattr(worker, "download_direct_media", fake_download)
    monkeypatch.setattr(worker, "analyze_local_media", failed_analysis)

    with TestClient(api.app) as client:
        submitted = client.post(
            "/v1/jobs",
            json={"url": "https://cdn.example.net/broken.mp4", "language": "ru"},
        )
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]

        assert worker.run_worker_once() is True
        failed = client.get(f"/v1/jobs/{job_id}")
        assert failed.status_code == 200
        payload = failed.json()
        assert payload["status"] == "failed"
        assert payload["metadata"]["stage"] == "failed"
        assert "ffprobe could not read" in payload["metadata"]["error"]

    assert not list((tmp_path / "uploads").glob("*"))

def test_worker_marks_required_d1_sync_failure_as_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setenv("VOXA_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(api, "RESULT_ROOT", tmp_path / "results")

    def fake_download(url, destination, *, max_bytes, timeout=30.0):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"direct media bytes")
        return destination, len(b"direct media bytes")

    def fake_analyze(media_path, output_dir, *, language, progress_callback=None):
        return {"status": "completed", "language": language, "transcript": {"text": "hello", "segments": []}}

    monkeypatch.setattr(worker, "download_direct_media", fake_download)
    monkeypatch.setattr(worker, "analyze_local_media", fake_analyze)
    monkeypatch.setattr(worker, "_sync_result_to_cloudflare", lambda *args, **kwargs: {
        "status": "failed", "error": "D1 returned HTTP 503"
    })

    with TestClient(api.app) as client:
        submitted = client.post(
            "/v1/jobs",
            json={"url": "https://cdn.example.net/clip.mp4", "language": "en"},
        )
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]

        assert worker.run_worker_once() is True
        failed = client.get(f"/v1/jobs/{job_id}")
        assert failed.status_code == 200
        payload = failed.json()
        assert payload["status"] == "failed"
        assert "Cloudflare D1 sync failed" in payload["metadata"]["error"]
        assert payload["metadata"]["cloudflare_d1"] == {
            "status": "failed", "error": "D1 returned HTTP 503"
        }

    assert not list((tmp_path / "uploads").glob("*"))



def test_stale_worker_lease_is_recovered_without_touching_active_jobs(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from voxa_vision.storage import claim_next_job, get_job, recover_interrupted_jobs, update_job

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/jobs",
            json={"url": "https://cdn.example.net/lease.mp4", "language": "en"},
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]

        claimed = claim_next_job()
        assert claimed is not None
        assert claimed["job_id"] == job_id
        metadata = claimed["metadata"]
        metadata["heartbeat_at"] = (
            datetime.now(timezone.utc) - timedelta(minutes=10)
        ).isoformat()
        update_job(job_id, status="processing", metadata=metadata)

        assert recover_interrupted_jobs(stale_after_seconds=180) == 1
        recovered = get_job(job_id)
        assert recovered is not None
        assert recovered["status"] == "queued"
        assert recovered["metadata"]["recovery_reason"] == "worker_heartbeat_expired"


def test_active_worker_heartbeat_prevents_job_recovery(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from voxa_vision.storage import claim_next_job, heartbeat_job, recover_interrupted_jobs

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/jobs",
            json={"url": "https://cdn.example.net/active.mp4", "language": "en"},
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]

        claimed = claim_next_job()
        assert claimed is not None
        worker_id = claimed["metadata"]["worker_id"]
        assert heartbeat_job(job_id, worker_id, datetime.now(timezone.utc).isoformat())
        assert recover_interrupted_jobs(stale_after_seconds=180) == 0


def test_stage_update_preserves_latest_worker_heartbeat(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from voxa_vision.storage import claim_next_job, get_job, heartbeat_job, update_job

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "jobs.sqlite3"))

    with TestClient(api.app) as client:
        response = client.post(
            "/v1/jobs",
            json={"url": "https://cdn.example.net/heartbeat.mp4", "language": "en"},
        )
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]

        claimed = claim_next_job()
        assert claimed is not None
        worker_id = claimed["metadata"]["worker_id"]
        fresh_heartbeat = datetime.now(timezone.utc).isoformat()
        assert heartbeat_job(job_id, worker_id, fresh_heartbeat)

        stale_metadata = dict(claimed["metadata"])
        stale_metadata["stage"] = "analysis_started"
        stale_metadata["heartbeat_at"] = (
            datetime.now(timezone.utc) - timedelta(minutes=10)
        ).isoformat()
        update_job(job_id, status="processing", metadata=stale_metadata)

        current = get_job(job_id)
        assert current is not None
        assert current["metadata"]["heartbeat_at"] == fresh_heartbeat
        assert current["metadata"]["worker_id"] == worker_id
