from fastapi.testclient import TestClient

from voxa_vision import api
from voxa_vision.storage import initialize_database, insert_job, list_research_sessions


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


def test_session_listing_counts_completed_and_pending_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "session-list-counts.sqlite3"))
    initialize_database()
    insert_job(_job("list-complete", "completed"))
    insert_job(_job("list-pending", "processing"))
    from voxa_vision.storage import create_research_session
    create_research_session("session-counted", "Counted session", "2026-12-29T00:00:00+00:00")
    sessions = list_research_sessions()
    assert len(sessions) == 1
    session_id = sessions[0]["session_id"]
    from voxa_vision.storage import attach_job_to_session
    assert attach_job_to_session(session_id, "list-complete", "2026-12-29T00:00:01+00:00")
    assert attach_job_to_session(session_id, "list-pending", "2026-12-29T00:00:02+00:00")
    sessions = list_research_sessions()
    assert sessions[0]["job_count"] == 2
    assert sessions[0]["completed_count"] == 1
    assert sessions[0]["pending_count"] == 1


def test_detach_job_from_session_preserves_original_job_and_allows_reattach(tmp_path, monkeypatch):
    from voxa_vision.storage import (
        attach_job_to_session,
        create_research_session,
        detach_job_from_session,
        get_job,
        get_research_session,
    )

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "detach.sqlite3"))
    initialize_database()
    insert_job(_job("clip-preserved", "queued"))
    create_research_session("session-detach", "Detach test", "2026-12-29T00:00:00+00:00")
    assert attach_job_to_session("session-detach", "clip-preserved", "2026-12-29T00:00:01+00:00")
    assert detach_job_from_session("session-detach", "clip-preserved")
    assert not detach_job_from_session("session-detach", "clip-preserved")
    assert get_research_session("session-detach")["jobs"] == []
    assert get_job("clip-preserved")["status"] == "queued"
    assert attach_job_to_session("session-detach", "clip-preserved", "2026-12-29T00:00:02+00:00")
    assert [job["job_id"] for job in get_research_session("session-detach")["jobs"]] == ["clip-preserved"]


def test_detach_session_job_api(tmp_path, monkeypatch):
    from voxa_vision.storage import attach_job_to_session, create_research_session

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "detach-api.sqlite3"))
    initialize_database()
    insert_job(_job("clip-api", "queued"))
    create_research_session("session-api", "API detach", "2026-12-29T00:00:00+00:00")
    assert attach_job_to_session("session-api", "clip-api", "2026-12-29T00:00:01+00:00")
    with TestClient(api.app) as client:
        response = client.delete("/v1/sessions/session-api/jobs/clip-api")
        missing = client.delete("/v1/sessions/session-api/jobs/clip-api")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "detached"
    assert missing.status_code == 404
    from voxa_vision.storage import get_job
    assert get_job("clip-api")["status"] == "queued"

 
def test_session_clip_evidence_is_scoped_to_attached_completed_job(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "clip-evidence.sqlite3"))
    initialize_database()
    result = {
        "status": "completed",
        "language": "en",
        "transcript": {"text": "Hello there.", "segments": []},
        "visual_analysis_status": "not_started",
    }
    insert_job(_job("clip-visible", "completed", result))
    insert_job(_job("clip-unattached", "completed", result))
    from voxa_vision.storage import create_research_session, attach_job_to_session
    create_research_session("session-evidence", "Evidence", "2026-12-29T00:00:00+00:00")
    assert attach_job_to_session("session-evidence", "clip-visible", "2026-12-29T00:00:01+00:00")

    with TestClient(api.app) as client:
        response = client.get("/v1/sessions/session-evidence/jobs/clip-visible/evidence")
        unattached = client.get("/v1/sessions/session-evidence/jobs/clip-unattached/evidence")
        missing_session = client.get("/v1/sessions/missing/jobs/clip-visible/evidence")

    assert response.status_code == 200, response.text
    assert response.json()["clip"]["job_id"] == "clip-visible"
    assert response.json()["clip"]["evidence"]["transcript"]["text"] == "Hello there."
    assert unattached.status_code == 404
    assert missing_session.status_code == 404


def test_rename_research_session_updates_title_and_preserves_jobs(tmp_path, monkeypatch):
    from voxa_vision.storage import create_research_session, attach_job_to_session, get_research_session
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "rename-session.sqlite3"))
    initialize_database()
    insert_job(_job("rename-clip", "queued"))
    create_research_session("rename-session", "Old title", "2026-12-29T00:00:00+00:00")
    assert attach_job_to_session("rename-session", "rename-clip", "2026-12-29T00:00:01+00:00")
    with TestClient(api.app) as client:
        renamed = client.patch("/v1/sessions/rename-session", json={"title": "New title"})
        missing = client.patch("/v1/sessions/missing", json={"title": "New title"})
        invalid = client.patch("/v1/sessions/rename-session", json={"title": " "})
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["title"] == "New title"
    assert missing.status_code == 404
    assert invalid.status_code == 422
    session = get_research_session("rename-session")
    assert session["title"] == "New title"
    assert [job["job_id"] for job in session["jobs"]] == ["rename-clip"]

def test_session_comparison_indexes_transcripts_across_clips_without_merging_timestamps(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "session-comparison.sqlite3"))
    initialize_database()
    result_a = {
        "status": "completed", "language": "en",
        "transcript": {"text": "Hello world", "language": "en", "segments": [
            {"start_seconds": 1.0, "end_seconds": 2.0, "text": "Hello, world!"},
        ]},
        "visual_analysis_status": "completed",
        "visual_analysis": {"status": "completed", "frame_results": [
            {"timestamp_seconds": 3.0, "status": "completed", "caption": "A person standing near a large window in a bright room",
             "objects": [{"label": "Person", "bbox_xyxy": [1, 2, 30, 60]}]},
        ]},
    }
    result_b = {
        "status": "completed", "language": "en",
        "transcript": {"text": "hello world", "language": "en", "segments": [
            {"start_seconds": 21.0, "end_seconds": 22.0, "text": " hello   WORLD "},
        ]},
        "visual_analysis_status": "completed",
        "visual_analysis": {"status": "completed", "frame_results": [
            {"timestamp_seconds": 23.0, "status": "completed", "caption": "A person standing near a large window inside a bright room",
             "objects": [{"label": " person ", "bbox_xyxy": [10, 12, 50, 90]}]},
        ]},
    }
    insert_job(_job("compare-a", "completed", result_a))
    insert_job(_job("compare-b", "completed", result_b))
    insert_job(_job("compare-pending", "processing"))
    from voxa_vision.storage import create_research_session, attach_job_to_session
    create_research_session("compare-session", "Comparison", "2026-12-29T00:00:00+00:00")
    for index, job_id in enumerate(("compare-a", "compare-b", "compare-pending")):
        assert attach_job_to_session(
            "compare-session", job_id, f"2026-12-29T00:00:0{index + 1}+00:00"
        )

    with TestClient(api.app) as client:
        response = client.get("/v1/sessions/compare-session/comparison")
        missing = client.get("/v1/sessions/missing/comparison")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["clip_count"] == 2
    assert payload["pending_jobs"] == [{"job_id": "compare-pending", "status": "processing"}]
    match = payload["repeated_exact_phrases"][0]
    assert match["normalized_text"] == "hello world"
    assert [item["start_seconds"] for item in match["occurrences"]] == [1.0, 21.0]
    assert all(item["timestamp_scope"] == "source_clip_local" for item in payload["transcript_index"])
    assert payload["visual_candidate_count"] == 1
    visual_match = payload["visual_observation_candidates"][0]
    assert visual_match["normalized_label"] == "person"
    assert [item["job_id"] for item in visual_match["observations"]] == ["compare-a", "compare-b"]
    assert [item["timestamp_seconds"] for item in visual_match["observations"]] == [3.0, 23.0]
    assert visual_match["identity_status"] == "category_match_only"
    assert payload["scene_caption_candidate_count"] == 1
    scene_match = payload["scene_caption_candidates"][0]
    assert [item["job_id"] for item in scene_match["observations"]] == ["compare-a", "compare-b"]
    assert [item["timestamp_seconds"] for item in scene_match["observations"]] == [3.0, 23.0]
    assert missing.status_code == 404

