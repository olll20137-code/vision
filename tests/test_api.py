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
            json={"url": "https://www.youtube.com/watch?v=abc123", "language": "ru"},
        )
        assert created.status_code == 202
        payload = created.json()
        assert payload["platform"] == "youtube"
        assert payload["status"] == "awaiting_media_access"
        assert payload["media_accessible"] is False
        assert payload["metadata"]["language"] == "ru"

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


def test_read_job_context_returns_timestamp_bounded_evidence(monkeypatch):
    from voxa_vision import api

    timeline = [
        {"timestamp_seconds": 2.0, "end_seconds": 3.0, "modality": "audio",
         "evidence_type": "asr_segment", "content": {"text": "до"}, "source": {}},
        {"timestamp_seconds": 4.5, "end_seconds": 5.5, "modality": "text",
         "evidence_type": "embedded_subtitle", "content": {"text": "рядом"}, "source": {}},
        {"timestamp_seconds": 5.0, "end_seconds": 5.0, "modality": "video",
         "evidence_type": "frame_caption", "content": {"caption": "room"},
         "source": {"frame_index": 3, "image_path": "/private/frame.jpg"}},
        {"timestamp_seconds": 9.0, "end_seconds": 10.0, "modality": "audio",
         "evidence_type": "asr_segment", "content": {"text": "далеко"}, "source": {}},
    ]
    monkeypatch.setattr(api, "get_job", lambda job_id: {
        "job_id": job_id, "status": "completed",
        "metadata": {"result": {"evidence_timeline": timeline}},
    })

    with TestClient(app) as client:
        response = client.get("/v1/jobs/job-123/context?at_seconds=5&radius_seconds=1")

    assert response.status_code == 200
    payload = response.json()
    assert payload["range_seconds"] == {"start": 4.0, "end": 6.0}
    assert payload["evidence_count"] == 2
    assert payload["returned_count"] == 2
    assert payload["offset"] == 0
    assert payload["has_more"] is False
    assert [item["evidence_type"] for item in payload["evidence"]] == [
        "embedded_subtitle", "frame_caption"
    ]
    assert payload["source_frames"] == [
        {"frame_index": 3, "endpoint": "/v1/jobs/job-123/frames/3"}
    ]
    assert "/private/" not in response.text
    assert "timestamp overlap only" in payload["interpretation_limit"]




def test_read_job_context_paginates_evidence_without_losing_total_count(monkeypatch):
    from voxa_vision import api

    timeline = [
        {"timestamp_seconds": float(index), "end_seconds": float(index),
         "modality": "audio", "evidence_type": "fundamental_frequency",
         "content": {"f0_hz": 180 + index}, "source": {}}
        for index in range(6)
    ]
    monkeypatch.setattr(api, "get_job", lambda job_id: {
        "job_id": job_id, "status": "completed",
        "metadata": {"result": {"duration_seconds": 10, "evidence_timeline": timeline}},
    })
    with TestClient(app) as client:
        first = client.get(
            "/v1/jobs/job-123/context?at_seconds=3&radius_seconds=3&offset=0&limit=2"
        )
        second = client.get(
            "/v1/jobs/job-123/context?at_seconds=3&radius_seconds=3&offset=2&limit=2"
        )
    assert first.status_code == second.status_code == 200
    first_payload, second_payload = first.json(), second.json()
    assert first_payload["evidence_count"] == second_payload["evidence_count"] == 6
    assert first_payload["returned_count"] == second_payload["returned_count"] == 2
    assert first_payload["has_more"] is True
    assert second_payload["has_more"] is True
    assert [item["timestamp_seconds"] for item in first_payload["evidence"]] == [0.0, 1.0]
    assert [item["timestamp_seconds"] for item in second_payload["evidence"]] == [2.0, 3.0]


def test_read_job_moments_returns_compact_navigation_windows(monkeypatch):
    from voxa_vision import api

    windows = [{
        "window_id": "context_0001",
        "start_seconds": 10.0,
        "end_seconds": 20.0,
        "anchors": [
            {"timestamp_seconds": 15.0, "evidence_type": "candidate_scene_cut"}
        ],
        "timeline_indices": [0, 1, 2, 3],
        "truncated": False,
        "omitted_window_count": 0,
        "interpretation_limit": "Timestamp grouping only.",
    }]
    summaries = [{
        "summary_id": "context_0001",
        "visual_observations": {
            "frame_captions": [{"timeline_index": 0}],
            "object_detections": [{"timeline_index": 1}],
            "sampled_frame_changes": [],
            "candidate_scene_cuts": [{"timeline_index": 2}],
        },
        "audio_observations": {
            "transcript_segments": [{"timeline_index": 3}],
            "speaker_turns": [],
        },
        "subtitle_observations": [],
    }]
    monkeypatch.setattr(api, "get_job", lambda job_id: {
        "job_id": job_id, "status": "completed",
        "metadata": {"result": {
            "duration_seconds": 42.0,
            "evidence_context_windows": windows,
            "scene_evidence_summaries": summaries,
        }},
    })
    with TestClient(app) as client:
        response = client.get("/v1/jobs/job-123/moments")

    assert response.status_code == 200
    payload = response.json()
    assert payload["duration_seconds"] == 42.0
    assert payload["moment_count"] == 1
    moment = payload["moments"][0]
    assert moment["moment_id"] == "context_0001"
    assert moment["start_seconds"] == 10.0
    assert moment["end_seconds"] == 20.0
    assert moment["anchor_count"] == 1
    assert moment["evidence_count"] == 4
    assert moment["visual_caption_count"] == 1
    assert moment["object_detection_count"] == 1
    assert moment["scene_cut_count"] == 1
    assert moment["transcript_count"] == 1
    assert "not confirmed semantic scenes" in payload["interpretation_limit"]


def test_read_job_moments_requires_completed_analysis(monkeypatch):
    from voxa_vision import api

    monkeypatch.setattr(api, "get_job", lambda job_id: {
        "job_id": job_id, "status": "processing", "metadata": {}
    })
    with TestClient(app) as client:
        response = client.get("/v1/jobs/job-123/moments")
    assert response.status_code == 409


def test_read_job_context_rejects_timestamp_after_media_duration(monkeypatch):
    from voxa_vision import api

    monkeypatch.setattr(api, "get_job", lambda job_id: {
        "job_id": job_id, "status": "completed",
        "metadata": {"result": {
            "duration_seconds": 12.5,
            "evidence_timeline": [],
        }},
    })
    with TestClient(app) as client:
        response = client.get("/v1/jobs/job-123/context?at_seconds=12.51")

    assert response.status_code == 422
    assert "exceeds media duration" in response.json()["detail"]


def test_read_job_context_validates_radius_and_requires_completed_job(monkeypatch):
    from voxa_vision import api

    monkeypatch.setattr(api, "get_job", lambda job_id: {
        "job_id": job_id, "status": "processing", "metadata": {}
    })
    with TestClient(app) as client:
        pending = client.get("/v1/jobs/job-123/context?at_seconds=5")
        invalid_radius = client.get("/v1/jobs/job-123/context?at_seconds=5&radius_seconds=61")

    assert pending.status_code == 409
    assert invalid_radius.status_code == 422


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
    assert "Отправить видео на анализ" in response.text
    assert 'id="media-url"' in response.text
    assert "Choose either one media file or one video URL." in response.text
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
    assert 'id="session-frame-previews"' in response.text
    assert "renderComparisonFramePreviews" in response.text
    assert "/frames/" in response.text
    assert "Nearby audio and subtitle context" in response.text
    assert "temporal_context_truncated" in response.text
    assert "No nearby audio or subtitle evidence." in response.text
    assert 'id="moment-inspector"' in response.text
    assert 'id="inspect-moment"' in response.text
    assert 'id="find-moments"' in response.text
    assert 'id="moment-navigation"' in response.text
    assert '"/moments"' in response.text
    assert "Inspect this region" in response.text
    assert 'id="load-more-moment"' in response.text
    assert "Load more evidence" in response.text
    assert "No evidence records overlap this time window." in response.text
    assert "&limit=500" in response.text
    assert "Source frame " in response.text
    assert "data.interpretation_limit" in response.text
    assert "/context?at_seconds=" in response.text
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


def test_read_job_frame_serves_only_frame_inside_job_result_dir(tmp_path, monkeypatch):
    from voxa_vision import api
    result_dir = tmp_path / "job-result"
    result_dir.mkdir()
    frame_path = result_dir / "frame_00000.jpg"
    frame_path.write_bytes(b"fake-jpeg-frame")
    monkeypatch.setattr(api, "get_job", lambda job_id: {
        "job_id": job_id,
        "status": "completed",
        "metadata": {
            "result_dir": str(result_dir),
            "result": {
                "visual_analysis": {"frame_results": [
                    {"status": "completed", "image_path": str(frame_path)},
                ]},
            },
        },
    })
    with TestClient(app) as client:
        response = client.get("/v1/jobs/job-123/frames/0")
        missing = client.get("/v1/jobs/job-123/frames/1")
    assert response.status_code == 200
    assert response.content == b"fake-jpeg-frame"
    assert response.headers["content-type"].startswith("image/jpeg")
    assert missing.status_code == 404


def test_read_job_frame_rejects_paths_outside_result_dir(tmp_path, monkeypatch):
    from voxa_vision import api
    result_dir = tmp_path / "job-result"
    result_dir.mkdir()
    outside_path = tmp_path / "outside.jpg"
    outside_path.write_bytes(b"not-for-this-job")
    monkeypatch.setattr(api, "get_job", lambda job_id: {
        "job_id": job_id,
        "status": "completed",
        "metadata": {
            "result_dir": str(result_dir),
            "result": {
                "visual_analysis": {"frame_results": [
                    {"status": "completed", "image_path": str(outside_path)},
                ]},
            },
        },
    })
    with TestClient(app) as client:
        response = client.get("/v1/jobs/job-123/frames/0")
    assert response.status_code == 404

def test_research_session_mutation_endpoints(monkeypatch):
    from voxa_vision import api, storage

    calls = []
    monkeypatch.setattr(api, "create_research_session",
        lambda session_id, title, created_at: calls.append(("create", session_id, title)))
    monkeypatch.setattr(storage, "rename_research_session",
        lambda session_id, title: calls.append(("rename", session_id, title)) or True)
    monkeypatch.setattr(api, "attach_job_to_session",
        lambda session_id, job_id, attached_at: calls.append(("attach", session_id, job_id)) or True)
    monkeypatch.setattr(api, "detach_job_from_session",
        lambda session_id, job_id: calls.append(("detach", session_id, job_id)) or True)

    with TestClient(app) as client:
        created = client.post("/v1/sessions", json={"title": "  Cross-video study  "})
        session_id = created.json()["session_id"]
        renamed = client.patch(f"/v1/sessions/{session_id}", json={"title": "Updated study"})
        attached = client.post(f"/v1/sessions/{session_id}/jobs/job-a")
        detached = client.delete(f"/v1/sessions/{session_id}/jobs/job-a")

    assert created.status_code == 200
    assert created.json()["title"] == "Cross-video study"
    assert renamed.status_code == 200
    assert attached.status_code == 200
    assert detached.status_code == 200
    assert [item[0] for item in calls] == ["create", "rename", "attach", "detach"]


def test_session_evidence_keeps_clips_separate_and_lists_pending_jobs(monkeypatch):
    from voxa_vision import api

    monkeypatch.setattr(api, "get_research_session", lambda session_id: {
        "session_id": session_id,
        "title": "Two-clip study",
        "created_at": "2026-12-29T00:00:00+00:00",
        "jobs": [
            {"job_id": "clip-a", "status": "completed", "platform": "upload",
             "source_url": "uploaded://a"},
            {"job_id": "clip-b", "status": "processing", "platform": "upload",
             "source_url": "uploaded://b"},
        ],
    })
    monkeypatch.setattr(api, "build_evidence_package", lambda job: {
        "job": {"language": "en"},
        "evidence": {"transcript": [{"text": "hello", "timestamp_seconds": 1.0}]},
        "limitations": ["Recording-local timestamps."],
    })

    with TestClient(app) as client:
        response = client.get("/v1/sessions/session-a/evidence")

    assert response.status_code == 200
    payload = response.json()
    assert payload["clip_count"] == 1
    assert payload["clips"][0]["job_id"] == "clip-a"
    assert payload["clips"][0]["evidence"]["transcript"][0]["timestamp_seconds"] == 1.0
    assert payload["pending_jobs"] == [{"job_id": "clip-b", "status": "processing"}]
    assert "independent recording" in payload["cross_video_identity_policy"]


def test_session_comparison_combines_text_and_visual_candidates(monkeypatch):
    from voxa_vision import api, session_comparison, visual_session_comparison

    monkeypatch.setattr(api, "get_research_session", lambda session_id: {
        "session_id": session_id,
        "title": "Comparison",
        "created_at": "2026-12-29T00:00:00+00:00",
        "jobs": [
            {"job_id": "clip-a", "status": "completed", "platform": "upload",
             "source_url": "uploaded://a"},
            {"job_id": "clip-b", "status": "queued", "platform": "upload",
             "source_url": "uploaded://b"},
        ],
    })
    monkeypatch.setattr(api, "build_evidence_package", lambda job: {
        "job": {"language": "en"},
        "evidence": {"transcript": [{"text": "shared phrase here"}]},
    })
    monkeypatch.setattr(session_comparison, "build_session_comparison",
        lambda clips: {"package_type": "voxa_session_comparison", "clip_count": len(clips)})
    monkeypatch.setattr(visual_session_comparison, "build_visual_observation_candidates",
        lambda clips: {"visual_observation_count": len(clips), "visual_observation_candidates": []})

    with TestClient(app) as client:
        response = client.get("/v1/sessions/session-a/comparison")

    assert response.status_code == 200
    payload = response.json()
    assert payload["clip_count"] == 1
    assert payload["visual_observation_count"] == 1
    assert payload["pending_jobs"] == [{"job_id": "clip-b", "status": "queued"}]
    assert payload["session"]["session_id"] == "session-a"



def test_session_comparison_real_storage_api_round_trip(tmp_path, monkeypatch):
    """Compare completed clips through the real SQLite-backed session route."""
    from voxa_vision import api, storage

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "session-comparison.sqlite3"))
    storage.initialize_database()
    for job_id, created_at in (
        ("compare-clip-a", "2026-12-29T00:00:00+00:00"),
        ("compare-clip-b", "2026-12-29T00:01:00+00:00"),
    ):
        storage.insert_job({
            "job_id": job_id,
            "status": "queued",
            "platform": "upload",
            "source_url": f"uploaded://{job_id}.mp4",
            "access_mode": "direct_upload",
            "media_accessible": True,
            "explanation": "Uploaded comparison test media",
            "created_at": created_at,
            "metadata": {"language": "en"},
        })
        storage.update_job(
            job_id,
            status="completed",
            metadata={"analysis_result": {"test_marker": job_id}},
        )

    def evidence_package(job):
        marker = job["metadata"]["analysis_result"]["test_marker"]
        start = 3.0 if marker == "compare-clip-a" else 30.0
        phrase = "We should examine this shared phrase carefully"
        return {
            "job": {"language": "en"},
            "evidence": {
                "transcript": {
                    "language": "en",
                    "segments": [{
                        "start_seconds": start,
                        "end_seconds": start + 2.0,
                        "text": phrase,
                    }],
                },
                "visual_analysis": {"frame_results": []},
            },
        }

    monkeypatch.setattr(api, "build_evidence_package", evidence_package)

    with TestClient(app) as client:
        created = client.post("/v1/sessions", json={"title": "Real clip comparison"})
        assert created.status_code == 200
        session_id = created.json()["session_id"]
        for job_id in ("compare-clip-a", "compare-clip-b"):
            attached = client.post(f"/v1/sessions/{session_id}/jobs/{job_id}")
            assert attached.status_code == 200

        response = client.get(f"/v1/sessions/{session_id}/comparison")

    assert response.status_code == 200
    payload = response.json()
    assert payload["clip_count"] == 2
    assert payload["visual_observation_count"] == 0
    assert payload["pending_jobs"] == []
    assert len(payload["repeated_exact_phrases"]) == 1
    occurrences = payload["repeated_exact_phrases"][0]["occurrences"]
    assert {item["job_id"] for item in occurrences} == {
        "compare-clip-a", "compare-clip-b"
    }
    assert {item["start_seconds"] for item in occurrences} == {3.0, 30.0}
    assert {item["timestamp_scope"] for item in payload["transcript_index"]} == {
        "source_clip_local"
    }
    assert payload["session"]["session_id"] == session_id


def test_session_comparison_keeps_visual_observations_clip_local(tmp_path, monkeypatch):
    """Visual category candidates retain source-clip timestamps and nearby context."""
    from voxa_vision import api, storage

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "visual-session.sqlite3"))
    storage.initialize_database()
    for job_id, created_at in (
        ("visual-clip-a", "2026-12-29T00:00:00+00:00"),
        ("visual-clip-b", "2026-12-29T00:01:00+00:00"),
    ):
        storage.insert_job({
            "job_id": job_id,
            "status": "completed",
            "platform": "upload",
            "source_url": f"uploaded://{job_id}.mp4",
            "access_mode": "direct_upload",
            "media_accessible": True,
            "explanation": "Uploaded visual comparison test media",
            "created_at": created_at,
            "metadata": {"language": "en", "analysis_result": {"test_marker": job_id}},
        })

    def evidence_package(job):
        marker = job["metadata"]["analysis_result"]["test_marker"]
        timestamp = 5.0 if marker == "visual-clip-a" else 45.0
        return {
            "job": {"language": "en"},
            "evidence": {
                "transcript": {"language": "en", "segments": []},
                "visual_analysis": {
                    "status": "completed",
                    "frame_results": [{
                        "status": "completed",
                        "timestamp_seconds": timestamp,
                        "caption": "A red car beside a quiet street",
                        "objects": [{
                            "label": "Car",
                            "bbox_xyxy": [10.0, 20.0, 80.0, 90.0],
                        }],
                    }],
                },
                "evidence_timeline": [{
                    "timeline_index": 0,
                    "modality": "audio",
                    "evidence_type": "asr_segment",
                    "timestamp_seconds": timestamp + 1.0,
                    "end_seconds": timestamp + 2.0,
                    "content": f"clip-specific audio {marker}",
                    "source": "asr",
                }],
            },
        }

    monkeypatch.setattr(api, "build_evidence_package", evidence_package)

    with TestClient(app) as client:
        created = client.post("/v1/sessions", json={"title": "Visual clip comparison"})
        assert created.status_code == 200
        session_id = created.json()["session_id"]
        for job_id in ("visual-clip-a", "visual-clip-b"):
            attached = client.post(f"/v1/sessions/{session_id}/jobs/{job_id}")
            assert attached.status_code == 200

        response = client.get(f"/v1/sessions/{session_id}/comparison")

    assert response.status_code == 200
    payload = response.json()
    assert payload["visual_candidate_count"] == 1
    candidate = payload["visual_observation_candidates"][0]
    assert candidate["normalized_label"] == "car"
    assert candidate["identity_status"] == "category_match_only"
    observations = candidate["observations"]
    assert {item["job_id"] for item in observations} == {
        "visual-clip-a", "visual-clip-b"
    }
    assert {item["timestamp_seconds"] for item in observations} == {5.0, 45.0}
    for item in observations:
        assert item["timestamp_scope"] == "source_clip_local"
        assert len(item["temporal_context"]) == 1
        assert item["temporal_context"][0]["content"].endswith(item["job_id"])

def test_research_session_real_storage_api_round_trip(tmp_path, monkeypatch):
    """Exercise session endpoints against SQLite instead of mocked storage calls."""
    from voxa_vision import storage

    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "session-round-trip.sqlite3"))
    storage.initialize_database()
    for job_id, created_at in (
        ("clip-pending-a", "2026-12-29T00:00:00+00:00"),
        ("clip-pending-b", "2026-12-29T00:01:00+00:00"),
    ):
        storage.insert_job({
            "job_id": job_id,
            "status": "queued",
            "platform": "upload",
            "source_url": f"uploaded://{job_id}.mp4",
            "access_mode": "direct_upload",
            "media_accessible": True,
            "explanation": "Uploaded test media",
            "created_at": created_at,
            "metadata": {"language": "ru"},
        })

    with TestClient(app) as client:
        created = client.post("/v1/sessions", json={"title": "SQLite integration"})
        assert created.status_code == 200
        session_id = created.json()["session_id"]

        for job_id in ("clip-pending-a", "clip-pending-b"):
            attached = client.post(f"/v1/sessions/{session_id}/jobs/{job_id}")
            assert attached.status_code == 200
            assert attached.json()["status"] == "attached"

        listed = client.get("/v1/sessions")
        assert listed.status_code == 200
        listed_session = next(
            item for item in listed.json()["sessions"]
            if item["session_id"] == session_id
        )
        assert listed_session["job_count"] == 2
        assert listed_session["pending_count"] == 2

        evidence = client.get(f"/v1/sessions/{session_id}/evidence")
        assert evidence.status_code == 200
        assert evidence.json()["clip_count"] == 0
        assert {item["job_id"] for item in evidence.json()["pending_jobs"]} == {
            "clip-pending-a", "clip-pending-b"
        }

        # Complete one stored job and verify its evidence remains scoped to that clip.
        from voxa_vision import api
        storage.update_job(
            "clip-pending-a",
            status="completed",
            metadata={"analysis_result": {"test_marker": "clip-a-only"}},
        )
        monkeypatch.setattr(
            api,
            "build_evidence_package",
            lambda job: {
                "job": {"language": "ru"},
                "evidence": {
                    "transcript": [{
                        "text": job["metadata"]["analysis_result"]["test_marker"],
                        "timestamp_seconds": 3.0,
                    }]
                },
                "limitations": ["Synthetic test evidence."],
            },
        )
        completed_evidence = client.get(f"/v1/sessions/{session_id}/evidence")
        assert completed_evidence.status_code == 200
        completed_payload = completed_evidence.json()
        assert completed_payload["clip_count"] == 1
        assert completed_payload["clips"][0]["job_id"] == "clip-pending-a"
        assert completed_payload["clips"][0]["evidence"]["transcript"][0]["text"] == "clip-a-only"
        assert completed_payload["pending_jobs"] == [
            {"job_id": "clip-pending-b", "status": "queued"}
        ]

        renamed = client.patch(
            f"/v1/sessions/{session_id}", json={"title": "Renamed SQLite integration"}
        )
        assert renamed.status_code == 200
        assert renamed.json()["title"] == "Renamed SQLite integration"

        detached = client.delete(
            f"/v1/sessions/{session_id}/jobs/clip-pending-a"
        )
        assert detached.status_code == 200
        assert storage.get_job("clip-pending-a") is not None

        refreshed = client.get("/v1/sessions")
        refreshed_session = next(
            item for item in refreshed.json()["sessions"]
            if item["session_id"] == session_id
        )
        assert refreshed_session["title"] == "Renamed SQLite integration"
        assert refreshed_session["job_count"] == 1
        assert refreshed_session["pending_count"] == 1



def test_tiktok_url_is_queued_for_private_cobalt_acquisition(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "tiktok.sqlite3"))
    with TestClient(app) as client:
        response = client.post(
            "/v1/jobs",
            json={"url": "https://www.tiktok.com/@creator/video/1234567890", "language": "ru"},
        )
    assert response.status_code == 202
    payload = response.json()
    assert payload["platform"] == "tiktok"
    assert payload["status"] == "queued"
    assert payload["media_accessible"] is False
    assert payload["metadata"]["media_acquisition"] == "cobalt_tiktok_api"
    assert payload["metadata"]["language"] == "ru"


def test_create_job_accepts_auto_language_detection(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "auto-language.sqlite3"))
    with TestClient(app) as client:
        response = client.post(
            "/v1/jobs",
            json={"url": "https://www.youtube.com/watch?v=abc123", "language": "auto"},
        )
    assert response.status_code == 202
    assert response.json()["metadata"]["language"] == "auto"


def test_create_job_accepts_additional_whisper_languages(tmp_path, monkeypatch):
    monkeypatch.setenv("VOXA_VISION_DB_PATH", str(tmp_path / "japanese-language.sqlite3"))
    with TestClient(app) as client:
        response = client.post(
            "/v1/jobs",
            json={"url": "https://www.youtube.com/watch?v=abc123", "language": "ja"},
        )
    assert response.status_code == 202
    assert response.json()["metadata"]["language"] == "ja"
