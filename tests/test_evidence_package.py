from voxa_vision.evidence_package import build_evidence_package


def test_builds_evidence_handoff_without_inventing_visual_observations():
    job = {
        "job_id": "job-123",
        "source_url": "uploaded://sample.mp4",
        "platform": "upload",
        "metadata": {
            "language": "en",
            "result": {
                "status": "completed",
                "language": "en",
                "transcript": {"text": "Hello", "segments": []},
                "visual_analysis_status": "not_started",
                "frames": [{"timestamp_seconds": 0.0, "path": "frame_000.jpg"}],
                "evidence_timeline": [{"evidence_type": "asr_segment", "timestamp_seconds": 0.0}],
                "cross_modal_temporal_links": [],
                "evidence_context_windows": [{
                    "window_id": "context_0001", "start_seconds": 0.0,
                    "end_seconds": 10.0, "timeline_indices": [0, 1],
                }],
            },
        },
    }

    package = build_evidence_package(job)

    assert package["package_type"] == "voxa_vision_evidence_handoff"
    assert package["schema_version"] == "1.0"
    assert package["job"]["job_id"] == "job-123"
    assert package["evidence"]["transcript"]["text"] == "Hello"
    assert package["evidence"]["evidence_timeline"][0]["evidence_type"] == "asr_segment"
    assert package["evidence"]["visual_analysis_status"] == "not_started"
    assert package["evidence"]["screen_text_ocr"]["status"] == "not_started"
    assert any("OCR text" in item for item in package["limitations"])
    assert package["evidence"]["evidence_context_windows"][0]["window_id"] == "context_0001"
    assert package["evidence"]["scene_evidence_summaries"] == []
    assert any("timestamp proximity only" in item for item in package["limitations"])
    assert any("not semantic scene descriptions" in item for item in package["limitations"])
    assert any("not visually inspected" in item for item in package["limitations"])
    assert "never invent observations from frame paths" in package["chatgpt_instructions"]


def test_rejects_job_without_analysis_result():
    try:
        build_evidence_package({"job_id": "job-123", "metadata": {}})
    except ValueError as exc:
        assert "does not contain an analysis result" in str(exc)
    else:
        raise AssertionError("Expected missing analysis result to be rejected")
