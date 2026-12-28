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
    assert any("not visually inspected" in item for item in package["limitations"])
    assert "never invent observations from frame paths" in package["chatgpt_instructions"]


def test_rejects_job_without_analysis_result():
    try:
        build_evidence_package({"job_id": "job-123", "metadata": {}})
    except ValueError as exc:
        assert "does not contain an analysis result" in str(exc)
    else:
        raise AssertionError("Expected missing analysis result to be rejected")
