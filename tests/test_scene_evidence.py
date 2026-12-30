from voxa_vision.scene_evidence import build_scene_evidence_summaries


def test_builds_structured_scene_summary_from_timeline_evidence():
    timeline = [
        {"timeline_index": 0, "timestamp_seconds": 1.0, "end_seconds": 2.0,
         "modality": "audio", "evidence_type": "asr_segment",
         "content": {"text": "Hello"}, "source": {"segment_index": 0}},
        {"timeline_index": 1, "timestamp_seconds": 1.5, "end_seconds": 1.5,
         "modality": "video", "evidence_type": "frame_caption",
         "content": {"caption": "A person standing."},
         "source": {"frame_index": 2}},
        {"timeline_index": 2, "timestamp_seconds": 1.5, "end_seconds": 1.5,
         "modality": "video", "evidence_type": "frame_object_detection",
         "content": {"label": "person"}, "source": {"frame_index": 2}},
        {"timeline_index": 3, "timestamp_seconds": 1.6, "end_seconds": 1.6,
         "modality": "text", "evidence_type": "embedded_subtitle",
         "content": {"text": "Hello!"}, "source": {"cue_index": 1}},
        {"timeline_index": 4, "timestamp_seconds": 1.7, "end_seconds": 1.7,
         "modality": "video", "evidence_type": "candidate_scene_cut",
         "content": {"score": 0.4}, "source": {"event_index": 0}},
    ]
    windows = [{
        "window_id": "context_0001", "start_seconds": 0.0,
        "end_seconds": 3.0, "timeline_indices": [0, 1, 2, 3, 4],
        "truncated": True, "omitted_window_count": 2,
    }]
    summaries = build_scene_evidence_summaries(
        timeline, windows, visual_analysis_status="completed",
    )
    assert len(summaries) == 1
    item = summaries[0]
    assert item["visual_observations"]["frame_captions"][0]["content"]["caption"] == "A person standing."
    assert item["visual_observations"]["object_detections"][0]["content"]["label"] == "person"
    assert item["audio_observations"]["transcript_segments"][0]["content"]["text"] == "Hello"
    assert item["subtitle_observations"][0]["content"]["text"] == "Hello!"
    assert item["visual_analysis_status"] == "completed"
    assert item["truncated"] is True
    assert item["omitted_window_count"] == 2
    assert "not a semantic scene description" in item["interpretation_limit"]


def test_scene_summary_does_not_invent_visual_observations():
    timeline = [
        {"timeline_index": 0, "timestamp_seconds": 1.0, "end_seconds": 2.0,
         "modality": "audio", "evidence_type": "asr_segment",
         "content": {"text": "Someone is running."}},
    ]
    summaries = build_scene_evidence_summaries(
        timeline,
        [{"window_id": "context_0001", "timeline_indices": [0]}],
        visual_analysis_status="unavailable",
    )
    assert summaries[0]["visual_analysis_status"] == "unavailable"
    assert summaries[0]["visual_observations"]["frame_captions"] == []
    assert summaries[0]["visual_observations"]["object_detections"] == []
