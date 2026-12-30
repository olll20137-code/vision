from voxa_vision.visual_session_comparison import build_visual_observation_candidates


def _clip(job_id, frames, status="completed", timeline=None):
    return {
        "job_id": job_id,
        "platform": "upload",
        "evidence": {
            "visual_analysis_status": status,
            "visual_analysis": {"status": status, "frame_results": frames},
            "evidence_timeline": timeline or [],
        },
    }


def _frame(timestamp, objects, caption="A sampled scene"):
    return {
        "timestamp_seconds": timestamp,
        "status": "completed",
        "caption": caption,
        "objects": objects,
    }


def test_same_object_category_is_linked_across_clips_with_local_evidence():
    result = build_visual_observation_candidates([
        _clip("clip-a", [_frame(2.5, [
            {"label": "Person", "bbox_xyxy": [1, 2, 30, 60]},
        ], "A person standing near a door")]),
        _clip("clip-b", [_frame(19.0, [
            {"label": " person ", "bbox_xyxy": [10, 12, 50, 90]},
        ], "A person seated at a table")]),
    ])

    assert result["visual_candidate_count"] == 1
    candidate = result["visual_observation_candidates"][0]
    assert candidate["normalized_label"] == "person"
    assert candidate["clip_count"] == 2
    assert candidate["identity_status"] == "category_match_only"
    assert [item["job_id"] for item in candidate["observations"]] == [
        "clip-a", "clip-b"
    ]
    assert [item["timestamp_seconds"] for item in candidate["observations"]] == [
        2.5, 19.0
    ]
    assert candidate["observations"][0]["bbox_xyxy"] == [1.0, 2.0, 30.0, 60.0]
    assert candidate["observations"][1]["caption"] == "A person seated at a table"
    assert all(item["timestamp_scope"] == "source_clip_local"
               for item in candidate["observations"])
    assert "same physical" in candidate["interpretation_limit"]


def test_same_clip_repeated_label_does_not_create_cross_clip_candidate():
    result = build_visual_observation_candidates([
        _clip("clip-a", [
            _frame(1, [{"label": "car", "bbox_xyxy": [0, 0, 10, 10]}]),
            _frame(5, [{"label": "car", "bbox_xyxy": [1, 1, 11, 11]}]),
        ]),
    ])
    assert result["visual_observation_count"] == 2
    assert result["visual_observation_candidates"] == []


def test_failed_frames_and_invalid_labels_are_not_indexed():
    result = build_visual_observation_candidates([
        _clip("clip-a", [
            {"timestamp_seconds": 1, "status": "failed",
             "objects": [{"label": "person"}]},
            _frame(2, [
                {"label": " ", "bbox_xyxy": [0, 0, 1, 1]},
                {"label": "person", "bbox_xyxy": [0, 0, float("inf"), 1]},
            ]),
        ]),
        _clip("clip-b", [_frame(3, [
            {"label": "person", "bbox_xyxy": [0, 0, 10, 10]},
        ])]),
    ])
    assert result["visual_observation_count"] == 2
    assert result["visual_candidate_count"] == 1
    assert result["visual_observation_candidates"][0]["observations"][0]["bbox_xyxy"] is None


def test_candidate_and_observation_limits_are_explicit():
    clips = [
        _clip("clip-a", [_frame(0, [
            {"label": "person", "bbox_xyxy": [0, 0, 1, 1]},
            {"label": "car", "bbox_xyxy": [0, 0, 1, 1]},
        ])]),
        _clip("clip-b", [_frame(2, [
            {"label": "person", "bbox_xyxy": [0, 0, 1, 1]},
            {"label": "car", "bbox_xyxy": [0, 0, 1, 1]},
        ])]),
    ]
    result = build_visual_observation_candidates(
        clips, max_observations=3, max_candidates=1
    )
    assert result["visual_observation_count"] == 3
    assert result["visual_observations_truncated"] is True
    assert result["visual_candidate_count"] == 1
    assert result["visual_candidate_omitted_count"] == 0


def test_similar_scene_captions_are_lexical_candidates_across_clips():
    result = build_visual_observation_candidates([
        _clip("scene-a", [_frame(4.0, [], "A person standing near a large window in a bright room")]),
        _clip("scene-b", [_frame(34.0, [], "A person standing near a large window inside a bright room")]),
    ])
    assert result["scene_caption_candidate_count"] == 1
    candidate = result["scene_caption_candidates"][0]
    assert candidate["match_type"] == "lexical_scene_caption_overlap_candidate"
    assert candidate["similarity"] >= 0.5
    assert candidate["shared_terms"]
    assert [item["job_id"] for item in candidate["observations"]] == ["scene-a", "scene-b"]
    assert [item["timestamp_seconds"] for item in candidate["observations"]] == [4.0, 34.0]
    assert all(item["timestamp_scope"] == "source_clip_local" for item in candidate["observations"])
    assert "not proof" in candidate["interpretation_limit"]


def test_scene_caption_candidates_require_different_clips_and_sufficient_overlap():
    result = build_visual_observation_candidates([
        _clip("scene-a", [
            _frame(1.0, [], "A person standing near a large window in a bright room"),
            _frame(2.0, [], "A person standing near a large window inside a bright room"),
        ]),
        _clip("scene-b", [_frame(3.0, [], "Ocean waves on a quiet beach")]),
    ])
    assert result["scene_caption_candidates"] == []


def test_scene_caption_frame_limit_is_reported():
    frames = [
        _frame(float(index), [], "A person standing near a large window in a bright room")
        for index in range(3)
    ]
    result = build_visual_observation_candidates([
        _clip("caption-a", frames),
    ], max_caption_frames=2)
    assert result["scene_caption_observations_truncated"] is True
    assert result["scene_caption_candidate_count"] == 0


def test_visual_observation_gets_nearby_audio_and_subtitle_context_only():
    timeline = [
        {
            "timeline_index": 4, "timestamp_seconds": 8.0, "end_seconds": 9.5,
            "modality": "audio", "evidence_type": "asr_segment",
            "content": {"text": "Look at the door."}, "source": {"segment_index": 2},
        },
        {
            "timeline_index": 5, "timestamp_seconds": 10.0, "end_seconds": 10.4,
            "modality": "text", "evidence_type": "embedded_subtitle",
            "content": {"text": "Look at the door."}, "source": {"cue_index": 3},
        },
        {
            "timeline_index": 6, "timestamp_seconds": 14.0, "end_seconds": 15.0,
            "modality": "audio", "evidence_type": "asr_segment",
            "content": {"text": "Too far away."}, "source": {"segment_index": 3},
        },
    ]
    result = build_visual_observation_candidates([
        _clip("context-a", [_frame(10.0, [
            {"label": "door", "bbox_xyxy": [0, 0, 10, 10]},
        ], "A wooden door in a room")], timeline=timeline),
        _clip("context-b", [_frame(30.0, [
            {"label": "door", "bbox_xyxy": [0, 0, 10, 10]},
        ], "A door beside a wall")]),
    ])
    context = result["visual_observation_candidates"][0]["observations"][0]["temporal_context"]
    assert [item["evidence_type"] for item in context] == [
        "embedded_subtitle", "asr_segment"
    ]
    assert context[0]["timestamp_delta_seconds"] == 0.0
    assert context[1]["timestamp_delta_seconds"] == -2.0
    assert context[0]["source"] == {"cue_index": 3}


def test_visual_observation_context_is_empty_when_no_nearby_timeline_evidence():
    timeline = [{
        "timestamp_seconds": 50.0, "end_seconds": 51.0,
        "modality": "audio", "evidence_type": "asr_segment",
        "content": {"text": "Later speech."},
    }]
    result = build_visual_observation_candidates([
        _clip("isolated-a", [_frame(1.0, [
            {"label": "car", "bbox_xyxy": [0, 0, 10, 10]},
        ], "A car on a road")], timeline=timeline),
        _clip("isolated-b", [_frame(2.0, [
            {"label": "car", "bbox_xyxy": [0, 0, 10, 10]},
        ], "A car near a building")]),
    ])
    assert result["visual_observation_candidates"][0]["observations"][0]["temporal_context"] == []
