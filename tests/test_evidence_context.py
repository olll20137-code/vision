from voxa_vision.evidence_context import build_evidence_context_windows


def test_context_windows_collect_nearby_modalities_and_merge_overlaps():
    timeline = [
        {"timeline_index": 0, "timestamp_seconds": 0.0, "end_seconds": 1.0,
         "modality": "audio", "evidence_type": "asr_segment"},
        {"timeline_index": 1, "timestamp_seconds": 5.0, "end_seconds": 5.0,
         "modality": "video", "evidence_type": "candidate_scene_cut"},
        {"timeline_index": 2, "timestamp_seconds": 7.0, "end_seconds": 8.0,
         "modality": "text", "evidence_type": "embedded_subtitle"},
        {"timeline_index": 3, "timestamp_seconds": 9.0, "end_seconds": 9.0,
         "modality": "video", "evidence_type": "sampled_frame_change"},
        {"timeline_index": 4, "timestamp_seconds": 20.0, "end_seconds": 20.0,
         "modality": "audio", "evidence_type": "asr_segment"},
    ]
    windows = build_evidence_context_windows(timeline)
    assert len(windows) == 1
    first = windows[0]
    assert first["start_seconds"] == 0.0
    assert first["end_seconds"] == 14.0
    assert first["timeline_indices"] == [0, 1, 2, 3]
    assert first["modalities"] == ["audio", "text", "video"]
    assert len(first["anchors"]) == 2
    assert "does not establish semantic relevance" in first["interpretation_limit"]


def test_context_windows_skip_invalid_anchors_and_keep_only_anchor_windows():
    timeline = [
        {"timeline_index": 0, "timestamp_seconds": "bad",
         "evidence_type": "candidate_scene_cut"},
        {"timeline_index": 1, "timestamp_seconds": 3.0,
         "evidence_type": "asr_segment"},
    ]
    assert build_evidence_context_windows(timeline) == []


def test_context_windows_reject_invalid_bounds():
    try:
        build_evidence_context_windows([], before_seconds=-1)
    except ValueError as exc:
        assert "finite and non-negative" in str(exc)
    else:
        raise AssertionError("negative window bounds should fail")


def test_context_windows_are_clamped_to_media_duration():
    timeline = [
        {"timeline_index": 0, "timestamp_seconds": 9.0, "end_seconds": 9.0,
         "modality": "video", "evidence_type": "candidate_scene_cut"},
    ]
    windows = build_evidence_context_windows(timeline, duration_seconds=10.0)
    assert len(windows) == 1
    assert windows[0]["start_seconds"] == 4.0
    assert windows[0]["end_seconds"] == 10.0


def test_context_windows_reject_invalid_media_duration():
    try:
        build_evidence_context_windows([], duration_seconds=0)
    except ValueError as exc:
        assert "duration_seconds" in str(exc)
    else:
        raise AssertionError("invalid duration should fail")



def test_context_window_limit_reports_omitted_windows():
    timeline = [
        {"timeline_index": index, "timestamp_seconds": float(index * 20),
         "modality": "video", "evidence_type": "candidate_scene_cut"}
        for index in range(4)
    ]
    windows = build_evidence_context_windows(
        timeline, before_seconds=1, after_seconds=1, max_windows=2,
    )
    assert len(windows) == 2
    assert windows[0]["truncated"] is False
    assert windows[0]["omitted_window_count"] == 0
    assert windows[1]["truncated"] is True
    assert windows[1]["omitted_window_count"] == 2
