from voxa_vision.temporal_alignment import build_cross_modal_temporal_links


def test_links_overlapping_audio_and_video_evidence_without_semantic_claims():
    timeline = [
        {"timeline_index": 0, "timestamp_seconds": 1.0, "end_seconds": 2.0,
         "modality": "audio", "evidence_type": "asr_segment"},
        {"timeline_index": 1, "timestamp_seconds": 1.5, "end_seconds": 1.5,
         "modality": "video", "evidence_type": "frame_caption"},
        {"timeline_index": 2, "timestamp_seconds": 3.0, "end_seconds": 3.0,
         "modality": "video", "evidence_type": "frame_object_detection"},
    ]
    links = build_cross_modal_temporal_links(timeline)
    assert len(links) == 1
    assert links[0]["audio_timeline_index"] == 0
    assert links[0]["video_timeline_index"] == 1
    assert links[0]["relation"] == "temporal_overlap"
    assert links[0]["overlap_start_seconds"] == 1.5


def test_links_can_include_nearby_events_when_tolerance_is_enabled():
    timeline = [
        {"timeline_index": 0, "timestamp_seconds": 1.0, "end_seconds": 2.0,
         "evidence_type": "asr_segment"},
        {"timeline_index": 1, "timestamp_seconds": 2.3, "end_seconds": 2.3,
         "evidence_type": "frame_caption"},
    ]
    links = build_cross_modal_temporal_links(timeline, max_gap_seconds=0.5)
    assert len(links) == 1
    assert links[0]["relation"] == "near_in_time"
    assert links[0]["gap_seconds"] == 0.3


def test_rejects_negative_tolerance():
    try:
        build_cross_modal_temporal_links([], max_gap_seconds=-0.1)
    except ValueError as exc:
        assert "must not be negative" in str(exc)
    else:
        raise AssertionError("negative tolerance should fail")



def test_scene_cut_can_be_linked_as_timestamped_video_boundary():
    timeline = [
        {"timeline_index": 0, "timestamp_seconds": 4.0, "end_seconds": 5.0,
         "evidence_type": "asr_segment"},
        {"timeline_index": 1, "timestamp_seconds": 4.5, "end_seconds": 4.5,
         "evidence_type": "candidate_scene_cut"},
    ]
    links = build_cross_modal_temporal_links(timeline)
    assert len(links) == 1
    assert links[0]["video_evidence_type"] == "candidate_scene_cut"
    assert links[0]["relation"] == "temporal_overlap"
