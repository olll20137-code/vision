from voxa_vision.recurring_entities import build_recurring_entity_links


def _summary(summary_id, changes=None, speakers=None):
    return {
        "summary_id": summary_id,
        "visual_observations": {"sampled_frame_changes": changes or []},
        "audio_observations": {"speaker_turns": speakers or []},
    }


def _record(timestamp, content, index):
    return {
        "timestamp_seconds": timestamp,
        "content": content,
        "timeline_index": index,
    }


def test_links_same_object_track_across_non_adjacent_summaries():
    summaries = [
        _summary("scene_a", [_record(1.0, {
            "track_id": "object_7", "event_type": "first_seen", "label": "person",
        }, 2)]),
        _summary("scene_b"),
        _summary("scene_c", [_record(21.0, {
            "track_id": "object_7", "event_type": "bbox_changed", "label": "person",
        }, 19)]),
    ]
    links = build_recurring_entity_links(summaries)
    assert len(links) == 1
    assert links[0]["entity_type"] == "visual_object_track"
    assert links[0]["summary_ids"] == ["scene_a", "scene_c"]
    assert links[0]["identity_status"] == "heuristic_track_within_recording"


def test_does_not_merge_different_tracks_with_same_label():
    summaries = [
        _summary("scene_a", [_record(1.0, {
            "track_id": "object_1", "event_type": "first_seen", "label": "person",
        }, 1)]),
        _summary("scene_b", [_record(8.0, {
            "track_id": "object_2", "event_type": "first_seen", "label": "person",
        }, 8)]),
    ]
    assert build_recurring_entity_links(summaries) == []


def test_links_same_diarization_label_but_not_unknown_speakers():
    summaries = [
        _summary("scene_a", speakers=[_record(2.0, {"speaker_id": "speaker_0"}, 2)]),
        _summary("scene_b", speakers=[_record(12.0, {"speaker_id": "speaker_0"}, 12)]),
        _summary("scene_c", speakers=[_record(20.0, {"speaker_id": None}, 20)]),
    ]
    links = build_recurring_entity_links(summaries)
    assert len(links) == 1
    assert links[0]["entity_type"] == "diarization_speaker_label"
    assert links[0]["summary_ids"] == ["scene_a", "scene_b"]
    assert links[0]["identity_status"] == "recording_local_label_only"


def test_does_not_call_single_window_observation_recurring():
    summaries = [
        _summary("scene_a", [_record(1.0, {
            "track_id": "object_1", "event_type": "first_seen", "label": "car",
        }, 1)]),
        _summary("scene_b"),
    ]
    assert build_recurring_entity_links(summaries) == []

def test_same_speaker_turn_repeated_in_two_windows_is_not_two_observations():
    first = _record(4.0, {"speaker_id": "speaker_0"}, 10)
    second = _record(4.0, {"speaker_id": "speaker_0"}, 10)
    first["source"] = {"turn_index": 3}
    second["source"] = {"turn_index": 3}
    summaries = [
        _summary("window_a", speakers=[first]),
        _summary("window_b", speakers=[second]),
    ]
    assert build_recurring_entity_links(summaries) == []
