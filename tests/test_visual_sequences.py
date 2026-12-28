from voxa_vision.visual_sequences import build_visual_object_sequences


def test_groups_object_track_events_into_auditable_sequence():
    events = [
        {"timestamp_seconds": 0, "event_type": "first_seen",
         "track_id": "object_1", "label": "person", "frame_index": 0},
        {"timestamp_seconds": 10, "event_type": "bbox_changed",
         "track_id": "object_1", "label": "person", "frame_index": 1},
        {"timestamp_seconds": 20, "event_type": "not_detected_in_sample",
         "track_id": "object_1", "label": "person", "frame_index": 2},
        {"timestamp_seconds": 10, "event_type": "first_seen",
         "track_id": "object_2", "label": "car", "frame_index": 1},
    ]
    sequences = build_visual_object_sequences(events)
    assert [item["sequence_id"] for item in sequences] == ["object_1", "object_2"]
    person = sequences[0]
    assert person["start_seconds"] == 0
    assert person["last_observed_seconds"] == 10
    assert person["end_seconds"] == 20
    assert person["observation_count"] == 2
    assert person["bbox_change_count"] == 1
    assert person["not_detected_sample_count"] == 1
    assert person["frame_indices"] == [0, 1, 2]
    assert "does not identify an action" in person["interpretation_limit"]


def test_ignores_malformed_or_unrecognized_events():
    events = [
        {"timestamp_seconds": "bad", "event_type": "first_seen",
         "track_id": "object_1"},
        {"timestamp_seconds": 1, "event_type": "invented",
         "track_id": "object_2"},
        {"timestamp_seconds": -1, "event_type": "first_seen",
         "track_id": "object_3"},
    ]
    assert build_visual_object_sequences(events) == []


def test_sequence_with_only_missed_detection_is_not_created():
    events = [{"timestamp_seconds": 2, "event_type": "not_detected_in_sample",
               "track_id": "object_1", "label": "person"}]
    assert build_visual_object_sequences(events) == []
