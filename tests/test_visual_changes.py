import pytest

from voxa_vision.visual_changes import build_visual_change_events


def test_visual_change_events_associate_objects_between_sampled_frames():
    visual = {
        "frame_results": [
            {"timestamp_seconds": 0.0, "status": "completed", "objects": [
                {"label": "person", "bbox_xyxy": [0, 0, 10, 10]},
            ]},
            {"timestamp_seconds": 10.0, "status": "completed", "objects": [
                {"label": "person", "bbox_xyxy": [1, 1, 11, 11]},
            ]},
            {"timestamp_seconds": 20.0, "status": "completed", "objects": []},
        ],
    }
    events = build_visual_change_events(visual)
    assert [event["event_type"] for event in events] == [
        "first_seen", "bbox_changed", "not_detected_in_sample",
    ]
    assert events[0]["track_id"] == events[1]["track_id"] == events[2]["track_id"]
    assert events[1]["timestamp_seconds"] == 10.0
    assert events[2]["timestamp_seconds"] == 20.0


def test_visual_change_events_do_not_associate_different_labels():
    visual = {"frame_results": [
        {"timestamp_seconds": 0.0, "status": "completed", "objects": [
            {"label": "person", "bbox_xyxy": [0, 0, 10, 10]},
        ]},
        {"timestamp_seconds": 5.0, "status": "completed", "objects": [
            {"label": "car", "bbox_xyxy": [0, 0, 10, 10]},
        ]},
    ]}
    events = build_visual_change_events(visual)
    assert [event["event_type"] for event in events] == [
        "first_seen", "appeared_in_sample", "not_detected_in_sample",
    ]


def test_visual_change_events_reject_invalid_iou_threshold():
    with pytest.raises(ValueError):
        build_visual_change_events({}, min_iou=1.1)


def test_visual_change_events_skip_failed_frames():
    events = build_visual_change_events({"frame_results": [
        {"timestamp_seconds": 0, "status": "failed", "objects": []},
    ]})
    assert events == []
