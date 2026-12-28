"""Conservative cross-frame object association and change events.

These are sampled-frame comparisons, not continuous tracking or action recognition.
Objects are associated only between consecutive analyzed frames when their labels
match and bounding-box IoU is above the configured threshold.
"""
from __future__ import annotations

from typing import Any


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def build_visual_change_events(
    visual_analysis: dict[str, Any],
    *,
    min_iou: float = 0.1,
) -> list[dict[str, Any]]:
    """Associate like-labeled boxes in adjacent sampled frames and report changes."""
    if not 0.0 <= min_iou <= 1.0:
        raise ValueError("min_iou must be between 0 and 1.")
    frames = sorted(
        (frame for frame in visual_analysis.get("frame_results", [])
         if frame.get("status") == "completed"),
        key=lambda frame: float(frame.get("timestamp_seconds", 0.0)),
    )
    events: list[dict[str, Any]] = []
    next_track_id = 1
    previous: list[dict[str, Any]] = []

    for frame_index, frame in enumerate(frames):
        timestamp = float(frame.get("timestamp_seconds", 0.0))
        current = []
        for obj in frame.get("objects", []):
            box = obj.get("bbox_xyxy")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                normalized_box = [float(value) for value in box]
            except (TypeError, ValueError):
                continue
            if normalized_box[2] <= normalized_box[0] or normalized_box[3] <= normalized_box[1]:
                continue
            current.append({
                "label": str(obj.get("label", "unknown")),
                "bbox_xyxy": normalized_box,
                "track_id": None,
                "matched": False,
            })

        candidates = []
        for current_index, obj in enumerate(current):
            for previous_index, old in enumerate(previous):
                if obj["label"] != old["label"]:
                    continue
                overlap = _iou(obj["bbox_xyxy"], old["bbox_xyxy"])
                if overlap >= min_iou:
                    candidates.append((overlap, current_index, previous_index))
        used_current, used_previous = set(), set()
        for overlap, current_index, previous_index in sorted(candidates, reverse=True):
            if current_index in used_current or previous_index in used_previous:
                continue
            current[current_index]["track_id"] = previous[previous_index]["track_id"]
            current[current_index]["matched"] = True
            used_current.add(current_index)
            used_previous.add(previous_index)

        for index, obj in enumerate(current):
            if obj["track_id"] is None:
                obj["track_id"] = f"object_{next_track_id}"
                next_track_id += 1
                events.append({
                    "timestamp_seconds": timestamp,
                    "event_type": "first_seen" if frame_index == 0 else "appeared_in_sample",
                    "track_id": obj["track_id"],
                    "label": obj["label"],
                    "bbox_xyxy": obj["bbox_xyxy"],
                    "frame_index": frame_index,
                    "evidence_type": "sampled_frame_comparison",
                })
            else:
                old = next(
                    item for item in previous
                    if item["track_id"] == obj["track_id"]
                )
                if old["bbox_xyxy"] != obj["bbox_xyxy"]:
                    events.append({
                        "timestamp_seconds": timestamp,
                        "event_type": "bbox_changed",
                        "track_id": obj["track_id"],
                        "label": obj["label"],
                        "previous_bbox_xyxy": old["bbox_xyxy"],
                        "bbox_xyxy": obj["bbox_xyxy"],
                        "frame_index": frame_index,
                        "evidence_type": "sampled_frame_comparison",
                    })

        for index, old in enumerate(previous):
            if index not in used_previous:
                events.append({
                    "timestamp_seconds": timestamp,
                    "event_type": "not_detected_in_sample",
                    "track_id": old["track_id"],
                    "label": old["label"],
                    "previous_bbox_xyxy": old["bbox_xyxy"],
                    "frame_index": frame_index,
                    "evidence_type": "sampled_frame_comparison",
                })
        previous = current

    return sorted(events, key=lambda item: item["timestamp_seconds"])
