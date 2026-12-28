"""Group sampled-frame object observations into auditable temporal sequences.

A sequence is an evidence bundle for one heuristic track ID. It is not an
action label, identity claim, or proof of continuous presence between frames.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any


_OBSERVED_EVENT_TYPES = {"first_seen", "appeared_in_sample", "bbox_changed"}


def build_visual_object_sequences(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate per-track sampled observations and missed detections."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        track_id = event.get("track_id")
        event_type = event.get("event_type")
        if not isinstance(track_id, str) or not track_id:
            continue
        if event_type not in _OBSERVED_EVENT_TYPES | {"not_detected_in_sample"}:
            continue
        try:
            timestamp = float(event["timestamp_seconds"])
        except (KeyError, TypeError, ValueError):
            continue
        if timestamp < 0:
            continue
        grouped[track_id].append({**event, "timestamp_seconds": timestamp})

    sequences: list[dict[str, Any]] = []
    for track_id, track_events in grouped.items():
        track_events.sort(key=lambda item: item["timestamp_seconds"])
        observations = [
            item for item in track_events
            if item["event_type"] in _OBSERVED_EVENT_TYPES
        ]
        if not observations:
            continue
        first, last = observations[0], observations[-1]
        sequences.append({
            "sequence_id": track_id,
            "sequence_type": "sampled_object_observation",
            "label": first.get("label", "unknown"),
            "start_seconds": first["timestamp_seconds"],
            "last_observed_seconds": last["timestamp_seconds"],
            "end_seconds": track_events[-1]["timestamp_seconds"],
            "observation_count": len(observations),
            "bbox_change_count": sum(
                item["event_type"] == "bbox_changed" for item in observations
            ),
            "not_detected_sample_count": sum(
                item["event_type"] == "not_detected_in_sample"
                for item in track_events
            ),
            "frame_indices": sorted({
                item["frame_index"] for item in track_events
                if isinstance(item.get("frame_index"), int)
            }),
            "events": track_events,
            "evidence_type": "sampled_frame_sequence",
            "interpretation_limit": (
                "A heuristic grouping of sampled detections only; it does not "
                "identify an action or prove continuous presence/movement."
            ),
        })

    return sorted(
        sequences,
        key=lambda item: (item["start_seconds"], item["sequence_id"]),
    )
