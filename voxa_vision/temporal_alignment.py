"""Conservative timestamp-based links between audio and video evidence.

A temporal link means only that two observations overlap or occur near each
other in media time. It does not establish semantic relevance or causation.
"""
from __future__ import annotations

from typing import Any


_AUDIO_TYPES = {
    "asr_segment", "diarization_turn", "low_energy_interval",
    "fundamental_frequency",
}
_VIDEO_TYPES = {
    "frame_caption", "frame_object_detection", "sampled_frame_change",
    "candidate_scene_cut",
}


def build_cross_modal_temporal_links(
    timeline: list[dict[str, Any]],
    *,
    max_gap_seconds: float = 0.0,
) -> list[dict[str, Any]]:
    """Link audio/video evidence whose timestamp intervals overlap or are nearby."""
    if max_gap_seconds < 0:
        raise ValueError("max_gap_seconds must not be negative.")

    audio = [item for item in timeline if item.get("evidence_type") in _AUDIO_TYPES]
    video = [item for item in timeline if item.get("evidence_type") in _VIDEO_TYPES]
    links: list[dict[str, Any]] = []

    for audio_item in audio:
        try:
            a_start = float(audio_item["timestamp_seconds"])
            a_end = float(audio_item.get("end_seconds", a_start))
        except (KeyError, TypeError, ValueError):
            continue
        for video_item in video:
            try:
                v_start = float(video_item["timestamp_seconds"])
                v_end = float(video_item.get("end_seconds", v_start))
            except (KeyError, TypeError, ValueError):
                continue

            overlap_start = max(a_start, v_start)
            overlap_end = min(a_end, v_end)
            gap = max(0.0, overlap_start - overlap_end)
            if overlap_end < overlap_start and gap > max_gap_seconds:
                continue

            links.append({
                "audio_timeline_index": audio_item.get("timeline_index"),
                "video_timeline_index": video_item.get("timeline_index"),
                "audio_evidence_type": audio_item.get("evidence_type"),
                "video_evidence_type": video_item.get("evidence_type"),
                "relation": "temporal_overlap" if overlap_end >= overlap_start else "near_in_time",
                "overlap_start_seconds": round(overlap_start, 4) if overlap_end >= overlap_start else None,
                "overlap_end_seconds": round(overlap_end, 4) if overlap_end >= overlap_start else None,
                "gap_seconds": round(gap, 4),
            })

    return sorted(
        links,
        key=lambda item: (
            item["audio_timeline_index"] if item["audio_timeline_index"] is not None else -1,
            item["video_timeline_index"] if item["video_timeline_index"] is not None else -1,
        ),
    )
