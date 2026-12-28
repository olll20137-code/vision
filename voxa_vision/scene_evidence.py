"""Create conservative, evidence-backed summaries for temporal video regions.

These are structured collections of observations, not generated scene narratives.
"""
from __future__ import annotations

from typing import Any


def build_scene_evidence_summaries(
    timeline: list[dict[str, Any]],
    context_windows: list[dict[str, Any]],
    *,
    visual_analysis_status: str = "unknown",
) -> list[dict[str, Any]]:
    """Summarize each context window without inferring actions or semantics."""
    summaries: list[dict[str, Any]] = []
    for window in context_windows:
        indices = window.get("timeline_indices")
        if not isinstance(indices, list):
            continue
        selected: list[dict[str, Any]] = []
        for index in indices:
            if isinstance(index, int) and 0 <= index < len(timeline):
                item = timeline[index]
                if isinstance(item, dict):
                    selected.append(item)

        def records(types: set[str]) -> list[dict[str, Any]]:
            result: list[dict[str, Any]] = []
            for item in selected:
                if item.get("evidence_type") not in types:
                    continue
                result.append({
                    "timeline_index": item.get("timeline_index"),
                    "timestamp_seconds": item.get("timestamp_seconds"),
                    "end_seconds": item.get("end_seconds"),
                    "content": item.get("content"),
                    "source": item.get("source"),
                })
            return result

        captions = records({"frame_caption"})
        objects = records({"frame_object_detection"})
        changes = records({"sampled_frame_change"})
        cuts = records({"candidate_scene_cut"})
        speech = records({"asr_segment"})
        subtitles = records({"embedded_subtitle"})
        speakers = records({"diarization_turn"})
        audio_intervals = records({"low_energy_interval"})
        pitch = records({"fundamental_frequency"})

        summaries.append({
            "summary_id": window.get("window_id"),
            "start_seconds": window.get("start_seconds"),
            "end_seconds": window.get("end_seconds"),
            "visual_analysis_status": visual_analysis_status,
            "visual_observations": {
                "frame_captions": captions,
                "object_detections": objects,
                "sampled_frame_changes": changes,
                "candidate_scene_cuts": cuts,
            },
            "audio_observations": {
                "transcript_segments": speech,
                "speaker_turns": speakers,
                "low_energy_intervals": audio_intervals,
                "pitch_measurements": pitch,
            },
            "subtitle_observations": subtitles,
            "evidence_timeline_indices": [
                item.get("timeline_index") for item in selected
            ],
            "truncated": bool(window.get("truncated", False)),
            "omitted_window_count": int(window.get("omitted_window_count", 0) or 0),
            "interpretation_limit": (
                "This is a structured grouping of timestamped source observations, "
                "not a semantic scene description. Temporal co-occurrence does not "
                "prove that speech refers to visible objects or that an action occurred. "
                "No visual observation is present unless a completed frame-analysis "
                "record appears under visual_observations. The visual_analysis_status "
                "field reports whether the visual stage completed for the job."
            ),
        })
    return summaries
