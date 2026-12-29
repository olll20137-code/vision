"""Build a timestamp-sorted, modality-aware evidence timeline.

The timeline aligns records by media timestamps only. It does not infer that
simultaneous speech and visual observations are semantically related.
"""
from __future__ import annotations

from typing import Any


def build_evidence_timeline(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect transcript, subtitle, diarization, visual, and acoustic evidence."""
    items: list[dict[str, Any]] = []

    def add(
        start: Any,
        end: Any,
        modality: str,
        evidence_type: str,
        content: Any,
        source: dict[str, Any],
    ) -> None:
        try:
            start_value = float(start)
            end_value = float(end) if end is not None else start_value
        except (TypeError, ValueError):
            return
        if start_value < 0 or end_value < start_value:
            return
        items.append({
            "timestamp_seconds": round(start_value, 4),
            "end_seconds": round(end_value, 4),
            "modality": modality,
            "evidence_type": evidence_type,
            "content": content,
            "source": source,
        })

    transcript = analysis.get("transcript") or {}
    segments = transcript.get("segments") or []
    attributions = analysis.get("speaker_attributions") or []
    for index, segment in enumerate(segments):
        attribution = attributions[index] if index < len(attributions) else None
        content = {"text": segment.get("text", "")}
        if attribution:
            content["speaker_attribution"] = attribution
        add(
            segment.get("start_seconds"), segment.get("end_seconds"),
            "audio", "asr_segment", content,
            {"segment_index": index, "language": transcript.get("language")},
        )

    for track in analysis.get("subtitle_tracks") or []:
        for cue in track.get("segments") or []:
            add(
                cue.get("start_seconds"), cue.get("end_seconds"),
                "text", "embedded_subtitle", {"text": cue.get("text", "")},
                {"stream_index": track.get("stream_index"), "language": track.get("language"), "cue_index": cue.get("cue_index")},
            )

    diarization = analysis.get("diarization") or {}
    for index, turn in enumerate(diarization.get("turns") or []):
        add(
            turn.get("start_seconds"), turn.get("end_seconds"),
            "audio", "diarization_turn", {"speaker_id": turn.get("speaker_id")},
            {"turn_index": index, "backend": diarization.get("backend")},
        )

    visual = analysis.get("visual_analysis") or {}
    for index, frame in enumerate(visual.get("frame_results") or []):
        if frame.get("status") != "completed":
            continue
        caption = frame.get("caption")
        if caption:
            add(
                frame.get("timestamp_seconds"), frame.get("timestamp_seconds"),
                "video", "frame_caption", {"caption": caption},
                {"frame_index": index, "image_path": frame.get("image_path"), "model": visual.get("model")},
            )
        for object_index, detected in enumerate(frame.get("objects") or []):
            add(
                frame.get("timestamp_seconds"), frame.get("timestamp_seconds"),
                "video", "frame_object_detection", detected,
                {"frame_index": index, "object_index": object_index, "image_path": frame.get("image_path"), "model": visual.get("model")},
            )

    screen_text = analysis.get("screen_text_ocr") or {}
    for index, frame in enumerate(screen_text.get("frame_results") or []):
        if frame.get("status") != "completed" or not frame.get("text"):
            continue
        add(
            frame.get("timestamp_seconds"), frame.get("timestamp_seconds"),
            "text", "on_screen_text_ocr",
            {"text": frame.get("text"), "mean_confidence": frame.get("mean_confidence")},
            {"frame_index": frame.get("frame_index"), "backend": screen_text.get("backend"),
             "languages": screen_text.get("languages")},
        )

    for index, event in enumerate(analysis.get("visual_change_events") or []):
        add(
            event.get("timestamp_seconds"), event.get("timestamp_seconds"),
            "video", "sampled_frame_change", event,
            {"event_index": index, "evidence_type": event.get("evidence_type")},
        )

    scene_detection = analysis.get("scene_detection") or {}
    for index, event in enumerate(scene_detection.get("events") or []):
        add(
            event.get("timestamp_seconds"), event.get("timestamp_seconds"),
            "video", "candidate_scene_cut", event,
            {"event_index": index, "backend": scene_detection.get("backend")},
        )

    acoustics = analysis.get("acoustic_features") or {}
    for index, pause in enumerate(acoustics.get("pauses") or []):
        add(
            pause.get("start_seconds"), pause.get("end_seconds"),
            "audio", "low_energy_interval",
            {"duration_seconds": pause.get("duration_seconds")},
            {"pause_index": index, "threshold_dbfs": acoustics.get("silence_threshold_dbfs")},
        )

    prosody = analysis.get("prosody_features") or {}
    for index, point in enumerate(prosody.get("pitch_track") or []):
        add(
            point.get("timestamp_seconds"), point.get("timestamp_seconds"),
            "audio", "fundamental_frequency",
            {"f0_hz": point.get("f0_hz"), "periodicity": point.get("periodicity")},
            {"pitch_point_index": index, "model": "normalized_autocorrelation"},
        )

    items.sort(key=lambda item: (
        item["timestamp_seconds"], item["end_seconds"],
        item["modality"], item["evidence_type"],
    ))
    for index, item in enumerate(items):
        item["timeline_index"] = index
    return items
