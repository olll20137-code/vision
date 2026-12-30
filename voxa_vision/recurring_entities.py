"""Conservative links for repeated observations across scene-evidence windows.

Links reuse recording-local heuristic object tracks and diarization speaker labels.
They do not identify real-world entities or infer semantic references.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any


def build_recurring_entity_links(
    scene_summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Link exact object track IDs and speaker IDs seen in multiple summaries."""
    object_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    speaker_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_object_evidence: set[tuple[str, Any]] = set()
    seen_speaker_evidence: set[tuple[str, Any]] = set()

    for summary in scene_summaries:
        summary_id = summary.get("summary_id")
        if not isinstance(summary_id, str) or not summary_id:
            continue

        seen_objects: set[str] = set()
        for record in (summary.get("visual_observations") or {}).get(
            "sampled_frame_changes", []
        ):
            event = record.get("content") or {}
            track_id = event.get("track_id")
            if not isinstance(track_id, str) or not track_id or track_id in seen_objects:
                continue
            seen_objects.add(track_id)
            evidence_key = (track_id, record.get("timeline_index"))
            if evidence_key in seen_object_evidence:
                continue
            seen_object_evidence.add(evidence_key)
            object_hits[track_id].append({
                "summary_id": summary_id,
                "timestamp_seconds": record.get("timestamp_seconds"),
                "event_type": event.get("event_type"),
                "label": event.get("label"),
                "timeline_index": record.get("timeline_index"),
            })

        seen_speakers: set[str] = set()
        for record in (summary.get("audio_observations") or {}).get(
            "speaker_turns", []
        ):
            turn = record.get("content") or {}
            speaker_id = turn.get("speaker_id")
            if not isinstance(speaker_id, str) or not speaker_id or speaker_id in seen_speakers:
                continue
            seen_speakers.add(speaker_id)
            source = record.get("source") or {}
            source_turn = source.get("turn_index", record.get("timeline_index"))
            evidence_key = (speaker_id, source_turn)
            if evidence_key in seen_speaker_evidence:
                continue
            seen_speaker_evidence.add(evidence_key)
            speaker_hits[speaker_id].append({
                "summary_id": summary_id,
                "timestamp_seconds": record.get("timestamp_seconds"),
                "timeline_index": record.get("timeline_index"),
                "turn_index": source.get("turn_index"),
            })

    links: list[dict[str, Any]] = []
    for track_id, hits in object_hits.items():
        summaries = list(dict.fromkeys(hit["summary_id"] for hit in hits))
        if len(summaries) < 2:
            continue
        labels = list(dict.fromkeys(
            hit["label"] for hit in hits if isinstance(hit.get("label"), str)
        ))
        links.append({
            "link_id": f"object:{track_id}",
            "entity_type": "visual_object_track",
            "entity_key": track_id,
            "label": labels[0] if len(labels) == 1 else None,
            "summary_ids": summaries,
            "observations": hits,
            "identity_status": "heuristic_track_within_recording",
            "evidence_type": "reused_sampled_frame_track_id",
            "interpretation_limit": (
                "The link reuses a heuristic track ID created from adjacent sampled "
                "frames. It is not a verified real-world identity and does not prove "
                "continuous presence between observations."
            ),
        })

    for speaker_id, hits in speaker_hits.items():
        summaries = list(dict.fromkeys(hit["summary_id"] for hit in hits))
        if len(summaries) < 2:
            continue
        links.append({
            "link_id": f"speaker:{speaker_id}",
            "entity_type": "diarization_speaker_label",
            "entity_key": speaker_id,
            "summary_ids": summaries,
            "observations": hits,
            "identity_status": "recording_local_label_only",
            "evidence_type": "reused_diarization_speaker_id",
            "interpretation_limit": (
                "The speaker ID is a diarization label within this recording only. "
                "It does not identify a real person or establish identity across files."
            ),
        })

    return sorted(links, key=lambda item: (
        item["observations"][0].get("timestamp_seconds", 0.0) or 0.0,
        item["entity_type"],
        item["entity_key"],
    ))
