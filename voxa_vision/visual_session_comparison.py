"""Conservative cross-clip indexing of sampled visual object observations.

Matching object labels are category-level retrieval candidates only. They do not
identify the same physical object or person across independent recordings.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any


def _normalized_label(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))


def _valid_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        box = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(item) for item in box):
        return None
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box



def _caption_tokens(value: Any) -> set[str]:
    if not isinstance(value, str):
        return set()
    return set(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))


def _build_scene_caption_candidates(frames: list[dict[str, Any]], *, min_jaccard: float = 0.5, max_candidates: int = 500) -> list[dict[str, Any]]:
    """Find lexical caption-overlap hints across different source clips."""
    candidates: list[dict[str, Any]] = []
    for left_index, left in enumerate(frames):
        left_tokens = left["caption_tokens"]
        if len(left_tokens) < 4:
            continue
        for right in frames[left_index + 1:]:
            if left["job_id"] == right["job_id"]:
                continue
            right_tokens = right["caption_tokens"]
            if len(right_tokens) < 4:
                continue
            shared = left_tokens & right_tokens
            if len(shared) < 3:
                continue
            union = left_tokens | right_tokens
            similarity = len(shared) / len(union) if union else 0.0
            if similarity < min_jaccard:
                continue
            candidates.append({
                "similarity": round(similarity, 4),
                "shared_terms": sorted(shared),
                "observations": [
                    {key: value for key, value in left.items() if key != "caption_tokens"},
                    {key: value for key, value in right.items() if key != "caption_tokens"},
                ],
                "match_type": "lexical_scene_caption_overlap_candidate",
                "interpretation_limit": (
                    "The frame captions share words. This is a lexical retrieval hint, "
                    "not proof that the frames depict the same scene, event, place, or "
                    "people. Review the original sampled frames and surrounding evidence."
                ),
            })
            if len(candidates) >= max_candidates:
                return candidates
    candidates.sort(key=lambda item: -item["similarity"])
    return candidates

def _attach_temporal_context(
    observations: list[dict[str, Any]],
    timeline: list[dict[str, Any]],
    *,
    radius_seconds: float = 3.0,
    max_items: int = 12,
) -> None:
    """Attach nearby audio/text records without asserting semantic relevance."""
    for observation in observations:
        try:
            frame_time = float(observation["timestamp_seconds"])
        except (KeyError, TypeError, ValueError):
            observation["temporal_context"] = []
            observation["temporal_context_truncated"] = False
            continue
        nearby = []
        for item in timeline:
            if not isinstance(item, dict) or item.get("modality") not in {"audio", "text"}:
                continue
            try:
                start = float(item["timestamp_seconds"])
                end = float(item.get("end_seconds", start))
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(start) or not math.isfinite(end) or end < start:
                continue
            if end < frame_time - radius_seconds or start > frame_time + radius_seconds:
                continue
            distance = 0.0 if start <= frame_time <= end else min(abs(frame_time - start), abs(frame_time - end))
            nearby.append((distance, {
                "timeline_index": item.get("timeline_index"),
                "evidence_type": item.get("evidence_type"),
                "modality": item.get("modality"),
                "timestamp_seconds": start,
                "end_seconds": end,
                "timestamp_delta_seconds": round(start - frame_time, 4),
                "content": item.get("content"),
                "source": item.get("source"),
            }))
        nearby.sort(key=lambda pair: (pair[0], pair[1]["timestamp_seconds"]))
        observation["temporal_context"] = [item for _, item in nearby[:max_items]]
        observation["temporal_context_truncated"] = len(nearby) > max_items


def build_visual_observation_candidates(
    clips: list[dict[str, Any]],
    *,
    max_observations: int = 5000,
    max_candidates: int = 500,
    max_caption_frames: int = 1000,
) -> dict[str, Any]:
    """Group exact normalized object labels observed in at least two source clips."""
    if max_observations < 1 or max_candidates < 1 or max_caption_frames < 1:
        raise ValueError("Candidate limits must be positive.")

    hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    visual_statuses: list[dict[str, Any]] = []
    caption_frames: list[dict[str, Any]] = []
    total_observations = 0
    truncated = False
    caption_frames_truncated = False
    timelines_by_job: dict[Any, list[dict[str, Any]]] = {}

    for clip in clips:
        job_id = clip.get("job_id")
        evidence = clip.get("evidence") or {}
        visual = evidence.get("visual_analysis")
        timeline = evidence.get("evidence_timeline") or []
        timelines_by_job[job_id] = timeline if isinstance(timeline, list) else []
        status = evidence.get("visual_analysis_status")
        if isinstance(visual, dict):
            status = visual.get("status", status or "unknown")
            frames = visual.get("frame_results") or []
        else:
            frames = []
            status = status or "not_started"
        visual_statuses.append({"job_id": job_id, "status": status})

        for frame_index, frame in enumerate(frames):
            if not isinstance(frame, dict) or frame.get("status") != "completed":
                continue
            try:
                timestamp = float(frame.get("timestamp_seconds"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(timestamp) or timestamp < 0:
                continue
            caption = frame.get("caption")
            caption_tokens = _caption_tokens(caption)
            if len(caption_tokens) >= 4 and len(caption_frames) < max_caption_frames:
                caption_frames.append({
                    "job_id": job_id,
                    "platform": clip.get("platform"),
                    "timestamp_seconds": timestamp,
                    "frame_index": frame_index,
                    "caption": caption,
                    "caption_tokens": caption_tokens,
                    "timestamp_scope": "source_clip_local",
                    "evidence_type": "sampled_frame_caption",
                })
            elif len(caption_tokens) >= 4:
                caption_frames_truncated = True
            objects = frame.get("objects") or []
            for object_index, obj in enumerate(objects):
                if not isinstance(obj, dict):
                    continue
                label = obj.get("label")
                normalized = _normalized_label(label)
                if not normalized:
                    continue
                if total_observations >= max_observations:
                    truncated = True
                    break
                total_observations += 1
                hits[normalized].append({
                    "job_id": job_id,
                    "platform": clip.get("platform"),
                    "timestamp_seconds": timestamp,
                    "frame_index": frame_index,
                    "object_index": object_index,
                    "label": label.strip(),
                    "bbox_xyxy": _valid_bbox(obj.get("bbox_xyxy")),
                    "caption": frame.get("caption"),
                    "timestamp_scope": "source_clip_local",
                    "evidence_type": "sampled_frame_object_detection",
                })
            if truncated:
                break
        if truncated:
            break

    candidates = []
    for normalized, observations in hits.items():
        distinct_jobs = list(dict.fromkeys(item["job_id"] for item in observations))
        if len(distinct_jobs) < 2:
            continue
        candidates.append({
            "normalized_label": normalized,
            "display_label": observations[0]["label"],
            "clip_count": len(distinct_jobs),
            "observation_count": len(observations),
            "observations": observations,
            "match_type": "same_normalized_object_label_across_clips",
            "identity_status": "category_match_only",
            "interpretation_limit": (
                "The detector assigned the same normalized category label in separate "
                "clips. This does not establish that observations show the same physical "
                "object or person, nor that the scenes are related. Review the original "
                "frames and surrounding clip evidence."
            ),
        })
    candidates.sort(key=lambda item: (
        -item["clip_count"], -item["observation_count"], item["normalized_label"]
    ))
    omitted_candidates = max(0, len(candidates) - max_candidates)
    candidates = candidates[:max_candidates]

    caption_candidates = _build_scene_caption_candidates(caption_frames)
    for candidate in candidates:
        for observation in candidate["observations"]:
            _attach_temporal_context(observation, timelines_by_job.get(observation.get("job_id"), []))
    for candidate in caption_candidates:
        for observation in candidate["observations"]:
            _attach_temporal_context(observation, timelines_by_job.get(observation.get("job_id"), []))
    return {
        "visual_observation_candidates": candidates,
        "scene_caption_candidates": caption_candidates,
        "scene_caption_candidate_count": len(caption_candidates),
        "scene_caption_observations_truncated": caption_frames_truncated,
        "visual_observation_count": total_observations,
        "visual_candidate_count": len(candidates),
        "visual_candidate_omitted_count": omitted_candidates,
        "visual_observations_truncated": truncated,
        "visual_clip_statuses": visual_statuses,
        "comparison_policy": (
            "Only successfully analyzed sampled frames and their detected objects are "
            "indexed. Matching labels are category-level retrieval hints, not cross-clip "
            "object tracking, person recognition, or proof of a shared scene. Nearby "
            "audio/text records are timestamp context only and do not establish what "
            "a speaker refers to or whether an observed person is speaking."
        ),
    }
