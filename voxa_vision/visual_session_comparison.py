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

    for clip in clips:
        job_id = clip.get("job_id")
        evidence = clip.get("evidence") or {}
        visual = evidence.get("visual_analysis")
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
            "object tracking, person recognition, or proof of a shared scene."
        ),
    }
