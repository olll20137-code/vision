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
    return " ".join(re.findall(r"[^\\W_]+", value.casefold(), flags=re.UNICODE))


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


def build_visual_observation_candidates(
    clips: list[dict[str, Any]],
    *,
    max_observations: int = 5000,
    max_candidates: int = 500,
) -> dict[str, Any]:
    """Group exact normalized object labels observed in at least two source clips."""
    if max_observations < 1 or max_candidates < 1:
        raise ValueError("Candidate limits must be positive.")

    hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    visual_statuses: list[dict[str, Any]] = []
    total_observations = 0
    truncated = False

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

    return {
        "visual_observation_candidates": candidates,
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
