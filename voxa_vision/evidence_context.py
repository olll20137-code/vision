"""Build bounded temporal context windows around sampled visual changes.

Windows collect nearby evidence by timestamp only. They do not assert that
co-occurring audio and video evidence is semantically related.
"""
from __future__ import annotations

import math
from typing import Any


ANCHOR_TYPES = {"candidate_scene_cut", "sampled_frame_change"}


def build_evidence_context_windows(
    timeline: list[dict[str, Any]],
    *,
    before_seconds: float = 5.0,
    after_seconds: float = 5.0,
    max_windows: int = 200,
    duration_seconds: float | None = None,
) -> list[dict[str, Any]]:
    """Group timeline evidence into merged windows around visual-change anchors."""
    if not math.isfinite(before_seconds) or before_seconds < 0:
        raise ValueError("before_seconds must be finite and non-negative.")
    if not math.isfinite(after_seconds) or after_seconds < 0:
        raise ValueError("after_seconds must be finite and non-negative.")
    if duration_seconds is not None and (
        not math.isfinite(duration_seconds) or duration_seconds <= 0
    ):
        raise ValueError("duration_seconds must be finite and greater than zero.")
    if not 1 <= max_windows <= 2000:
        raise ValueError("max_windows must be between 1 and 2000.")

    anchors: list[dict[str, Any]] = []
    for position, item in enumerate(timeline):
        if not isinstance(item, dict) or item.get("evidence_type") not in ANCHOR_TYPES:
            continue
        try:
            timestamp = float(item["timestamp_seconds"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(timestamp) or timestamp < 0:
            continue
        if duration_seconds is not None and timestamp > duration_seconds:
            continue
        anchors.append({
            "timeline_index": item.get("timeline_index", position),
            "evidence_type": item["evidence_type"],
            "timestamp_seconds": timestamp,
            "window_start_seconds": max(0.0, timestamp - before_seconds),
            "window_end_seconds": min(
                timestamp + after_seconds, duration_seconds
            ) if duration_seconds is not None else timestamp + after_seconds,
        })

    anchors.sort(key=lambda anchor: (
        anchor["window_start_seconds"], anchor["window_end_seconds"],
        anchor["timestamp_seconds"],
    ))
    merged: list[dict[str, Any]] = []
    for anchor in anchors:
        if merged and anchor["window_start_seconds"] <= merged[-1]["window_end_seconds"]:
            current = merged[-1]
            current["window_end_seconds"] = max(
                current["window_end_seconds"], anchor["window_end_seconds"],
            )
            current["anchors"].append(anchor)
        else:
            merged.append({
                "window_start_seconds": anchor["window_start_seconds"],
                "window_end_seconds": anchor["window_end_seconds"],
                "anchors": [anchor],
            })

    windows: list[dict[str, Any]] = []
    omitted_window_count = max(0, len(merged) - max_windows)
    for index, group in enumerate(merged[:max_windows]):
        start = group["window_start_seconds"]
        end = group["window_end_seconds"]
        evidence_indices: list[int | str] = []
        modalities: set[str] = set()
        evidence_types: set[str] = set()
        for position, item in enumerate(timeline):
            if not isinstance(item, dict):
                continue
            try:
                item_start = float(item["timestamp_seconds"])
                item_end = float(item.get("end_seconds", item_start))
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(item_start) or not math.isfinite(item_end):
                continue
            if item_start < 0 or item_end < item_start:
                continue
            if item_start <= end and item_end >= start:
                evidence_indices.append(item.get("timeline_index", position))
                if isinstance(item.get("modality"), str):
                    modalities.add(item["modality"])
                if isinstance(item.get("evidence_type"), str):
                    evidence_types.add(item["evidence_type"])

        windows.append({
            "window_id": f"context_{index + 1:04d}",
            "start_seconds": round(start, 4),
            "end_seconds": round(end, 4),
            "anchors": group["anchors"],
            "timeline_indices": evidence_indices,
            "modalities": sorted(modalities),
            "evidence_types": sorted(evidence_types),
            "truncated": omitted_window_count > 0 and index == max_windows - 1,
            "omitted_window_count": (
                omitted_window_count if index == max_windows - 1 else 0
            ),
            "interpretation_limit": (
                "Evidence is grouped by timestamp proximity only. Co-occurrence "
                "does not establish semantic relevance, interaction, or causation."
            ),
        })
    return windows
