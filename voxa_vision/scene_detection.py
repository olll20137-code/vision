"""Detect candidate scene cuts with FFmpeg's frame-difference heuristic.

These are edit/shot-boundary candidates, not semantic event or action labels.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\\.[0-9]+)?)")


def detect_scene_changes(
    media_path: str | Path,
    *,
    threshold: float = 0.35,
    max_events: int = 500,
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    """Return timestamped candidate cuts from FFmpeg's scene score filter."""
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be greater than 0 and at most 1.")
    if not 1 <= max_events <= 5000:
        raise ValueError("max_events must be between 1 and 5000.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {
            "status": "unavailable", "backend": "ffmpeg_scene_filter",
            "threshold": threshold, "events": [], "error": "ffmpeg is not installed.",
        }
    path = Path(media_path).expanduser()
    if not path.is_file():
        return {
            "status": "failed", "backend": "ffmpeg_scene_filter",
            "threshold": threshold, "events": [], "error": "Media file does not exist.",
        }
    expression = f"select='gt(scene,{threshold:.4f})',showinfo"
    command = [
        ffmpeg, "-hide_banner", "-nostats", "-i", str(path),
        "-vf", expression, "-an", "-sn", "-dn", "-vsync", "vfr",
        "-f", "null", "-",
    ]
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "failed", "backend": "ffmpeg_scene_filter",
            "threshold": threshold, "events": [], "error": "Scene detection timed out.",
        }
    except OSError as exc:
        return {
            "status": "failed", "backend": "ffmpeg_scene_filter",
            "threshold": threshold, "events": [], "error": str(exc)[:500],
        }
    if completed.returncode != 0:
        return {
            "status": "failed", "backend": "ffmpeg_scene_filter",
            "threshold": threshold, "events": [],
            "error": (completed.stderr or "FFmpeg scene detection failed.")[-1000:],
        }

    timestamps: list[float] = []
    for match in _PTS_RE.finditer(completed.stderr or ""):
        timestamp = float(match.group(1))
        if timestamp < 0:
            continue
        if timestamps and timestamp <= timestamps[-1]:
            continue
        timestamps.append(timestamp)
        if len(timestamps) >= max_events:
            break
    events = [
        {
            "timestamp_seconds": round(timestamp, 4),
            "event_type": "candidate_scene_cut",
            "evidence_type": "ffmpeg_scene_score",
            "threshold": threshold,
            "interpretation_limit": (
                "A visual-difference threshold crossing may indicate an edit or "
                "large frame change; it is not a semantic event or action label."
            ),
        }
        for timestamp in timestamps
    ]
    return {
        "status": "completed", "backend": "ffmpeg_scene_filter",
        "threshold": threshold, "events": events,
        "truncated": len(timestamps) >= max_events,
    }
