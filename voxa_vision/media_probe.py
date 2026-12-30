"""CPU-friendly inspection of media files already available to Voxa.

This module never downloads media and never accepts remote URLs. Callers must
supply a local file that they are authorized to process.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class MediaProbeError(RuntimeError):
    """Raised when a local media file cannot be inspected safely."""


@dataclass(frozen=True)
class MediaStream:
    index: int
    codec_type: str
    codec_name: str | None
    width: int | None = None
    height: int | None = None
    sample_rate: int | None = None
    channels: int | None = None
    tags: dict[str, str] | None = None
    duration_seconds: float | None = None


@dataclass(frozen=True)
class MediaInfo:
    path: str
    duration_seconds: float | None
    format_name: str | None
    size_bytes: int
    streams: tuple[MediaStream, ...]


def inspect_media_file(
    path: str | Path,
    *,
    timeout_seconds: int = 20,
    max_size_bytes: int = 2_000_000_000,
) -> MediaInfo:
    """Read metadata from an existing local file using ffprobe."""
    executable = shutil.which("ffprobe")
    if executable is None:
        raise MediaProbeError("ffprobe is not installed or is not on PATH.")

    media_path = Path(path).expanduser()
    try:
        stat = media_path.stat()
    except OSError as exc:
        raise MediaProbeError(f"Media file is not accessible: {exc}") from exc

    if not media_path.is_file():
        raise MediaProbeError("Media path must point to a regular file.")
    if stat.st_size <= 0:
        raise MediaProbeError("Media file is empty.")
    if stat.st_size > max_size_bytes:
        raise MediaProbeError("Media file exceeds the configured size limit.")

    command = [
        executable, "-v", "error", "-show_entries",
        "format=duration,format_name,size:"
        "stream=index,codec_type,codec_name,width,height,sample_rate,channels,duration:"
        "stream_tags=language,title,handler_name",
        "-of", "json", str(media_path.resolve()),
    ]
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaProbeError("ffprobe timed out while inspecting the media file.") from exc
    except OSError as exc:
        raise MediaProbeError(f"Could not start ffprobe: {exc}") from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip()[:500] or "Unknown ffprobe error."
        raise MediaProbeError(f"ffprobe could not inspect the file: {detail}")

    try:
        payload: dict[str, Any] = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise MediaProbeError("ffprobe returned invalid JSON.") from exc

    raw_format = payload.get("format") or {}
    duration_raw = raw_format.get("duration")
    try:
        duration = float(duration_raw) if duration_raw is not None else None
    except (TypeError, ValueError):
        duration = None

    def _is_positive_number(value: Any) -> bool:
        try:
            return float(value) > 0
        except (TypeError, ValueError):
            return False

    streams: list[MediaStream] = []
    for raw in payload.get("streams") or []:
        if not isinstance(raw, dict):
            continue
        try:
            index = int(raw["index"])
            codec_type = str(raw["codec_type"])
        except (KeyError, TypeError, ValueError):
            continue

        def optional_int(key: str) -> int | None:
            value = raw.get(key)
            try:
                return int(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        raw_tags = raw.get("tags") or {}
        tags = {
            str(key).lower(): str(value)
            for key, value in raw_tags.items()
            if key in {"language", "title", "handler_name"} and value is not None
        } if isinstance(raw_tags, dict) else None
        streams.append(MediaStream(
            index=index,
            codec_type=codec_type,
            codec_name=raw.get("codec_name"),
            width=optional_int("width"),
            height=optional_int("height"),
            sample_rate=optional_int("sample_rate"),
            channels=optional_int("channels"),
            duration_seconds=(
                float(raw["duration"]) if raw.get("duration") is not None
                and _is_positive_number(raw.get("duration")) else None
            ),
            tags=tags or None,
        ))

    return MediaInfo(
        path=str(media_path.resolve()),
        duration_seconds=duration,
        format_name=raw_format.get("format_name"),
        size_bytes=stat.st_size,
        streams=tuple(streams),
    )
