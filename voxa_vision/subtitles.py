"""Extraction of embedded text subtitle tracks from local media."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .media_probe import MediaProbeError, inspect_media_file


# FFmpeg can convert these text-based subtitle codecs to timestamped SRT.
_TEXT_SUBTITLE_CODECS = {
    "ass", "ssa", "subrip", "srt", "webvtt", "mov_text", "text",
}


@dataclass(frozen=True)
class SubtitleTrack:
    stream_index: int
    codec_name: str | None
    language: str | None
    title: str | None
    status: str
    path: str | None = None
    format: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "stream_index": self.stream_index,
            "codec_name": self.codec_name,
            "language": self.language,
            "title": self.title,
            "status": self.status,
            "path": self.path,
            "format": self.format,
            "error": self.error,
        }


class SubtitleExtractionError(RuntimeError):
    """Raised when subtitle extraction cannot inspect the media."""


def extract_subtitle_tracks(
    media_path: str | Path,
    output_dir: str | Path,
    *,
    timeout_seconds: int = 120,
    max_size_bytes: int = 2_000_000_000,
) -> tuple[SubtitleTrack, ...]:
    """Extract supported embedded text subtitle streams to individual SRT files.

    Bitmap subtitle codecs are reported as unsupported rather than silently
    discarded. A failed individual subtitle conversion does not block audio
    extraction or ASR for the media.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SubtitleExtractionError("ffmpeg is not installed or is not on PATH.")
    try:
        info = inspect_media_file(
            media_path, timeout_seconds=min(timeout_seconds, 60),
            max_size_bytes=max_size_bytes,
        )
    except MediaProbeError as exc:
        raise SubtitleExtractionError(str(exc)) from exc

    destination = Path(output_dir).expanduser()
    try:
        destination.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SubtitleExtractionError(f"Subtitle output directory is not writable: {exc}") from exc

    tracks: list[SubtitleTrack] = []
    for stream in info.streams:
        if stream.codec_type != "subtitle":
            continue
        tags = stream.tags or {}
        language = tags.get("language")
        title = tags.get("title") or tags.get("handler_name")
        codec = (stream.codec_name or "").lower()

        if codec not in _TEXT_SUBTITLE_CODECS:
            tracks.append(SubtitleTrack(
                stream_index=stream.index, codec_name=stream.codec_name,
                language=language, title=title, status="unsupported_codec",
            ))
            continue

        target = destination / f"subtitle_stream_{stream.index}.srt"
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(Path(info.path)), "-map", f"0:{stream.index}",
            "-c:s", "srt", "-f", "srt", str(target),
        ]
        try:
            completed = subprocess.run(
                command, check=False, capture_output=True, text=True,
                timeout=timeout_seconds,
            )
            if completed.returncode != 0:
                detail = completed.stderr.strip()[-800:] or "Unknown FFmpeg subtitle error."
                tracks.append(SubtitleTrack(
                    stream_index=stream.index, codec_name=stream.codec_name,
                    language=language, title=title, status="extraction_failed",
                    error=detail,
                ))
                continue
            if not target.is_file() or target.stat().st_size == 0:
                tracks.append(SubtitleTrack(
                    stream_index=stream.index, codec_name=stream.codec_name,
                    language=language, title=title, status="empty",
                ))
                continue
            tracks.append(SubtitleTrack(
                stream_index=stream.index, codec_name=stream.codec_name,
                language=language, title=title, status="extracted",
                path=str(target.resolve()), format="srt",
            ))
        except subprocess.TimeoutExpired:
            tracks.append(SubtitleTrack(
                stream_index=stream.index, codec_name=stream.codec_name,
                language=language, title=title, status="extraction_failed",
                error="Subtitle extraction timed out.",
            ))
        except OSError as exc:
            tracks.append(SubtitleTrack(
                stream_index=stream.index, codec_name=stream.codec_name,
                language=language, title=title, status="extraction_failed",
                error=str(exc),
            ))
    return tuple(tracks)
