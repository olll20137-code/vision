"""Extraction of embedded text subtitle tracks from local media."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .media_probe import MediaProbeError, inspect_media_file


_TEXT_SUBTITLE_CODECS = {
    "ass", "ssa", "subrip", "srt", "webvtt", "mov_text", "text",
}
_TIMESTAMP = re.compile(
    r"^(?P<sh>\\d{1,}):(?P<sm>\\d{2}):(?P<ss>\\d{2})[,.](?P<sms>\\d{3})"
    r"\\s*-->\\s*"
    r"(?P<eh>\\d{1,}):(?P<em>\\d{2}):(?P<es>\\d{2})[,.](?P<ems>\\d{3})"
    r"(?:\\s+.*)?$"
)


@dataclass(frozen=True)
class SubtitleSegment:
    cue_index: int
    start_seconds: float
    end_seconds: float
    text: str

    def to_dict(self) -> dict[str, object]:
        return {
            "cue_index": self.cue_index,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "text": self.text,
        }


def _timestamp_seconds(match: re.Match[str], prefix: str) -> float:
    hours = int(match.group(f"{prefix}h"))
    minutes = int(match.group(f"{prefix}m"))
    seconds = int(match.group(f"{prefix}s"))
    milliseconds = int(match.group(f"{prefix}ms"))
    if minutes > 59 or seconds > 59:
        raise ValueError("Subtitle timestamp contains an invalid minute or second value.")
    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000.0


def parse_srt(content: str) -> tuple[SubtitleSegment, ...]:
    """Parse SRT cues into independent timestamped subtitle segments.

    Handles UTF-8 BOM, CRLF, multiline cue text, and optional cue numbering.
    Malformed or empty cues are skipped; valid cues retain source order.
    """
    normalized = content.lstrip("\\ufeff").replace("\\r\\n", "\\n").replace("\\r", "\\n")
    segments: list[SubtitleSegment] = []
    for block in re.split(r"\\n\\s*\\n", normalized.strip()):
        lines = [line.strip("\\ufeff") for line in block.split("\\n")]
        timestamp_position = next(
            (i for i, line in enumerate(lines) if _TIMESTAMP.match(line.strip())),
            None,
        )
        if timestamp_position is None:
            continue
        match = _TIMESTAMP.match(lines[timestamp_position].strip())
        if match is None:
            continue
        try:
            start = _timestamp_seconds(match, "s")
            end = _timestamp_seconds(match, "e")
        except ValueError:
            continue
        cue_text = "\\n".join(line.rstrip() for line in lines[timestamp_position + 1:]).strip()
        if not cue_text or end < start:
            continue
        segments.append(SubtitleSegment(
            cue_index=len(segments) + 1,
            start_seconds=start,
            end_seconds=end,
            text=cue_text,
        ))
    return tuple(segments)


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
    segments: tuple[SubtitleSegment, ...] = ()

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
            "segments": [segment.to_dict() for segment in self.segments],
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
    """Extract supported embedded text subtitle streams to individual SRT files."""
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
            segments = parse_srt(target.read_text(encoding="utf-8-sig"))
            tracks.append(SubtitleTrack(
                stream_index=stream.index, codec_name=stream.codec_name,
                language=language, title=title, status="extracted",
                path=str(target.resolve()), format="srt", segments=segments,
            ))
        except subprocess.TimeoutExpired:
            tracks.append(SubtitleTrack(
                stream_index=stream.index, codec_name=stream.codec_name,
                language=language, title=title, status="extraction_failed",
                error="Subtitle extraction timed out.",
            ))
        except (OSError, UnicodeError) as exc:
            tracks.append(SubtitleTrack(
                stream_index=stream.index, codec_name=stream.codec_name,
                language=language, title=title, status="extraction_failed",
                error=str(exc),
            ))
    return tuple(tracks)
