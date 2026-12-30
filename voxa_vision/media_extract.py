"""Bounded CPU-friendly extraction of frames, audio, and embedded subtitles."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .media_probe import MediaProbeError, inspect_media_file
from .subtitles import SubtitleTrack, extract_subtitle_tracks


class MediaExtractionError(RuntimeError):
    """Raised when media extraction cannot be completed safely."""


@dataclass(frozen=True)
class ExtractedFrame:
    timestamp_seconds: float
    path: str


@dataclass(frozen=True)
class ExtractionResult:
    frames: tuple[ExtractedFrame, ...]
    audio_path: str | None
    subtitles: tuple[SubtitleTrack, ...] = ()
    duration_seconds: float | None = None


def _validate_tools() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise MediaExtractionError("Both ffmpeg and ffprobe must be installed.")
    return ffmpeg, ffprobe


def _run(command: list[str], timeout_seconds: int) -> None:
    try:
        result = subprocess.run(
            command, check=False, capture_output=True, text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaExtractionError("Media extraction timed out.") from exc
    except OSError as exc:
        raise MediaExtractionError(f"Could not start FFmpeg: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip()[-1000:] or "Unknown FFmpeg error."
        raise MediaExtractionError(f"FFmpeg extraction failed: {detail}")


def extract_media(
    path: str | Path,
    output_dir: str | Path,
    *,
    frame_interval_seconds: float = 10.0,
    max_frames: int = 120,
    extract_audio: bool = True,
    extract_subtitles: bool = True,
    timeout_seconds: int = 300,
    max_size_bytes: int = 2_000_000_000,
    scene_change_timestamps: list[float] | None = None,
) -> ExtractionResult:
    """Extract sampled JPEG frames, optional WAV audio, and embedded subtitles.

    Subtitle tracks remain separate from ASR output and preserve stream
    metadata and source paths. Unsupported subtitle codecs are reported.
    """
    if frame_interval_seconds <= 0:
        raise MediaExtractionError("frame_interval_seconds must be greater than zero.")
    if not 1 <= max_frames <= 500:
        raise MediaExtractionError("max_frames must be between 1 and 500.")

    ffmpeg, _ = _validate_tools()
    media_path = Path(path).expanduser()
    try:
        info = inspect_media_file(
            media_path, timeout_seconds=min(timeout_seconds, 60),
            max_size_bytes=max_size_bytes,
        )
    except MediaProbeError as exc:
        raise MediaExtractionError(str(exc)) from exc
    if info.duration_seconds is None or info.duration_seconds <= 0:
        raise MediaExtractionError("Media duration is unavailable or invalid.")

    destination = Path(output_dir).expanduser()
    try:
        destination.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise MediaExtractionError(f"Output directory is not writable: {exc}") from exc

    video_streams = [s for s in info.streams if s.codec_type == "video"]
    audio_streams = [s for s in info.streams if s.codec_type == "audio"]
    if not video_streams and not (extract_audio and audio_streams):
        raise MediaExtractionError("No supported video or audio stream was found.")

    frames: list[ExtractedFrame] = []
    if video_streams:
        # Container duration may be longer than the video stream (for example,
        # when an audio track has trailing silence). Never seek video frames
        # beyond the video stream duration.
        video_duration = video_streams[0].duration_seconds or info.duration_seconds
        # Avoid seeking at the exact stream boundary: containers can report a
        # duration slightly beyond the last decodable video frame.
        frame_time_limit = max(0.0, video_duration - min(0.5, video_duration * 0.05))
        # Keep a baseline distributed across the entire clip, then use the
        # remaining budget for samples around candidate scene cuts.
        valid_cuts: list[float] = []
        for cut in scene_change_timestamps or []:
            try:
                cut_value = float(cut)
            except (TypeError, ValueError):
                continue
            if 0.0 <= cut_value <= frame_time_limit:
                valid_cuts.append(cut_value)

        if valid_cuts:
            baseline_budget = max(1, (max_frames + 1) // 2)
            if baseline_budget == 1:
                regular = [0.0]
            else:
                regular = [
                    frame_time_limit * index / (baseline_budget - 1)
                    for index in range(baseline_budget)
                ]
        else:
            regular = []
            timestamp = 0.0
            while timestamp <= frame_time_limit and len(regular) < max_frames:
                regular.append(timestamp)
                timestamp = len(regular) * frame_interval_seconds

        cut_candidates = sorted({
            round(value, 3)
            for cut in valid_cuts
            for value in (cut - 0.5, cut, cut + 0.5)
            if 0.0 <= value <= frame_time_limit
        })
        scene_budget = max_frames - len(regular)
        if scene_budget > 0 and cut_candidates:
            if len(cut_candidates) <= scene_budget:
                chosen_cuts = cut_candidates
            elif scene_budget == 1:
                chosen_cuts = [cut_candidates[len(cut_candidates) // 2]]
            else:
                chosen_indices = {
                    round(index * (len(cut_candidates) - 1) / (scene_budget - 1))
                    for index in range(scene_budget)
                }
                chosen_cuts = [cut_candidates[index] for index in sorted(chosen_indices)]
        else:
            chosen_cuts = []

        selected: list[float] = []
        for value in regular + chosen_cuts:
            rounded = round(value, 3)
            if not any(abs(rounded - existing) < 0.25 for existing in selected):
                selected.append(rounded)
        selected.sort()
        selected = selected[:max_frames]
        for frame_index, timestamp in enumerate(selected):
            frame_path = destination / f"frame_{frame_index:05d}_{timestamp:010.3f}s.jpg"
            input_path = str(Path(info.path))
            output_args = [
                "-map", "0:v:0", "-frames:v", "1",
                "-c:v", "mjpeg", "-threads", "1", "-strict", "unofficial",
                "-pix_fmt", "yuvj420p", "-q:v", "3", str(frame_path),
            ]
            fast_seek = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{timestamp:.3f}", "-i", input_path, *output_args,
            ]
            accurate_seek = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", input_path, "-ss", f"{timestamp:.3f}", *output_args,
            ]
            first_error: str | None = None
            try:
                _run(fast_seek, timeout_seconds)
            except MediaExtractionError as exc:
                first_error = str(exc)
            if not frame_path.is_file() or frame_path.stat().st_size == 0:
                # A fast input-side seek can land on an unusable timestamp for
                # some containers. Retry with accurate output-side seeking.
                try:
                    frame_path.unlink(missing_ok=True)
                    _run(accurate_seek, timeout_seconds)
                except MediaExtractionError as exc:
                    detail = str(exc)
                    if first_error:
                        detail = f"fast seek: {first_error}; accurate seek: {detail}"
                    raise MediaExtractionError(
                        f"Could not extract frame at {timestamp:.3f}s: {detail}"
                    ) from exc
            if not frame_path.is_file() or frame_path.stat().st_size == 0:
                raise MediaExtractionError(
                    f"FFmpeg did not produce the expected frame at {timestamp:.3f}s "
                    "after fast and accurate seek attempts."
                )
            frames.append(ExtractedFrame(timestamp_seconds=timestamp, path=str(frame_path.resolve())))

    audio_path: str | None = None
    if extract_audio and audio_streams:
        wav_path = destination / "audio_mono_16khz.wav"
        _run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(Path(info.path)), "-map", "0:a:0", "-vn",
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(wav_path),
        ], timeout_seconds)
        if not wav_path.is_file() or wav_path.stat().st_size == 0:
            raise MediaExtractionError("FFmpeg did not produce the expected audio file.")
        audio_path = str(wav_path.resolve())

    subtitles: tuple[SubtitleTrack, ...] = ()
    if extract_subtitles:
        try:
            subtitles = extract_subtitle_tracks(
                media_path, destination, timeout_seconds=min(timeout_seconds, 120),
                max_size_bytes=max_size_bytes,
            )
        except Exception as exc:
            # Subtitle failure must not suppress the primary audio/video result.
            subtitles = (SubtitleTrack(
                stream_index=-1, codec_name=None, language=None, title=None,
                status="inspection_failed", error=str(exc),
            ),)

    return ExtractionResult(
        frames=tuple(frames), audio_path=audio_path, subtitles=subtitles,
        duration_seconds=info.duration_seconds,
    )
