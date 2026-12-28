"""First local-media analysis path: probe, extract, and transcribe."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .asr import Language, transcribe_audio
from .media_extract import extract_media


def analyze_local_media(
    media_path: str | Path,
    output_dir: str | Path,
    *,
    language: Language,
    frame_interval_seconds: float = 10.0,
    max_frames: int = 120,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Create ASR transcript, embedded subtitle tracks, and sampled-frame manifest.

    ASR and embedded subtitles are kept as distinct evidence sources. Extracted
    frames are not visual findings until a vision model has inspected them.
    """
    extracted = extract_media(
        media_path, output_dir,
        frame_interval_seconds=frame_interval_seconds,
        max_frames=max_frames,
        extract_audio=True,
        extract_subtitles=True,
    )

    transcript = None
    if extracted.audio_path:
        transcript = transcribe_audio(
            extracted.audio_path, language=language, model_id=model_id,
        )

    subtitle_tracks = [track.to_dict() for track in extracted.subtitles]
    return {
        "status": "completed",
        "language": language,
        "transcript": transcript.to_dict() if transcript else None,
        "subtitle_tracks": subtitle_tracks,
        "subtitle_evidence_policy": (
            "Embedded subtitle tracks are source text, not ASR output. "
            "Do not merge or overwrite either source; compare them separately."
        ),
        "frames": [
            {"timestamp_seconds": frame.timestamp_seconds, "path": frame.path}
            for frame in extracted.frames
        ],
        "visual_analysis_status": "not_started",
        "evidence_policy": (
            "Extracted frames are not visual findings. Do not describe "
            "visual events until a vision model has inspected them."
        ),
    }
