"""First local-media analysis path with durable stage callbacks."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from .asr import Language, transcribe_audio
from .acoustic_features import analyze_acoustics
from .diarization import diarize_audio
from .media_extract import extract_media
from .subtitle_compare import compare_subtitle_segments
from .speaker_attribution import attribute_speakers
from .prosody import analyze_prosody
from .visual_analysis import analyze_frames
from .screen_text import extract_screen_text
from .evidence_timeline import build_evidence_timeline
from .visual_changes import build_visual_change_events
from .visual_sequences import build_visual_object_sequences
from .temporal_alignment import build_cross_modal_temporal_links
from .scene_detection import detect_scene_changes
from .evidence_context import build_evidence_context_windows
from .scene_evidence import build_scene_evidence_summaries
from .recurring_entities import build_recurring_entity_links


ProgressCallback = Callable[[str, dict[str, Any]], None]


def analyze_local_media(
    media_path: str | Path,
    output_dir: str | Path,
    *,
    language: Language = "auto",
    frame_interval_seconds: float = 10.0,
    max_frames: int = 120,
    model_id: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Analyze local media and report durable start/completion checkpoints."""
    def run_stage(name: str, operation: Callable[[], Any]) -> Any:
        if progress_callback:
            progress_callback(name + "_started", {})
        started = time.monotonic()
        try:
            value = operation()
        except Exception as exc:
            if progress_callback:
                progress_callback(name + "_failed", {
                    "duration_seconds": round(time.monotonic() - started, 3),
                    "error": str(exc)[:700],
                })
            raise
        if progress_callback:
            progress_callback(name + "_completed", {
                "duration_seconds": round(time.monotonic() - started, 3),
            })
        return value

    scene_detection = run_stage(
        "scene_detection", lambda: detect_scene_changes(media_path)
    )
    scene_timestamps = [
        event["timestamp_seconds"]
        for event in scene_detection.get("events", [])
        if isinstance(event.get("timestamp_seconds"), (int, float))
    ]
    extracted = run_stage("media_extraction", lambda: extract_media(
        media_path, output_dir,
        frame_interval_seconds=frame_interval_seconds,
        max_frames=max_frames,
        extract_audio=True,
        extract_subtitles=True,
        scene_change_timestamps=scene_timestamps,
    ))

    transcript = None
    if extracted.audio_path:
        transcript = run_stage("asr_transcription", lambda: transcribe_audio(
            extracted.audio_path, language=language, model_id=model_id,
        ))
    elif progress_callback:
        progress_callback("asr_transcription_skipped", {"reason": "no_audio_stream"})
    detected_language = transcript.language if transcript and transcript.language != "auto" else language

    diarization = (
        run_stage("speaker_diarization", lambda: diarize_audio(extracted.audio_path, output_dir))
        if extracted.audio_path else None
    )
    diarization_data = diarization.to_dict() if diarization else {
        "status": "not_started", "backend": "nemo_speech_cpp",
        "model": None, "turns": [], "error": "No audio stream was available.",
    }
    acoustic_features = (
        run_stage("acoustic_analysis", lambda: analyze_acoustics(
            extracted.audio_path,
            transcript_segments=transcript.to_dict()["segments"] if transcript else [],
            language=detected_language,
        ).to_dict())
        if extracted.audio_path else {
            "status": "not_started", "error": "No audio stream was available.",
        }
    )
    prosody_features = (
        run_stage("prosody_analysis", lambda: analyze_prosody(extracted.audio_path).to_dict())
        if extracted.audio_path else {
            "status": "not_started", "error": "No audio stream was available.",
        }
    )
    speaker_attributions = (
        run_stage("speaker_attribution", lambda: [
            item.to_dict() for item in attribute_speakers(
                asr_segments=transcript.to_dict()["segments"] if transcript else [],
                speaker_turns=diarization_data["turns"],
            )
        ])
        if diarization_data["status"] == "completed" else []
    )

    visual_analysis = run_stage("visual_analysis", lambda: analyze_frames(extracted.frames))
    visual_analysis_data = visual_analysis.to_dict()
    screen_text = run_stage("screen_text_ocr", lambda: extract_screen_text(extracted.frames))

    subtitle_tracks = [track.to_dict() for track in extracted.subtitles]
    subtitle_comparisons = []
    asr_segments = transcript.to_dict()["segments"] if transcript else []
    for track in extracted.subtitles:
        if track.status != "extracted":
            continue
        subtitle_comparisons.append({
            "stream_index": track.stream_index,
            "language": track.language,
            "comparisons": [item.to_dict() for item in compare_subtitle_segments(
                [segment.to_dict() for segment in track.segments],
                asr_segments,
                subtitle_language=track.language,
                asr_language=detected_language,
            )],
        })

    result = {
        "status": "completed",
        "language": detected_language,
        "requested_language": language,
        "duration_seconds": extracted.duration_seconds,
        "transcript": transcript.to_dict() if transcript else None,
        "subtitle_tracks": subtitle_tracks,
        "diarization": diarization_data,
        "acoustic_features": acoustic_features,
        "prosody_features": prosody_features,
        "speaker_attributions": speaker_attributions,
        "subtitle_comparisons": subtitle_comparisons,
        "subtitle_evidence_policy": (
            "Embedded subtitle tracks are source text, not ASR output. "
            "Do not merge or overwrite either source; compare them separately."
        ),
        "frames": [
            {"timestamp_seconds": frame.timestamp_seconds, "path": frame.path}
            for frame in extracted.frames
        ],
        "visual_analysis": visual_analysis_data,
        "visual_change_events": build_visual_change_events(visual_analysis_data),
        "visual_analysis_status": visual_analysis_data["status"],
        "screen_text_ocr": screen_text,
        "scene_detection": scene_detection,
        "evidence_policy": (
            "Frame captions and object detections describe sampled frames only. "
            "They do not establish motion or events between frames. Do not infer "
            "emotion, identity, or intent from visual appearance."
        ),
    }
    result["visual_object_sequences"] = build_visual_object_sequences(
        result["visual_change_events"]
    )
    result["evidence_timeline"] = build_evidence_timeline(result)
    result["evidence_context_windows"] = build_evidence_context_windows(
        result["evidence_timeline"], before_seconds=5.0, after_seconds=5.0,
        duration_seconds=extracted.duration_seconds,
    )
    result["scene_evidence_summaries"] = build_scene_evidence_summaries(
        result["evidence_timeline"], result["evidence_context_windows"],
        visual_analysis_status=visual_analysis_data["status"],
    )
    result["cross_modal_temporal_links"] = build_cross_modal_temporal_links(
        result["evidence_timeline"], max_gap_seconds=0.0,
    )
    result["recurring_entity_links"] = build_recurring_entity_links(
        result["scene_evidence_summaries"]
    )
    if progress_callback:
        progress_callback("evidence_assembly_completed", {
            "timeline_items": len(result["evidence_timeline"]),
            "scene_summaries": len(result["scene_evidence_summaries"]),
        })
    return result
