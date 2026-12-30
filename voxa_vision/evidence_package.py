"""Build a portable, evidence-first package for downstream ChatGPT analysis."""
from __future__ import annotations

from typing import Any


PACKAGE_SCHEMA_VERSION = "1.0"


def build_evidence_package(job: dict[str, Any]) -> dict[str, Any]:
    """Return a self-contained handoff without upgrading observations into claims."""
    metadata = job.get("metadata") or {}
    analysis = metadata.get("result")
    if not isinstance(analysis, dict):
        raise ValueError("Completed job does not contain an analysis result.")

    limitations = [
        "Temporal links indicate timing only; they do not prove semantic relevance or causation.",
        "Sampled-frame observations do not establish continuous action or events between frames.",
        "Candidate scene cuts are frame-difference threshold crossings, not semantic event labels.",
        "Object tracking across sampled frames is heuristic; missed detections do not prove an object left the scene.",
        "Speaker labels are recording-local and do not identify real-world people.",
        "Pitch, RMS, pauses, and speech-rate measurements are acoustic features, not reliable emotion or intent labels.",
        "Subtitle/ASR text differences do not by themselves establish which source is correct.",
        "OCR text is a potentially imperfect reading of sampled frames, not verified subtitles or proof of spoken words.",
        "Evidence context windows group timeline items by timestamp proximity only; they do not establish semantic relationships.",
        "Scene evidence summaries are structured collections of source observations, not semantic scene descriptions or action recognition.",
        "Recurring object links reuse heuristic track IDs within one recording; speaker links reuse diarization labels within one recording. Neither establishes real-world identity or identity across files.",
    ]
    visual_status = analysis.get("visual_analysis_status", "not_started")
    if visual_status != "completed":
        limitations.append(
            "Visual model analysis was not completed; extracted frames were not visually inspected "
            "and must not be described as observed."
        )

    return {
        "package_type": "voxa_vision_evidence_handoff",
        "schema_version": PACKAGE_SCHEMA_VERSION,
        "job": {
            "job_id": job.get("job_id"),
            "source_url": job.get("source_url"),
            "platform": job.get("platform"),
            "language": metadata.get("language", analysis.get("language")),
        },
        "analysis_status": analysis.get("status", "unknown"),
        "evidence": {
            "transcript": analysis.get("transcript"),
            "subtitle_tracks": analysis.get("subtitle_tracks", []),
            "subtitle_comparisons": analysis.get("subtitle_comparisons", []),
            "diarization": analysis.get("diarization"),
            "speaker_attributions": analysis.get("speaker_attributions", []),
            "acoustic_features": analysis.get("acoustic_features"),
            "prosody_features": analysis.get("prosody_features"),
            "visual_analysis": analysis.get("visual_analysis"),
            "visual_analysis_status": visual_status,
            "screen_text_ocr": analysis.get("screen_text_ocr", {"status": "not_started", "frame_results": []}),
            "scene_detection": analysis.get("scene_detection", {"status": "not_started", "events": []}),
            "visual_change_events": analysis.get("visual_change_events", []),
            "visual_object_sequences": analysis.get("visual_object_sequences", []),
            "evidence_timeline": analysis.get("evidence_timeline", []),
            "cross_modal_temporal_links": analysis.get("cross_modal_temporal_links", []),
            "evidence_context_windows": analysis.get("evidence_context_windows", []),
            "scene_evidence_summaries": analysis.get("scene_evidence_summaries", []),
            "recurring_entity_links": analysis.get("recurring_entity_links", []),
        },
        "limitations": limitations,
        "chatgpt_instructions": (
            "Analyze only the evidence supplied in this package. Keep audio, subtitle, OCR, "
            "and visual sources distinct. Treat OCR as uncertain sampled-frame text, not speech. Attach timestamps and source modalities to "
            "specific observations. Separate direct observations from interpretations. "
            "Do not infer identity, emotion, intent, causation, or continuous motion "
            "unless the supplied evidence genuinely supports it. Treat context windows "
            "as timestamp-based grouping, not proof of interaction or meaning. Treat scene "
            "evidence summaries as structured source collections, not semantic descriptions "
            "or action recognition. Treat recurring object and speaker links as recording-local "
            "heuristic references, never as verified real-world identities or cross-file matches. "
            "Explicitly state "
            "missing evidence and uncertainty; never invent observations from frame paths."
        ),
    }
