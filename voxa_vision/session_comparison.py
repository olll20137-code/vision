"""Conservative cross-clip transcript comparison for research sessions.

All timestamps remain local to their source clip. Repeated phrases are exact
normalized text matches, not semantic matches or evidence of shared speakers.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


def _normalize_phrase(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))


def build_session_comparison(clips: list[dict[str, Any]]) -> dict[str, Any]:
    """Index transcript segments and surface exact phrases repeated across clips."""
    transcript_index: list[dict[str, Any]] = []
    phrase_hits: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    clip_summaries: list[dict[str, Any]] = []

    for clip in clips:
        job_id = clip.get("job_id")
        evidence = clip.get("evidence") or {}
        transcript = evidence.get("transcript") or {}
        segments = transcript.get("segments") or []
        language = clip.get("language") or transcript.get("language")
        accepted = 0
        for index, segment in enumerate(segments):
            if not isinstance(segment, dict):
                continue
            phrase = segment.get("text")
            normalized = _normalize_phrase(phrase)
            if not normalized:
                continue
            entry = {
                "job_id": job_id,
                "platform": clip.get("platform"),
                "language": language,
                "segment_index": index,
                "start_seconds": segment.get("start_seconds"),
                "end_seconds": segment.get("end_seconds"),
                "text": phrase,
                "normalized_text": normalized,
                "timestamp_scope": "source_clip_local",
            }
            transcript_index.append(entry)
            phrase_hits[(str(language or "unknown"), normalized)].append({
                "job_id": job_id,
                "segment_index": index,
                "start_seconds": segment.get("start_seconds"),
                "end_seconds": segment.get("end_seconds"),
                "text": phrase,
            })
            accepted += 1
        clip_summaries.append({
            "job_id": job_id,
            "platform": clip.get("platform"),
            "language": language,
            "transcript_segment_count": accepted,
            "timestamp_scope": "source_clip_local",
        })

    repeated = []
    for (language, normalized), hits in phrase_hits.items():
        distinct_jobs = list(dict.fromkeys(hit["job_id"] for hit in hits))
        if len(distinct_jobs) < 2:
            continue
        repeated.append({
            "language": language,
            "normalized_text": normalized,
            "display_text": hits[0]["text"],
            "clip_count": len(distinct_jobs),
            "occurrences": hits,
            "match_type": "exact_normalized_text",
            "interpretation_limit": (
                "This is an exact normalized transcript-text match within the same "
                "declared language. It does not establish semantic equivalence, "
                "speaker identity, copying, or a relationship between recordings."
            ),
        })

    repeated.sort(key=lambda item: (
        -item["clip_count"], item["language"], item["normalized_text"]
    ))
    return {
        "package_type": "voxa_session_comparison",
        "schema_version": "1.0",
        "clip_count": len(clip_summaries),
        "clips": clip_summaries,
        "transcript_index": transcript_index,
        "repeated_exact_phrases": repeated,
        "comparison_policy": (
            "Each clip has its own timestamp namespace. Transcript segments are "
            "searchable across the session, but timestamps are never merged into a "
            "shared timeline. Phrase matches are exact normalized text matches only; "
            "no cross-language translation matching, speaker matching, or identity "
            "inference is performed."
        ),
    }
