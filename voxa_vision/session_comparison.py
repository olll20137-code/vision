"""Conservative cross-clip transcript comparison for research sessions.

All timestamps remain local to their source clip. Repeated phrases are exact
normalized text matches, not semantic matches or evidence of shared speakers.
"""
from __future__ import annotations

import re
from collections import defaultdict
from itertools import combinations
from typing import Any


def _normalize_phrase(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE))


def _word_tokens(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    return re.findall(r"[^\\W_]+", value.casefold(), flags=re.UNICODE)


def _context_overlap_candidates(
    transcript_index: list[dict[str, Any]],
    *,
    min_jaccard: float = 0.5,
    max_pairs: int = 2000,
) -> list[dict[str, Any]]:
    """Find same-language cross-clip segments sharing a contiguous 3-word phrase."""
    entries = []
    for item in transcript_index:
        tokens = _word_tokens(item.get("text"))
        unique = set(tokens)
        if len(unique) < 4 or len(tokens) < 4:
            continue
        trigrams = set(zip(tokens, tokens[1:], tokens[2:]))
        if not trigrams:
            continue
        entries.append((item, unique, trigrams))

    inverted: dict[tuple[str, tuple[str, str, str]], list[int]] = defaultdict(list)
    for index, (item, _, trigrams) in enumerate(entries):
        language = str(item.get("language") or "unknown")
        for trigram in trigrams:
            inverted[(language, trigram)].append(index)

    candidate_pairs: set[tuple[int, int]] = set()
    for indices in inverted.values():
        for left, right in combinations(indices, 2):
            if entries[left][0].get("job_id") == entries[right][0].get("job_id"):
                continue
            candidate_pairs.add((min(left, right), max(left, right)))
            if len(candidate_pairs) >= max_pairs:
                break
        if len(candidate_pairs) >= max_pairs:
            break

    results = []
    for left, right in sorted(candidate_pairs):
        first, first_words, first_trigrams = entries[left]
        second, second_words, second_trigrams = entries[right]
        if first.get("language") != second.get("language"):
            continue
        union = first_words | second_words
        score = len(first_words & second_words) / len(union) if union else 0.0
        if score < min_jaccard:
            continue
        results.append({
            "language": first.get("language"),
            "similarity": round(score, 4),
            "shared_terms": sorted(first_words & second_words),
            "shared_three_word_phrases": [
                " ".join(phrase) for phrase in sorted(first_trigrams & second_trigrams)
            ],
            "first": {
                "job_id": first.get("job_id"),
                "segment_index": first.get("segment_index"),
                "start_seconds": first.get("start_seconds"),
                "end_seconds": first.get("end_seconds"),
                "text": first.get("text"),
            },
            "second": {
                "job_id": second.get("job_id"),
                "segment_index": second.get("segment_index"),
                "start_seconds": second.get("start_seconds"),
                "end_seconds": second.get("end_seconds"),
                "text": second.get("text"),
            },
            "match_type": "same_language_lexical_context_candidate",
            "interpretation_limit": (
                "Lexical overlap is a retrieval hint, not semantic equivalence or proof "
                "of a shared event, speaker, source, or causal relationship. Review "
                "the original clips and surrounding evidence before drawing conclusions."
            ),
        })
    results.sort(key=lambda item: (
        -item["similarity"],
        str(item["first"]["job_id"]),
        str(item["first"]["segment_index"]),
        str(item["second"]["job_id"]),
        str(item["second"]["segment_index"]),
    ))
    return results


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
        "context_overlap_candidates": _context_overlap_candidates(transcript_index),
        "comparison_policy": (
            "Each clip has its own timestamp namespace. Transcript segments are "
            "searchable across the session, but timestamps are never merged into a "
            "shared timeline. Phrase matches are exact normalized text matches only; "
            "no cross-language translation matching, speaker matching, or identity "
            "inference is performed."
        ),
    }
