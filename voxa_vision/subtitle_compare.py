"""Timestamp-aware comparison of ASR and embedded subtitle evidence."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any, Iterable


@dataclass(frozen=True)
class SubtitleComparison:
    cue_index: int
    status: str
    subtitle_text: str
    asr_text: str
    subtitle_start_seconds: float
    subtitle_end_seconds: float
    asr_segment_indices: tuple[int, ...]
    overlap_seconds: float
    similarity: float | None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["asr_segment_indices"] = list(self.asr_segment_indices)
        return result


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = re.sub(r"[^\\w\\s]", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def _language_code(value: str | None) -> str | None:
    if not value:
        return None
    code = value.split("-")[0].casefold()
    return {"eng": "en", "rus": "ru", "tha": "th"}.get(code, code)


def compare_subtitle_segments(
    subtitle_segments: Iterable[dict[str, Any]],
    asr_segments: Iterable[dict[str, Any]],
    *,
    subtitle_language: str | None = None,
    asr_language: str | None = None,
) -> tuple[SubtitleComparison, ...]:
    """Compare each subtitle cue with ASR segments overlapping its time range.

    This is a textual/timing comparison, not a semantic translation check.
    A language mismatch is reported as incomparable rather than scored.
    """
    subtitles = list(subtitle_segments)
    asr = list(asr_segments)
    subtitle_code = _language_code(subtitle_language)
    asr_code = _language_code(asr_language)
    language_mismatch = bool(
        subtitle_code and asr_code and subtitle_code != "und"
        and asr_code != "und" and subtitle_code != asr_code
    )
    results: list[SubtitleComparison] = []

    for cue_number, cue in enumerate(subtitles, start=1):
        start = float(cue.get("start_seconds", 0.0))
        end = float(cue.get("end_seconds", start))
        cue_text = str(cue.get("text", ""))
        overlaps: list[tuple[int, dict[str, Any], float]] = []
        for index, segment in enumerate(asr):
            asr_start = float(segment.get("start_seconds", 0.0))
            asr_end = float(segment.get("end_seconds", asr_start))
            overlap = max(0.0, min(end, asr_end) - max(start, asr_start))
            if overlap > 0:
                overlaps.append((index, segment, overlap))

        asr_text = " ".join(str(item[1].get("text", "")).strip() for item in overlaps).strip()
        total_overlap = sum(item[2] for item in overlaps)
        similarity: float | None = None
        if language_mismatch:
            status = "incomparable_language"
        elif not overlaps:
            status = "no_asr_overlap"
        else:
            left, right = _normalize(cue_text), _normalize(asr_text)
            similarity = SequenceMatcher(None, left, right).ratio() if left and right else 0.0
            status = "text_match" if left == right else "text_differs"

        results.append(SubtitleComparison(
            cue_index=int(cue.get("cue_index", cue_number)),
            status=status,
            subtitle_text=cue_text,
            asr_text=asr_text,
            subtitle_start_seconds=start,
            subtitle_end_seconds=end,
            asr_segment_indices=tuple(item[0] for item in overlaps),
            overlap_seconds=round(total_overlap, 3),
            similarity=round(similarity, 4) if similarity is not None else None,
        ))
    return tuple(results)
