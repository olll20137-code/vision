"""Timestamp-based attribution of ASR segments to diarization speaker turns.

This module does not identify speakers from audio. It maps speaker turns produced
by a diarization backend onto existing ASR segments and preserves uncertainty.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class SpeakerAttribution:
    segment_index: int
    status: str
    speaker_id: str | None
    coverage: float
    competing_speakers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["competing_speakers"] = list(self.competing_speakers)
        return result


def _merge_intervals(intervals: list[tuple[float, float]]) -> float:
    """Return union duration so overlapping turns are never double-counted."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    start, end = ordered[0]
    total = 0.0
    for next_start, next_end in ordered[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def attribute_speakers(
    asr_segments: Iterable[dict[str, Any]],
    speaker_turns: Iterable[dict[str, Any]],
    *,
    min_coverage: float = 0.5,
    ambiguity_margin: float = 0.1,
) -> tuple[SpeakerAttribution, ...]:
    """Map diarization turns to ASR segments using temporal overlap.

    Coverage is the union of intervals for each speaker divided by ASR segment
    duration. It is not a model confidence score. Ties or near-ties remain
    explicitly ambiguous.
    """
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError("min_coverage must be between 0 and 1.")
    if not 0.0 <= ambiguity_margin <= 1.0:
        raise ValueError("ambiguity_margin must be between 0 and 1.")

    turns = list(speaker_turns)
    results: list[SpeakerAttribution] = []
    for index, segment in enumerate(asr_segments):
        start = float(segment.get("start_seconds", 0.0))
        end = float(segment.get("end_seconds", start))
        duration = end - start
        if duration <= 0:
            results.append(SpeakerAttribution(index, "invalid_segment", None, 0.0, ()))
            continue

        intervals_by_speaker: dict[str, list[tuple[float, float]]] = {}
        for turn in turns:
            speaker_id = turn.get("speaker_id")
            if not isinstance(speaker_id, str) or not speaker_id:
                continue
            turn_start = float(turn.get("start_seconds", 0.0))
            turn_end = float(turn.get("end_seconds", turn_start))
            overlap_start = max(start, turn_start)
            overlap_end = min(end, turn_end)
            if overlap_end > overlap_start:
                intervals_by_speaker.setdefault(speaker_id, []).append((overlap_start, overlap_end))

        ranked = sorted(
            ((speaker, min(1.0, _merge_intervals(intervals) / duration))
             for speaker, intervals in intervals_by_speaker.items()),
            key=lambda item: (-item[1], item[0]),
        )
        if not ranked or ranked[0][1] < min_coverage:
            results.append(SpeakerAttribution(
                index, "no_reliable_overlap", None, ranked[0][1] if ranked else 0.0, (),
            ))
            continue

        top_speaker, top_coverage = ranked[0]
        competitors = tuple(
            speaker for speaker, coverage in ranked[1:]
            if coverage >= min_coverage and top_coverage - coverage <= ambiguity_margin
        )
        if competitors:
            results.append(SpeakerAttribution(
                index, "ambiguous", None, top_coverage, (top_speaker, *competitors),
            ))
        else:
            results.append(SpeakerAttribution(
                index, "assigned", top_speaker, top_coverage, (),
            ))
    return tuple(results)
