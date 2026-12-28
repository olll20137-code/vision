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


def attribute_speakers(
    asr_segments: Iterable[dict[str, Any]],
    speaker_turns: Iterable[dict[str, Any]],
    *,
    min_coverage: float = 0.5,
    ambiguity_margin: float = 0.1,
) -> tuple[SpeakerAttribution, ...]:
    """Map diarization turns to ASR segments using temporal overlap.

    Coverage is the share of an ASR segment covered by a speaker's turns. It is
    not a model confidence score. Ties or near-ties remain explicitly ambiguous.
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

        overlap_by_speaker: dict[str, float] = {}
        for turn in turns:
            speaker_id = turn.get("speaker_id")
            if not isinstance(speaker_id, str) or not speaker_id:
                continue
            turn_start = float(turn.get("start_seconds", 0.0))
            turn_end = float(turn.get("end_seconds", turn_start))
            overlap = max(0.0, min(end, turn_end) - max(start, turn_start))
            if overlap > 0:
                overlap_by_speaker[speaker_id] = (
                    overlap_by_speaker.get(speaker_id, 0.0) + overlap
                )

        ranked = sorted(
            ((speaker, min(1.0, overlap / duration))
             for speaker, overlap in overlap_by_speaker.items()),
            key=lambda item: (-item[1], item[0]),
        )
        if not ranked or ranked[0][1] < min_coverage:
            results.append(SpeakerAttribution(index, "no_reliable_overlap", None, ranked[0][1] if ranked else 0.0, ()))
            continue

        top_speaker, top_coverage = ranked[0]
        competitors = tuple(
            speaker for speaker, coverage in ranked[1:]
            if coverage >= min_coverage and top_coverage - coverage <= ambiguity_margin
        )
        if competitors:
            results.append(SpeakerAttribution(
                index, "ambiguous", None, top_coverage,
                (top_speaker, *competitors),
            ))
        else:
            results.append(SpeakerAttribution(
                index, "assigned", top_speaker, top_coverage, (),
            ))
    return tuple(results)
