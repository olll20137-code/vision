"""Deterministic acoustic measurements for extracted mono PCM WAV audio.

These measurements describe signal level and timing only. They do not infer
emotion, intent, confidence, or personality.
"""
from __future__ import annotations

import math
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class PauseInterval:
    start_seconds: float
    end_seconds: float
    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AcousticFeatures:
    status: str
    duration_seconds: float
    sample_rate: int | None
    channels: int | None
    window_seconds: float
    silence_threshold_dbfs: float
    mean_rms_dbfs: float | None
    peak_rms_dbfs: float | None
    p95_rms_dbfs: float | None
    silence_duration_seconds: float
    pauses: tuple[PauseInterval, ...]
    speech_rate: dict[str, Any]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "pauses": [pause.to_dict() for pause in self.pauses],
        }


def _dbfs(rms: float) -> float:
    if rms <= 0:
        return -120.0
    return max(-120.0, 20.0 * math.log10(rms / 32768.0))


def _speech_rate(segments: Iterable[dict[str, Any]], language: str) -> dict[str, Any]:
    selected = [s for s in segments if float(s.get("end_seconds", 0)) > float(s.get("start_seconds", 0))]
    duration = sum(
        max(0.0, float(s.get("end_seconds", 0)) - float(s.get("start_seconds", 0)))
        for s in selected
    )
    text = " ".join(str(s.get("text", "")).strip() for s in selected)
    if duration <= 0 or not text:
        return {"status": "unavailable", "reason": "No timestamped transcript text."}
    if language == "th":
        return {
            "status": "not_estimated",
            "reason": "Whitespace token counts are not a reliable Thai word count.",
            "transcript_characters": len("".join(text.split())),
            "voiced_segment_duration_seconds": round(duration, 3),
        }
    units = len(text.split())
    return {
        "status": "estimated",
        "unit": "whitespace_delimited_words_per_minute",
        "value": round(units / duration * 60.0, 2),
        "word_count": units,
        "voiced_segment_duration_seconds": round(duration, 3),
        "caveat": "Approximate ASR-text rate; overlapping segments or ASR errors can affect it.",
    }


def analyze_acoustics(
    audio_path: str | Path,
    *,
    transcript_segments: Iterable[dict[str, Any]] = (),
    language: str = "en",
    window_seconds: float = 0.25,
    silence_threshold_dbfs: float = -40.0,
    min_pause_seconds: float = 0.3,
) -> AcousticFeatures:
    """Measure RMS level, low-energy intervals, and a cautious ASR-based rate."""
    if window_seconds <= 0 or min_pause_seconds < 0:
        raise ValueError("Window must be positive and minimum pause non-negative.")
    if not -120.0 <= silence_threshold_dbfs <= 0.0:
        raise ValueError("Silence threshold must be between -120 and 0 dBFS.")
    path = Path(audio_path).expanduser()
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sample_rate = wav.getframerate()
            sample_width = wav.getsampwidth()
            frame_count = wav.getnframes()
            compression = wav.getcomptype()
            if compression != "NONE" or sample_width != 2:
                raise ValueError("Expected uncompressed 16-bit PCM WAV audio.")
            if channels < 1 or sample_rate < 1:
                raise ValueError("Invalid WAV channel or sample-rate metadata.")
            duration = frame_count / sample_rate
            window_frames = max(1, round(window_seconds * sample_rate))
            levels: list[tuple[float, float, float]] = []
            cursor = 0
            while cursor < frame_count:
                count = min(window_frames, frame_count - cursor)
                raw = wav.readframes(count)
                if not raw:
                    break
                sample_count = len(raw) // 2
                if sample_count == 0:
                    break
                import array
                samples = array.array("h")
                samples.frombytes(raw[:sample_count * 2])
                if __import__("sys").byteorder != "little":
                    samples.byteswap()
                square_mean = sum(int(value) * int(value) for value in samples) / sample_count
                rms = math.sqrt(square_mean)
                start = cursor / sample_rate
                end = (cursor + count) / sample_rate
                levels.append((start, end, _dbfs(rms)))
                cursor += count
    except (OSError, wave.Error, EOFError, ValueError) as exc:
        return AcousticFeatures(
            status="failed", duration_seconds=0.0, sample_rate=None,
            channels=None, window_seconds=window_seconds,
            silence_threshold_dbfs=silence_threshold_dbfs,
            mean_rms_dbfs=None, peak_rms_dbfs=None, p95_rms_dbfs=None,
            silence_duration_seconds=0.0, pauses=(),
            speech_rate={"status": "unavailable"}, error=str(exc) or type(exc).__name__,
        )

    if not levels:
        return AcousticFeatures(
            status="failed", duration_seconds=duration, sample_rate=sample_rate,
            channels=channels, window_seconds=window_seconds,
            silence_threshold_dbfs=silence_threshold_dbfs,
            mean_rms_dbfs=None, peak_rms_dbfs=None, p95_rms_dbfs=None,
            silence_duration_seconds=0.0, pauses=(),
            speech_rate={"status": "unavailable"}, error="WAV contains no readable samples.",
        )

    sorted_levels = sorted(level for _, _, level in levels)
    p95_index = max(0, math.ceil(0.95 * len(sorted_levels)) - 1)
    silence_windows = [(start, end) for start, end, level in levels if level <= silence_threshold_dbfs]
    pauses: list[PauseInterval] = []
    if silence_windows:
        pause_start, pause_end = silence_windows[0]
        for start, end in silence_windows[1:]:
            if start <= pause_end + 1e-6:
                pause_end = end
            else:
                if pause_end - pause_start >= min_pause_seconds:
                    pauses.append(PauseInterval(pause_start, pause_end, pause_end - pause_start))
                pause_start, pause_end = start, end
        if pause_end - pause_start >= min_pause_seconds:
            pauses.append(PauseInterval(pause_start, pause_end, pause_end - pause_start))

    mean_level = sum(level for _, _, level in levels) / len(levels)
    return AcousticFeatures(
        status="completed",
        duration_seconds=round(duration, 3),
        sample_rate=sample_rate,
        channels=channels,
        window_seconds=window_seconds,
        silence_threshold_dbfs=silence_threshold_dbfs,
        mean_rms_dbfs=round(mean_level, 2),
        peak_rms_dbfs=round(max(sorted_levels), 2),
        p95_rms_dbfs=round(sorted_levels[p95_index], 2),
        silence_duration_seconds=round(sum(end - start for start, end in silence_windows), 3),
        pauses=tuple(pauses),
        speech_rate=_speech_rate(transcript_segments, language),
    )
