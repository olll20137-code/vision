"""Conservative local fundamental-frequency tracking from PCM16 WAV audio.

Pitch is an acoustic measurement, not an emotion, identity, or intent label.
"""
from __future__ import annotations

import math
import wave
from array import array
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PitchPoint:
    timestamp_seconds: float
    f0_hz: float
    periodicity: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProsodyFeatures:
    status: str
    sample_rate: int | None
    window_seconds: float
    hop_seconds: float
    min_pitch_hz: float
    max_pitch_hz: float
    voiced_frame_ratio: float
    f0_min_hz: float | None
    f0_median_hz: float | None
    f0_max_hz: float | None
    pitch_track: tuple[PitchPoint, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "pitch_track": [point.to_dict() for point in self.pitch_track],
        }


def _estimate_frame_pitch(
    samples: list[float],
    sample_rate: int,
    min_pitch_hz: float,
    max_pitch_hz: float,
    min_periodicity: float,
) -> tuple[float, float] | None:
    if not samples:
        return None
    mean = sum(samples) / len(samples)
    centered = [value - mean for value in samples]
    energy = sum(value * value for value in centered)
    if energy <= 0:
        return None

    min_lag = max(1, int(sample_rate / max_pitch_hz))
    max_lag = min(len(centered) // 2, int(sample_rate / min_pitch_hz))
    best_lag = 0
    best_score = -1.0
    for lag in range(min_lag, max_lag + 1):
        left = centered[:-lag]
        right = centered[lag:]
        left_energy = sum(value * value for value in left)
        right_energy = sum(value * value for value in right)
        denominator = math.sqrt(left_energy * right_energy)
        if denominator <= 0:
            continue
        score = sum(a * b for a, b in zip(left, right)) / denominator
        if score > best_score:
            best_score = score
            best_lag = lag

    if best_lag == 0 or best_score < min_periodicity:
        return None
    return sample_rate / best_lag, best_score


def analyze_prosody(
    audio_path: str | Path,
    *,
    window_seconds: float = 0.04,
    hop_seconds: float = 0.02,
    min_pitch_hz: float = 60.0,
    max_pitch_hz: float = 400.0,
    min_periodicity: float = 0.60,
    min_rms_dbfs: float = -45.0,
) -> ProsodyFeatures:
    """Estimate a conservative F0 contour using normalized autocorrelation."""
    if window_seconds <= 0 or hop_seconds <= 0:
        raise ValueError("Window and hop durations must be positive.")
    if min_pitch_hz <= 0 or max_pitch_hz <= min_pitch_hz:
        raise ValueError("Pitch bounds must be positive and increasing.")
    if not 0.0 <= min_periodicity <= 1.0:
        raise ValueError("min_periodicity must be between 0 and 1.")

    try:
        with wave.open(str(Path(audio_path).expanduser()), "rb") as wav:
            channels = wav.getnchannels()
            sample_rate = wav.getframerate()
            if wav.getcomptype() != "NONE" or wav.getsampwidth() != 2:
                raise ValueError("Expected uncompressed 16-bit PCM WAV audio.")
            if channels < 1 or sample_rate < 1:
                raise ValueError("Invalid WAV channel or sample-rate metadata.")
            raw = wav.readframes(wav.getnframes())
        pcm = array("h")
        pcm.frombytes(raw[:len(raw) - (len(raw) % 2)])
        import sys
        if sys.byteorder != "little":
            pcm.byteswap()
        if channels > 1:
            mono = [
                sum(pcm[index:index + channels]) / channels
                for index in range(0, len(pcm) - channels + 1, channels)
            ]
        else:
            mono = [float(value) for value in pcm]
    except (OSError, wave.Error, EOFError, ValueError) as exc:
        return ProsodyFeatures(
            status="failed", sample_rate=None, window_seconds=window_seconds,
            hop_seconds=hop_seconds, min_pitch_hz=min_pitch_hz,
            max_pitch_hz=max_pitch_hz, voiced_frame_ratio=0.0,
            f0_min_hz=None, f0_median_hz=None, f0_max_hz=None,
            pitch_track=(), error=str(exc),
        )

    frame_size = max(2, round(window_seconds * sample_rate))
    hop_size = max(1, round(hop_seconds * sample_rate))
    points: list[PitchPoint] = []
    frame_count = 0
    for start in range(0, max(0, len(mono) - frame_size + 1), hop_size):
        frame = mono[start:start + frame_size]
        frame_count += 1
        rms = math.sqrt(sum(value * value for value in frame) / len(frame))
        if rms <= 0 or 20.0 * math.log10(rms / 32768.0) < min_rms_dbfs:
            continue
        # Decimate by four before autocorrelation to keep the pure-Python
        # tracker practical on long recordings while retaining a 2 kHz Nyquist
        # limit, well above the configured speech-pitch range.
        factor = 4
        reduced = [
            sum(frame[index:index + factor]) / factor
            for index in range(0, len(frame) - factor + 1, factor)
        ]
        estimate = _estimate_frame_pitch(
            reduced, sample_rate // factor,
            min_pitch_hz, max_pitch_hz, min_periodicity,
        )
        if estimate is None:
            continue
        f0, periodicity = estimate
        points.append(PitchPoint(
            timestamp_seconds=round((start + frame_size / 2) / sample_rate, 4),
            f0_hz=round(f0, 2),
            periodicity=round(periodicity, 3),
        ))

    values = sorted(point.f0_hz for point in points)
    if values:
        median = values[len(values) // 2] if len(values) % 2 else (
            values[len(values) // 2 - 1] + values[len(values) // 2]
        ) / 2
    else:
        median = None
    return ProsodyFeatures(
        status="completed",
        sample_rate=sample_rate,
        window_seconds=window_seconds,
        hop_seconds=hop_seconds,
        min_pitch_hz=min_pitch_hz,
        max_pitch_hz=max_pitch_hz,
        voiced_frame_ratio=round(len(points) / frame_count, 4) if frame_count else 0.0,
        f0_min_hz=round(values[0], 2) if values else None,
        f0_median_hz=round(median, 2) if median is not None else None,
        f0_max_hz=round(values[-1], 2) if values else None,
        pitch_track=tuple(points),
    )
