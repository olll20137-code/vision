"""Multilingual Whisper ASR adapter with lazy model loading."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

Language = Literal["en", "ru", "th"]

_LANGUAGE_NAMES: dict[str, str] = {
    "en": "english",
    "ru": "russian",
    "th": "thai",
}


class ASRError(RuntimeError):
    """Raised when speech recognition cannot be completed."""


@dataclass(frozen=True)
class TranscriptSegment:
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    language: str
    model: str
    text: str
    segments: tuple[TranscriptSegment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "model": self.model,
            "text": self.text,
            "segments": [asdict(segment) for segment in self.segments],
        }


def _load_pipeline(model_id: str):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ASRError(
            "ASR dependencies are missing. Install voxa-vision[asr]."
        ) from exc

    try:
        import torch
        device = 0 if torch.cuda.is_available() else -1
    except ImportError:
        device = -1

    try:
        return pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=device,
        )
    except Exception as exc:
        raise ASRError(f"Could not load ASR model {model_id!r}: {exc}") from exc


@lru_cache(maxsize=2)
def _cached_pipeline(model_id: str):
    return _load_pipeline(model_id)


def transcribe_audio(
    audio_path: str | Path,
    *,
    language: Language,
    model_id: str | None = None,
) -> TranscriptionResult:
    """Transcribe an authorized local audio file with phrase timestamps."""
    path = Path(audio_path).expanduser()
    if not path.is_file() or path.stat().st_size <= 0:
        raise ASRError("Audio path must point to a non-empty local file.")

    if language not in _LANGUAGE_NAMES:
        raise ASRError(f"Unsupported language: {language!r}")

    selected_model = model_id or os.getenv(
        "VOXA_ASR_MODEL", "openai/whisper-tiny"
    )
    recognizer = _cached_pipeline(selected_model)

    try:
        output = recognizer(
            str(path.resolve()),
            return_timestamps=True,
            generate_kwargs={
                "language": _LANGUAGE_NAMES[language],
                "task": "transcribe",
            },
        )
    except Exception as exc:
        raise ASRError(f"Speech recognition failed: {exc}") from exc

    segments: list[TranscriptSegment] = []
    for chunk in output.get("chunks", []):
        timestamp = chunk.get("timestamp") or (None, None)
        start, end = timestamp
        if start is None or end is None:
            continue
        segments.append(
            TranscriptSegment(
                start_seconds=float(start),
                end_seconds=float(end),
                text=str(chunk.get("text", "")).strip(),
            )
        )

    return TranscriptionResult(
        language=language,
        model=selected_model,
        text=str(output.get("text", "")).strip(),
        segments=tuple(segments),
    )
