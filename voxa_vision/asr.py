"""Multilingual ASR adapters with a memory-efficient local backend."""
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


@lru_cache(maxsize=1)
def _cached_faster_whisper_model(model_id: str, cpu_threads: int):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ASRError(
            "Faster-Whisper dependencies are missing. Install voxa-vision[asr]."
        ) from exc

    try:
        return WhisperModel(
            model_id,
            device="cpu",
            compute_type=os.getenv("VOXA_ASR_COMPUTE_TYPE", "int8"),
            cpu_threads=cpu_threads,
            num_workers=1,
        )
    except Exception as exc:
        raise ASRError(
            f"Could not load Faster-Whisper model {model_id!r}: {exc}"
        ) from exc


@lru_cache(maxsize=1)
def _cached_transformers_pipeline(model_id: str):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ASRError(
            "Transformers ASR dependencies are missing."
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
        raise ASRError(f"Could not load Transformers ASR model {model_id!r}: {exc}") from exc


def _faster_model_name(model_id: str) -> str:
    # Preserve the previous public model setting while using CTranslate2's
    # canonical model-size name for the default Whisper checkpoint.
    if model_id == "openai/whisper-tiny":
        return "tiny"
    return model_id


def _transcribe_faster_whisper(
    path: Path,
    *,
    language: Language,
    model_id: str,
) -> TranscriptionResult:
    try:
        cpu_threads = max(1, int(os.getenv("VOXA_ASR_CPU_THREADS", "1")))
    except ValueError as exc:
        raise ASRError("VOXA_ASR_CPU_THREADS must be a positive integer.") from exc
    if cpu_threads > 4:
        raise ASRError("VOXA_ASR_CPU_THREADS must not exceed 4 on the hosted worker.")

    model_name = _faster_model_name(model_id)
    recognizer = _cached_faster_whisper_model(model_name, cpu_threads)
    try:
        segments_iter, _info = recognizer.transcribe(
            str(path.resolve()),
            language=language,
            task="transcribe",
            beam_size=max(1, int(os.getenv("VOXA_ASR_BEAM_SIZE", "1"))),
            condition_on_previous_text=True,
            vad_filter=False,
        )
        segments: list[TranscriptSegment] = []
        text_parts: list[str] = []
        # faster-whisper is lazy: inference happens while consuming this
        # iterator, so materialize it here before reporting completion.
        for segment in segments_iter:
            text = str(segment.text).strip()
            if text:
                text_parts.append(text)
            segments.append(TranscriptSegment(
                start_seconds=float(segment.start),
                end_seconds=float(segment.end),
                text=text,
            ))
    except Exception as exc:
        raise ASRError(f"Faster-Whisper transcription failed: {exc}") from exc

    return TranscriptionResult(
        language=language,
        model=model_name,
        text=" ".join(text_parts).strip(),
        segments=tuple(segments),
    )


def _transcribe_transformers(
    path: Path,
    *,
    language: Language,
    model_id: str,
) -> TranscriptionResult:
    recognizer = _cached_transformers_pipeline(model_id)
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
        raise ASRError(f"Transformers speech recognition failed: {exc}") from exc

    segments: list[TranscriptSegment] = []
    for chunk in output.get("chunks", []):
        timestamp = chunk.get("timestamp") or (None, None)
        start, end = timestamp
        if start is None or end is None:
            continue
        segments.append(TranscriptSegment(
            start_seconds=float(start),
            end_seconds=float(end),
            text=str(chunk.get("text", "")).strip(),
        ))

    return TranscriptionResult(
        language=language,
        model=model_id,
        text=str(output.get("text", "")).strip(),
        segments=tuple(segments),
    )


def transcribe_audio(
    audio_path: str | Path,
    *,
    language: Language,
    model_id: str | None = None,
) -> TranscriptionResult:
    """Transcribe an authorized local audio file with phrase timestamps.

    Faster-Whisper on CPU/INT8 is the default hosted backend. Set
    VOXA_ASR_BACKEND=transformers to use the previous implementation.
    """
    path = Path(audio_path).expanduser()
    if not path.is_file() or path.stat().st_size <= 0:
        raise ASRError("Audio path must point to a non-empty local file.")

    if language not in _LANGUAGE_NAMES:
        raise ASRError(f"Unsupported language: {language!r}")

    backend = os.getenv("VOXA_ASR_BACKEND", "faster_whisper").strip().lower()
    if backend == "faster_whisper":
        selected_model = model_id or os.getenv("VOXA_ASR_MODEL", "tiny")
        return _transcribe_faster_whisper(
            path, language=language, model_id=selected_model,
        )
    if backend == "transformers":
        selected_model = model_id or os.getenv(
            "VOXA_ASR_MODEL", "openai/whisper-tiny"
        )
        return _transcribe_transformers(
            path, language=language, model_id=selected_model,
        )
    raise ASRError(
        f"Unsupported VOXA_ASR_BACKEND {backend!r}; use faster_whisper or transformers."
    )
