"""Multilingual ASR adapters with a memory-efficient local backend."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

Language = str

# Whisper's multilingual checkpoints cover these language codes.
_SUPPORTED_LANGUAGE_CODES = frozenset(
    "af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo "
    "fr gl gu ha haw he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo "
    "lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si "
    "sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo yue zh".split()
)
_LANGUAGE_NAMES = {"en": "english", "ru": "russian", "th": "thai"}


class ASRError(RuntimeError):
    """Raised when speech recognition cannot be completed."""


@dataclass(frozen=True)
class TranscriptSegment:
    start_seconds: float
    end_seconds: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
            "segments": [segment.to_dict() for segment in self.segments],
        }


@lru_cache(maxsize=1)
def _cached_faster_whisper_model(model_id: str, cpu_threads: int):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ASRError("Faster-Whisper dependencies are missing.") from exc
    try:
        return WhisperModel(
            model_id,
            device="cpu",
            compute_type=os.getenv("VOXA_ASR_COMPUTE_TYPE", "int8"),
            cpu_threads=cpu_threads,
            num_workers=1,
        )
    except Exception as exc:
        raise ASRError(f"Could not load Faster-Whisper model {model_id!r}: {exc}") from exc


@lru_cache(maxsize=1)
def _cached_transformers_pipeline(model_id: str):
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ASRError("Transformers ASR dependencies are missing.") from exc
    try:
        import torch
        device = 0 if torch.cuda.is_available() else -1
    except ImportError:
        device = -1
    try:
        return pipeline("automatic-speech-recognition", model=model_id, device=device)
    except Exception as exc:
        raise ASRError(f"Could not load Transformers ASR model {model_id!r}: {exc}") from exc


def _faster_model_name(model_id: str) -> str:
    return "tiny" if model_id == "openai/whisper-tiny" else model_id


def _transcribe_faster_whisper(
    path: Path, *, language: str, model_id: str
) -> TranscriptionResult:
    try:
        cpu_threads = int(os.getenv("VOXA_ASR_CPU_THREADS", "1"))
    except ValueError as exc:
        raise ASRError("VOXA_ASR_CPU_THREADS must be an integer.") from exc
    if not 1 <= cpu_threads <= 4:
        raise ASRError("VOXA_ASR_CPU_THREADS must be between 1 and 4.")

    model_name = _faster_model_name(model_id)
    recognizer = _cached_faster_whisper_model(model_name, cpu_threads)
    try:
        segments_iter, info = recognizer.transcribe(
            str(path.resolve()),
            language=None if language == "auto" else language,
            task="transcribe",
            beam_size=max(1, int(os.getenv("VOXA_ASR_BEAM_SIZE", "1"))),
            condition_on_previous_text=True,
            vad_filter=False,
        )
        detected_language = str(getattr(info, "language", None) or language or "und")
        segments: list[TranscriptSegment] = []
        text_parts: list[str] = []
        # Inference is lazy and happens while consuming this iterator.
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
        language=detected_language,
        model=model_name,
        text=" ".join(text_parts).strip(),
        segments=tuple(segments),
    )


def _transcribe_transformers(
    path: Path, *, language: str, model_id: str
) -> TranscriptionResult:
    if language != "auto" and language not in _LANGUAGE_NAMES:
        raise ASRError(
            "The legacy Transformers backend supports explicit en, ru, and th only; "
            "use Faster-Whisper for multilingual recognition."
        )
    recognizer = _cached_transformers_pipeline(model_id)
    generate_kwargs: dict[str, str] = {"task": "transcribe"}
    if language != "auto":
        generate_kwargs["language"] = _LANGUAGE_NAMES[language]
    try:
        output = recognizer(
            str(path.resolve()),
            return_timestamps=True,
            generate_kwargs=generate_kwargs,
        )
    except Exception as exc:
        raise ASRError(f"Transformers speech recognition failed: {exc}") from exc

    segments: list[TranscriptSegment] = []
    for chunk in output.get("chunks", []):
        timestamp = chunk.get("timestamp") or (None, None)
        start, end = timestamp
        if start is not None and end is not None:
            segments.append(TranscriptSegment(
                start_seconds=float(start),
                end_seconds=float(end),
                text=str(chunk.get("text", "")).strip(),
            ))
    return TranscriptionResult(
        language=str(output.get("language") or language or "und"),
        model=model_id,
        text=str(output.get("text", "")).strip(),
        segments=tuple(segments),
    )


def transcribe_audio(
    audio_path: str | Path,
    *,
    language: str = "auto",
    model_id: str | None = None,
) -> TranscriptionResult:
    """Transcribe local audio; auto-detect language unless a code is supplied."""
    path = Path(audio_path).expanduser()
    if not path.is_file() or path.stat().st_size <= 0:
        raise ASRError("Audio path must point to a non-empty local file.")
    if language != "auto" and language not in _SUPPORTED_LANGUAGE_CODES:
        raise ASRError(f"Unsupported Whisper language code: {language!r}")

    backend = os.getenv("VOXA_ASR_BACKEND", "faster_whisper").strip().lower()
    if backend == "faster_whisper":
        selected_model = model_id or os.getenv("VOXA_ASR_MODEL", "tiny")
        return _transcribe_faster_whisper(path, language=language, model_id=selected_model)
    if backend == "transformers":
        selected_model = model_id or os.getenv("VOXA_ASR_MODEL", "openai/whisper-tiny")
        return _transcribe_transformers(path, language=language, model_id=selected_model)
    raise ASRError(
        f"Unsupported VOXA_ASR_BACKEND {backend!r}; use faster_whisper or transformers."
    )
