from pathlib import Path
from types import SimpleNamespace

import pytest

from voxa_vision import asr


class FakeFasterWhisper:
    def transcribe(self, path, **kwargs):
        assert kwargs["language"] in {"ru", None}
        assert kwargs["task"] == "transcribe"
        assert kwargs["beam_size"] == 1
        return iter([
            SimpleNamespace(start=0.0, end=1.2, text="Привет, "),
            SimpleNamespace(start=1.2, end=2.0, text="мир."),
        ]), SimpleNamespace(language="ru")


class FakeTransformersRecognizer:
    def __call__(self, path, **kwargs):
        assert kwargs["return_timestamps"] is True
        assert kwargs["generate_kwargs"]["language"] == "russian"
        return {
            "text": "Привет, мир.",
            "chunks": [
                {"timestamp": (0.0, 1.2), "text": "Привет, "},
                {"timestamp": (1.2, 2.0), "text": "мир."},
            ],
        }


def test_transcribe_audio_uses_faster_whisper_by_default(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake audio")
    monkeypatch.delenv("VOXA_ASR_BACKEND", raising=False)
    monkeypatch.setattr(
        asr, "_cached_faster_whisper_model",
        lambda model, threads: FakeFasterWhisper(),
    )

    result = asr.transcribe_audio(audio, language="ru")

    assert result.language == "ru"
    assert result.model == "tiny"
    assert result.text == "Привет, мир."
    assert len(result.segments) == 2
    assert result.segments[1].start_seconds == 1.2


def test_transcribe_audio_preserves_transformers_backend(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake audio")
    monkeypatch.setenv("VOXA_ASR_BACKEND", "transformers")
    monkeypatch.setattr(
        asr, "_cached_transformers_pipeline",
        lambda model: FakeTransformersRecognizer(),
    )

    result = asr.transcribe_audio(audio, language="ru")

    assert result.text == "Привет, мир."
    assert len(result.segments) == 2


def test_transcribe_audio_rejects_missing_file(tmp_path):
    with pytest.raises(asr.ASRError, match="non-empty local file"):
        asr.transcribe_audio(tmp_path / "missing.wav", language="en")


def test_transcribe_audio_rejects_unsupported_language(tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake audio")
    with pytest.raises(asr.ASRError, match="Unsupported language"):
        asr.transcribe_audio(audio, language="xx")


def test_transcribe_audio_rejects_unknown_backend(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake audio")
    monkeypatch.setenv("VOXA_ASR_BACKEND", "unknown")
    with pytest.raises(asr.ASRError, match="Unsupported VOXA_ASR_BACKEND"):
        asr.transcribe_audio(audio, language="en")


def test_transcribe_audio_auto_detects_language(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake audio")
    monkeypatch.delenv("VOXA_ASR_BACKEND", raising=False)
    monkeypatch.setattr(
        asr, "_cached_faster_whisper_model",
        lambda model, threads: FakeFasterWhisper(),
    )

    result = asr.transcribe_audio(audio, language="auto")

    assert result.language == "ru"
    assert result.text == "Привет, мир."
