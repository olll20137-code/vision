from pathlib import Path

import pytest

from voxa_vision import asr


class FakeRecognizer:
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


def test_transcribe_audio_returns_phrase_timestamps(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake audio")
    monkeypatch.setattr(asr, "_cached_pipeline", lambda model: FakeRecognizer())

    result = asr.transcribe_audio(audio, language="ru")

    assert result.language == "ru"
    assert result.text == "Привет, мир."
    assert len(result.segments) == 2
    assert result.segments[1].start_seconds == 1.2


def test_transcribe_audio_rejects_missing_file(tmp_path):
    with pytest.raises(asr.ASRError, match="non-empty local file"):
        asr.transcribe_audio(tmp_path / "missing.wav", language="en")


def test_transcribe_audio_rejects_unsupported_language(tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake audio")
    with pytest.raises(asr.ASRError, match="Unsupported language"):
        asr.transcribe_audio(audio, language="de")
