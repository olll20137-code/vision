from pathlib import Path

from voxa_vision import analysis
from voxa_vision.media_extract import ExtractedFrame, ExtractionResult
from voxa_vision.subtitles import SubtitleSegment, SubtitleTrack


def test_analyze_local_media_connects_extraction_and_asr(tmp_path, monkeypatch):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    frame = ExtractedFrame(timestamp_seconds=10.0, path=str(tmp_path / "frame.jpg"))
    subtitle = SubtitleTrack(
        stream_index=2, codec_name="subrip", language="en", title="English",
        status="extracted", path=str(tmp_path / "captions.srt"), format="srt",
        segments=(SubtitleSegment(1, 0.0, 0.8, "Hello."),),
    )
    calls = {}

    def fake_extract(media_path, output_dir, **kwargs):
        calls["extract"] = (media_path, output_dir, kwargs)
        return ExtractionResult(frames=(frame,), audio_path=str(audio), subtitles=(subtitle,))

    class FakeTranscript:
        language = "en"

        def to_dict(self):
            return {
                "language": "en", "text": "Hello.",
                "segments": [{"start_seconds": 0.0, "end_seconds": 0.8, "text": "Hello."}],
            }

    def fake_transcribe(audio_path, *, language, model_id):
        calls["asr"] = (audio_path, language, model_id)
        return FakeTranscript()

    monkeypatch.setattr(analysis, "extract_media", fake_extract)
    monkeypatch.setattr(analysis, "analyze_frames", lambda frames: type("Visual", (), {"to_dict": lambda self: {"status": "not_started", "backend": "florence2", "frame_results": []}})())
    monkeypatch.setattr(analysis, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(
        analysis, "analyze_acoustics",
        lambda *args, **kwargs: type("Acoustics", (), {"to_dict": lambda self: {
            "status": "completed", "mean_rms_dbfs": -18.0, "pauses": [],
            "speech_rate": {"status": "estimated", "value": 120.0},
        }})(),
    )
    monkeypatch.setattr(
        analysis, "diarize_audio",
        lambda *args, **kwargs: type("Diarization", (), {"to_dict": lambda self: {
            "status": "completed", "backend": "test", "model": "test-model",
            "turns": [{"start_seconds": 0.0, "end_seconds": 0.8, "speaker_id": "speaker_1"}],
            "error": None,
        }})(),
    )
    result = analysis.analyze_local_media(
        tmp_path / "video.mp4", tmp_path / "out", language="en",
        frame_interval_seconds=5, max_frames=12, model_id="test-model",
    )

    assert calls["extract"][2] == {
        "frame_interval_seconds": 5, "max_frames": 12,
        "extract_audio": True, "extract_subtitles": True,
        "scene_change_timestamps": [],
    }
    assert calls["asr"] == (str(audio), "en", "test-model")
    assert result["transcript"]["text"] == "Hello."
    assert result["subtitle_tracks"][0]["language"] == "en"
    assert result["diarization"]["status"] == "completed"
    assert result["acoustic_features"]["status"] == "completed"
    assert result["acoustic_features"]["mean_rms_dbfs"] == -18.0
    assert result["prosody_features"]["status"] == "failed"
    assert result["speaker_attributions"][0]["speaker_id"] == "speaker_1"
    assert result["subtitle_tracks"][0]["status"] == "extracted"
    assert result["subtitle_comparisons"][0]["comparisons"][0]["status"] == "text_match"
    assert "Do not merge or overwrite" in result["subtitle_evidence_policy"]
    assert result["visual_analysis_status"] == "not_started"
    assert result["visual_analysis"]["status"] == "not_started"
    assert result["visual_analysis"]["backend"] == "florence2"
    assert result["screen_text_ocr"]["status"] == "not_started"


def test_analyze_local_media_without_audio_returns_no_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr(
        analysis, "extract_media",
        lambda *args, **kwargs: ExtractionResult(frames=(), audio_path=None),
    )
    monkeypatch.setattr(
        analysis, "transcribe_audio",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("ASR must not run")),
    )
    result = analysis.analyze_local_media(
        tmp_path / "video.mp4", tmp_path / "out", language="ru",
    )
    assert result["transcript"] is None
    assert result["diarization"]["status"] == "not_started"
    assert result["acoustic_features"]["status"] == "not_started"
    assert result["prosody_features"]["status"] == "not_started"
    assert result["speaker_attributions"] == []
    assert result["subtitle_tracks"] == []
    assert result["subtitle_comparisons"] == []
    assert result["frames"] == []
    assert result["visual_analysis_status"] == "not_started"
