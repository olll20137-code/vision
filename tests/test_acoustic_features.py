import math
import wave

from voxa_vision.acoustic_features import analyze_acoustics


def make_wav(path, values, sample_rate=1000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        import array
        data = array.array("h", values)
        wav.writeframes(data.tobytes())


def test_acoustic_features_detects_silence_and_pause(tmp_path):
    path = tmp_path / "test.wav"
    make_wav(path, [10000] * 500 + [0] * 500 + [8000] * 1000)
    result = analyze_acoustics(
        path,
        transcript_segments=[{"start_seconds": 0, "end_seconds": 0.5, "text": "hello there"}],
    )
    assert result.status == "completed"
    assert result.duration_seconds == 2.0
    assert result.silence_duration_seconds == 0.5
    assert len(result.pauses) == 1
    assert result.pauses[0].start_seconds == 0.5
    assert result.pauses[0].duration_seconds == 0.5
    assert result.speech_rate["value"] == 240.0


def test_acoustic_features_does_not_guess_thai_word_rate(tmp_path):
    path = tmp_path / "thai.wav"
    make_wav(path, [1000] * 1000)
    result = analyze_acoustics(
        path, language="th",
        transcript_segments=[{"start_seconds": 0, "end_seconds": 1, "text": "สวัสดีครับ"}],
    )
    assert result.speech_rate["status"] == "not_estimated"


def test_acoustic_features_reports_invalid_wav(tmp_path):
    path = tmp_path / "bad.wav"
    path.write_bytes(b"not wav")
    result = analyze_acoustics(path)
    assert result.status == "failed"
    assert result.error


def test_acoustic_features_validates_threshold(tmp_path):
    path = tmp_path / "test.wav"
    make_wav(path, [0] * 100)
    try:
        analyze_acoustics(path, silence_threshold_dbfs=5)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected threshold validation")
