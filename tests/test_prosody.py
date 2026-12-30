import math
import wave
from array import array

from voxa_vision.prosody import analyze_prosody


def write_tone(path, frequency=200.0, duration=0.5, sample_rate=16000):
    samples = array("h", (
        int(10000 * math.sin(2 * math.pi * frequency * index / sample_rate))
        for index in range(round(duration * sample_rate))
    ))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())


def test_prosody_tracks_synthetic_200_hz_tone(tmp_path):
    path = tmp_path / "tone.wav"
    write_tone(path)
    result = analyze_prosody(path)
    assert result.status == "completed"
    assert result.pitch_track
    assert abs(result.f0_median_hz - 200.0) <= 12.0
    assert result.voiced_frame_ratio > 0.9


def test_prosody_reports_no_pitch_for_silence(tmp_path):
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(array("h", [0] * 8000).tobytes())
    result = analyze_prosody(path)
    assert result.status == "completed"
    assert result.pitch_track == ()
    assert result.f0_median_hz is None
    assert result.voiced_frame_ratio == 0.0


def test_prosody_reports_invalid_wav(tmp_path):
    path = tmp_path / "invalid.wav"
    path.write_bytes(b"not audio")
    result = analyze_prosody(path)
    assert result.status == "failed"
    assert result.error
